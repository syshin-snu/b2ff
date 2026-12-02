from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


NEG_INF = -1.0e9


@dataclass
class DSACConfig:
    reward_source: str = "reward"
    reward_scale: float = 1.0
    discount: float = 0.99
    target_entropy_scale: float = 0.75
    critic_loss_type: str = "mse"
    actor_weight: float = 1.0
    critic_weight: float = 1.0
    behavior_cloning_weight: float = 0.0
    actor_bc_positive_only: bool = True
    bc_target_mode: str = "positives"
    bc_reward_softmax_tau: float = 0.2
    reward_baseline_mode: str = "none"
    group_weight_baseline_mode: str = ""
    baseline_delta_indices: Tuple[int, ...] = (-1, 0, 1)
    hard_mixed_weight: float = 1.0
    mixed_weight: float = 1.0
    all_success_weight: float = 1.0
    all_fail_weight: float = 1.0
    target800_group_weight: float = 1.0
    late_active_group_weight: float = 1.0
    late_active_index_threshold: int = 5
    large_shift_group_weight: float = 1.0
    target_update_tau: float = 0.01

    def to_dict(self) -> Dict[str, float | str | bool | Tuple[int, ...]]:
        return asdict(self)


def masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.masked_fill(~mask, NEG_INF)
    return F.log_softmax(masked_logits, dim=-1)


def masked_policy_stats(logits: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    log_probs = masked_log_probs(logits, mask)
    probs = log_probs.exp() * mask.to(dtype=log_probs.dtype)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1.0e-8)
    entropy = -(probs * log_probs.masked_fill(~mask, 0.0)).sum(dim=-1)
    valid_counts = mask.sum(dim=-1).clamp(min=1)
    return {
        "masked_logits": logits.masked_fill(~mask, NEG_INF),
        "log_probs": log_probs,
        "probs": probs,
        "entropy": entropy,
        "valid_counts": valid_counts,
    }


def target_entropy_from_mask(mask: torch.Tensor, scale: float) -> torch.Tensor:
    valid_counts = mask.sum(dim=-1).clamp(min=1).to(dtype=torch.float32)
    return float(scale) * valid_counts.log()


def _masked_reduction(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.to(dtype=values.dtype).sum().clamp(min=1.0)
    return (values * mask.to(dtype=values.dtype)).sum() / denom


def compute_critic_loss(
    q_values: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    loss_type: str,
    group_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if str(loss_type) == "huber":
        per_item = F.smooth_l1_loss(q_values, targets, reduction="none")
    else:
        per_item = F.mse_loss(q_values, targets, reduction="none")
    if group_weights is not None:
        per_item = per_item * group_weights.unsqueeze(-1).to(dtype=per_item.dtype)
    return _masked_reduction(per_item, mask)


def _baseline_mask(
    batch: Dict[str, torch.Tensor],
    slot_mask: torch.Tensor,
    config: DSACConfig,
    *,
    mode_override: str | None = None,
) -> torch.Tensor:
    mode = str(config.reward_baseline_mode if mode_override is None else mode_override)
    if mode == "near":
        deltas = (1,)
    elif mode == "max_prev_curr_near":
        deltas = tuple(int(x) for x in config.baseline_delta_indices)
    else:
        return torch.zeros_like(slot_mask)

    delta_indices = batch["delta_indices"].long()
    baseline_mask = torch.zeros_like(slot_mask)
    for delta in deltas:
        baseline_mask = baseline_mask | (delta_indices == int(delta))
    return baseline_mask & slot_mask


def transform_rewards(
    rewards: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    slot_mask: torch.Tensor,
    config: DSACConfig,
) -> torch.Tensor:
    mode = str(config.reward_baseline_mode)
    if mode == "none":
        return rewards

    baseline_mask = _baseline_mask(batch, slot_mask, config)
    if not bool(baseline_mask.any()):
        return rewards

    masked_rewards = rewards.masked_fill(~baseline_mask, NEG_INF)
    baseline_values = masked_rewards.max(dim=-1).values
    fallback_values = rewards.masked_fill(~slot_mask, NEG_INF).max(dim=-1).values
    baseline_values = torch.where(torch.isfinite(baseline_values), baseline_values, fallback_values)
    return rewards - baseline_values.unsqueeze(-1)


def compute_group_weights(
    success_labels: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    slot_mask: torch.Tensor,
    config: DSACConfig,
) -> torch.Tensor:
    positives = (success_labels * slot_mask.to(dtype=success_labels.dtype)).sum(dim=-1)
    valid_counts = slot_mask.sum(dim=-1).to(dtype=success_labels.dtype).clamp(min=1.0)
    all_fail = positives <= 0.0
    all_success = positives >= valid_counts
    mixed = ~(all_fail | all_success)

    weights = torch.ones_like(positives)
    weights = torch.where(all_fail, torch.full_like(weights, float(config.all_fail_weight)), weights)
    weights = torch.where(all_success, torch.full_like(weights, float(config.all_success_weight)), weights)
    weights = torch.where(mixed, torch.full_like(weights, float(config.mixed_weight)), weights)

    group_weight_mode = str(config.group_weight_baseline_mode).strip()
    if not group_weight_mode:
        group_weight_mode = str(config.reward_baseline_mode)
    baseline_mask = _baseline_mask(batch, slot_mask, config, mode_override=group_weight_mode)
    baseline_success = (success_labels * baseline_mask.to(dtype=success_labels.dtype)).sum(dim=-1) > 0.0
    hard_mixed = mixed & (~baseline_success) & (positives > 0.0)
    weights = torch.where(hard_mixed, torch.full_like(weights, float(config.hard_mixed_weight)), weights)

    source_files = batch.get("source_files")
    if source_files is not None:
        metadata_weights = torch.ones_like(weights)
        for idx, paths in enumerate(source_files):
            text = " ".join(str(path) for path in paths).lower()
            if float(config.target800_group_weight) != 1.0 and "target800" in text:
                metadata_weights[idx] *= float(config.target800_group_weight)
            if float(config.large_shift_group_weight) != 1.0:
                is_large = (
                    "large" in text
                    or "8to10" in text
                    or "8-10" in text
                    or "5to6" in text
                    or "5-6" in text
                )
                if is_large:
                    metadata_weights[idx] *= float(config.large_shift_group_weight)
        weights = weights * metadata_weights

    if float(config.late_active_group_weight) != 1.0 and "active_index" in batch:
        active_index = batch["active_index"].to(device=weights.device)
        late_mask = active_index >= int(config.late_active_index_threshold)
        weights = torch.where(late_mask, weights * float(config.late_active_group_weight), weights)
    return weights


def compute_bc_loss(
    policy: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    success_labels: torch.Tensor,
    rewards: torch.Tensor,
    slot_mask: torch.Tensor,
    config: DSACConfig,
) -> torch.Tensor:
    log_probs = policy["log_probs"]
    mode = str(config.bc_target_mode)
    if mode == "reward_softmax":
        tau = max(float(config.bc_reward_softmax_tau), 1.0e-6)
        target_logits = (rewards / tau).masked_fill(~slot_mask, NEG_INF)
        soft_targets = F.softmax(target_logits, dim=-1)
        return -(soft_targets * log_probs.masked_fill(~slot_mask, 0.0)).sum(dim=-1).mean()
    if mode == "best_reward":
        target_logits = rewards.masked_fill(~slot_mask, NEG_INF)
        return F.cross_entropy(policy["masked_logits"], target_logits.argmax(dim=-1))

    if bool(config.actor_bc_positive_only):
        positive_mass = success_labels.sum(dim=-1)
        valid_groups = positive_mass > 0
        if bool(valid_groups.any()):
            soft_targets = success_labels[valid_groups] / positive_mass[valid_groups].unsqueeze(-1).clamp(min=1.0)
            return -(soft_targets * log_probs[valid_groups]).sum(dim=-1).mean()
        return torch.zeros((), device=log_probs.device, dtype=log_probs.dtype)
    return F.cross_entropy(policy["masked_logits"], batch["label_index"].long())


def compute_dsac_losses(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    *,
    alpha: torch.Tensor,
    config: DSACConfig,
) -> Dict[str, torch.Tensor]:
    if "critic_0" not in outputs or "critic_1" not in outputs:
        raise KeyError("DSAC requires selector outputs to include critic_0 and critic_1.")

    slot_mask = batch["candidate_slot_mask"].bool()
    success_labels = batch["final_successes"].float()
    if str(config.reward_source) == "final_success":
        raw_rewards = success_labels
    else:
        raw_rewards = batch.get("rewards", success_labels).float()
    rewards = transform_rewards(raw_rewards, batch, slot_mask, config) * float(config.reward_scale)
    group_weights = compute_group_weights(success_labels, batch, slot_mask, config)
    logits = outputs["logits"]
    q1 = outputs["critic_0"]
    q2 = outputs["critic_1"]
    q_min = torch.minimum(q1, q2)

    policy = masked_policy_stats(logits, slot_mask)
    probs = policy["probs"]
    log_probs = policy["log_probs"]
    entropy = policy["entropy"]
    target_entropy = target_entropy_from_mask(slot_mask, scale=float(config.target_entropy_scale)).to(entropy.device)

    critic_target = rewards
    critic_loss_0 = compute_critic_loss(
        q1,
        critic_target,
        slot_mask,
        loss_type=str(config.critic_loss_type),
        group_weights=group_weights,
    )
    critic_loss_1 = compute_critic_loss(
        q2,
        critic_target,
        slot_mask,
        loss_type=str(config.critic_loss_type),
        group_weights=group_weights,
    )
    critic_loss = 0.5 * (critic_loss_0 + critic_loss_1)

    actor_term = probs * (alpha.detach() * log_probs - q_min.detach())
    per_group_actor_loss = actor_term.masked_fill(~slot_mask, 0.0).sum(dim=-1)
    actor_loss = (per_group_actor_loss * group_weights.to(dtype=per_group_actor_loss.dtype)).mean()

    bc_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
    if float(config.behavior_cloning_weight) > 0.0:
        bc_loss = compute_bc_loss(policy, batch, success_labels, rewards, slot_mask, config)

    alpha_loss = (alpha * (entropy.detach() - target_entropy.detach())).mean()

    with torch.no_grad():
        expected_q = (probs * q_min).masked_fill(~slot_mask, 0.0).sum(dim=-1).mean()
        expected_reward = (probs * rewards).masked_fill(~slot_mask, 0.0).sum(dim=-1).mean()
        expected_raw_reward = (probs * raw_rewards).masked_fill(~slot_mask, 0.0).sum(dim=-1).mean()
        q_target_mae = (q_min - critic_target).abs().masked_fill(~slot_mask, 0.0)
        q_target_mae = q_target_mae.sum() / slot_mask.sum().clamp(min=1)
        top1_index = policy["masked_logits"].argmax(dim=-1)
        batch_indices = torch.arange(logits.shape[0], device=logits.device)
        top1_success = success_labels[batch_indices, top1_index].mean()

    total_model_loss = float(config.critic_weight) * critic_loss + float(config.actor_weight) * actor_loss
    if float(config.behavior_cloning_weight) > 0.0:
        total_model_loss = total_model_loss + float(config.behavior_cloning_weight) * bc_loss

    return {
        "total_model_loss": total_model_loss,
        "critic_loss": critic_loss,
        "critic_loss_0": critic_loss_0.detach(),
        "critic_loss_1": critic_loss_1.detach(),
        "actor_loss": actor_loss.detach(),
        "actor_loss_raw": actor_loss,
        "bc_loss": bc_loss.detach(),
        "bc_loss_raw": bc_loss,
        "alpha_loss": alpha_loss,
        "alpha": alpha.detach(),
        "entropy": entropy.mean().detach(),
        "target_entropy": target_entropy.mean().detach(),
        "expected_q": expected_q.detach(),
        "expected_reward": expected_reward.detach(),
        "expected_raw_reward": expected_raw_reward.detach(),
        "q_target_mae": q_target_mae.detach(),
        "top1_success_rate": top1_success.detach(),
    }


@torch.no_grad()
def soft_update(target_model: torch.nn.Module, source_model: torch.nn.Module, tau: float) -> None:
    tau = float(tau)
    for target_param, source_param in zip(target_model.parameters(), source_model.parameters()):
        target_param.data.mul_(1.0 - tau).add_(source_param.data, alpha=tau)
