from __future__ import annotations

from typing import Dict

import torch


def _zero_like_masked(batch: Dict[str, object], key: str, keep_mask: torch.Tensor) -> None:
    value = batch.get(key)
    if torch.is_tensor(value) and value.ndim >= keep_mask.ndim:
        batch[key] = value * keep_mask.to(device=value.device, dtype=value.dtype)


def apply_selector_batch_ablation(
    batch: Dict[str, object],
    *,
    pad_token_id: int = 0,
    ablate_obs: bool = False,
    ablate_candidate: bool = False,
    max_history_frames: int = -1,
    candidate_subset_size: int = 0,
    candidate_keep_deltas: tuple[int, ...] = (),
) -> Dict[str, object]:
    """Apply selector ablations in-place to a collated batch.

    The transforms preserve tensor shapes so existing checkpoints remain usable.
    Candidate subsetting masks inactive candidates out of both scoring and labels.
    """
    if bool(ablate_obs):
        obs_tokens = batch.get("obs_tokens")
        obs_mask = batch.get("obs_mask")
        if torch.is_tensor(obs_tokens):
            batch["obs_tokens"] = torch.full_like(obs_tokens, fill_value=int(pad_token_id))
        if torch.is_tensor(obs_mask):
            batch["obs_mask"] = torch.zeros_like(obs_mask, dtype=torch.bool)

    history_tokens = batch.get("history_tokens")
    history_mask = batch.get("history_mask")
    if int(max_history_frames) >= 0 and torch.is_tensor(history_tokens):
        keep = int(max_history_frames)
        if keep == 0:
            batch["history_tokens"] = history_tokens[:, :0, :]
            if torch.is_tensor(history_mask):
                batch["history_mask"] = history_mask[:, :0, :]
        elif history_tokens.shape[1] > keep:
            batch["history_tokens"] = history_tokens[:, -keep:, :]
            if torch.is_tensor(history_mask):
                batch["history_mask"] = history_mask[:, -keep:, :]

    if bool(ablate_candidate):
        candidate_tokens = batch.get("candidate_tokens")
        candidate_mask = batch.get("candidate_mask")
        if torch.is_tensor(candidate_tokens):
            batch["candidate_tokens"] = torch.full_like(candidate_tokens, fill_value=int(pad_token_id))
        if torch.is_tensor(candidate_mask):
            batch["candidate_mask"] = torch.zeros_like(candidate_mask, dtype=torch.bool)

    slot_mask = batch.get("candidate_slot_mask")
    if (int(candidate_subset_size) > 0 or candidate_keep_deltas) and torch.is_tensor(slot_mask):
        keep_mask = torch.zeros_like(slot_mask, dtype=torch.bool)
        if candidate_keep_deltas:
            delta_indices = batch.get("delta_indices")
            if not torch.is_tensor(delta_indices):
                raise ValueError("candidate_keep_deltas requires batch['delta_indices'].")
            desired = torch.tensor(
                [int(delta) for delta in candidate_keep_deltas],
                device=delta_indices.device,
                dtype=delta_indices.dtype,
            )
            keep_mask = torch.isin(delta_indices, desired) & slot_mask.bool()
        else:
            keep = min(int(candidate_subset_size), int(slot_mask.shape[1]))
            keep_mask[:, :keep] = slot_mask[:, :keep].bool()
        batch["candidate_slot_mask"] = keep_mask
        if torch.is_tensor(batch.get("candidate_mask")):
            batch["candidate_mask"] = batch["candidate_mask"] & keep_mask.unsqueeze(-1)
        for key in ("rewards", "final_successes", "recovery_steps", "recovery_chunks", "retry_counts"):
            value = batch.get(key)
            if torch.is_tensor(value):
                batch[key] = value * keep_mask.to(device=value.device, dtype=value.dtype)
        rewards = batch.get("rewards")
        if torch.is_tensor(rewards):
            masked_rewards = rewards.masked_fill(~keep_mask, -1e9)
            batch["label_index"] = masked_rewards.argmax(dim=-1)

    return batch
