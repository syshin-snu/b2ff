#!/usr/bin/env python3
from __future__ import annotations

from b2ff import paths
import argparse
import copy
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]

from b2ff.data.dataset import (  # noqa: E402
    infer_visual_vocab_size,
    load_grouped_failure_examples,
    parse_path_list,
    resolve_record_files,
    split_grouped_examples,
)
from b2ff.selector.model import (  # noqa: E402
    MilestoneSelector,
    MilestoneSelectorConfig,
    load_emu3_vq_codebook,
    load_pretrained_projectors,
)
from b2ff.rl.dsac import DSACConfig, compute_dsac_losses, soft_update  # noqa: E402
from b2ff.rl.replay_buffer import GroupedOfflineReplayBuffer  # noqa: E402
from b2ff.utils.output_roots import default_output_dir  # noqa: E402
from b2ff.selector.ablation import apply_selector_batch_ablation  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline discrete SAC training for one-shot milestone selection.")
    parser.add_argument("--data_paths", type=str, default="", help="Comma-separated files, dirs, or globs.")
    parser.add_argument("--train_paths", type=str, default="", help="Optional explicit training files.")
    parser.add_argument("--val_paths", type=str, default="", help="Optional explicit validation files.")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--expected_group_size", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init_checkpoint", type=str, default="", help="Optional supervised or RL checkpoint to warm-start from.")
    parser.add_argument("--init_projector_checkpoint", type=str, default="", help="Optional proxy/projector checkpoint used to initialize step/pair projectors.")
    parser.add_argument(
        "--freeze_step_projector",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze the proxy/step projector during RL fine-tuning. Existing behavior is unchanged unless enabled.",
    )
    parser.add_argument(
        "--freeze_pair_projector",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze the pair projector during RL fine-tuning. Existing behavior is unchanged unless enabled.",
    )
    parser.add_argument(
        "--pair_projector_lr_multiplier",
        type=float,
        default=1.0,
        help="Optional LR multiplier for pair_projector parameters when they are trainable.",
    )

    parser.add_argument("--token_encoder_source", type=str, default="udvla", choices=["udvla", "learned"])
    parser.add_argument("--minimum_visual_vocab_size", type=int, default=32768)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--projector_hidden_dim", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_obs_tokens", type=int, default=1024)
    parser.add_argument("--max_history_tokens", type=int, default=1024)
    parser.add_argument("--max_candidate_tokens", type=int, default=1024)
    parser.add_argument("--max_history_frames", type=int, default=4)
    parser.add_argument("--max_index_embeddings", type=int, default=512)
    parser.add_argument("--num_context_latents", type=int, default=16)
    parser.add_argument("--num_context_layers", type=int, default=2)
    parser.add_argument("--num_candidate_layers", type=int, default=2)
    parser.add_argument(
        "--selector_arch",
        type=str,
        default="full",
        choices=["mlp", "concat_mlp", "shared_context_candidate", "full"],
    )
    parser.add_argument("--use_candidate_type_embedding", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_critic_heads", type=int, default=2)
    parser.add_argument("--use_proxy_reconstructed_features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--proxy_feature_mode",
        type=str,
        default="window_token_ids",
        choices=["window_token_ids", "vq_codebook"],
    )
    parser.add_argument("--proxy_vq_codebook_path", type=str, default=paths.VISION_HUB)
    parser.add_argument("--proxy_vq_codebook_key", type=str, default="quantize.embedding.weight")
    parser.add_argument("--proxy_frame_token_dim", type=int, default=725)
    parser.add_argument("--proxy_full_token_count", type=int, default=625)
    parser.add_argument("--proxy_wrist_token_count", type=int, default=100)
    parser.add_argument("--proxy_vq_embed_dim", type=int, default=4)
    parser.add_argument("--proxy_history_window", type=int, default=4)
    parser.add_argument(
        "--proxy_candidate_window_mode",
        type=str,
        default="rolling_last3_plus_candidate",
        choices=["rolling_last3_plus_candidate", "repeat_candidate", "obs_repeat_plus_candidate"],
    )
    parser.add_argument("--ablate_obs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ablate_candidate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--max_history_frames_ablation",
        type=int,
        default=-1,
        help="Keep only the last N history frames; 0 removes history, -1 keeps all history.",
    )
    parser.add_argument("--candidate_subset_size", type=int, default=0)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps_per_epoch", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp_dtype", type=str, default="bf16", choices=["none", "bf16", "fp16"])

    parser.add_argument("--reward_scale", type=float, default=1.0)
    parser.add_argument("--reward_source", type=str, default="reward", choices=["reward", "final_success"])
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--critic_loss_type", type=str, default="mse", choices=["mse", "huber"])
    parser.add_argument("--target_entropy_scale", type=float, default=0.75)
    parser.add_argument("--initial_temperature", type=float, default=0.1)
    parser.add_argument("--alpha_lr", type=float, default=3e-4)
    parser.add_argument("--learn_temperature", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--target_update_tau", type=float, default=0.01)
    parser.add_argument("--actor_weight", type=float, default=1.0)
    parser.add_argument("--critic_weight", type=float, default=1.0)
    parser.add_argument("--behavior_cloning_weight", type=float, default=0.0)
    parser.add_argument("--actor_bc_positive_only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--bc_target_mode",
        type=str,
        default="positives",
        choices=["positives", "reward_softmax", "best_reward"],
    )
    parser.add_argument("--bc_reward_softmax_tau", type=float, default=0.2)
    parser.add_argument(
        "--reward_baseline_mode",
        type=str,
        default="none",
        choices=["none", "near", "max_prev_curr_near"],
    )
    parser.add_argument(
        "--group_weight_baseline_mode",
        type=str,
        default="",
        choices=["", "none", "near", "max_prev_curr_near"],
        help=(
            "Optional baseline mode used only to identify hard mixed groups for weighting. "
            "Empty means reuse --reward_baseline_mode."
        ),
    )
    parser.add_argument(
        "--baseline_delta_indices",
        type=str,
        default="-1,0,1",
        help="Comma-separated candidate delta indices used by max_prev_curr_near.",
    )
    parser.add_argument("--hard_mixed_weight", type=float, default=1.0)
    parser.add_argument("--mixed_weight", type=float, default=1.0)
    parser.add_argument("--all_success_weight", type=float, default=1.0)
    parser.add_argument("--all_fail_weight", type=float, default=1.0)
    parser.add_argument(
        "--target800_group_weight",
        type=float,
        default=1.0,
        help="Extra multiplicative group weight for records whose source path contains target800.",
    )
    parser.add_argument(
        "--late_active_group_weight",
        type=float,
        default=1.0,
        help="Extra multiplicative group weight for later failure active_index groups.",
    )
    parser.add_argument(
        "--late_active_index_threshold",
        type=int,
        default=5,
        help="active_index threshold for --late_active_group_weight; active_index 5 roughly corresponds to t60.",
    )
    parser.add_argument(
        "--large_shift_group_weight",
        type=float,
        default=1.0,
        help="Extra multiplicative group weight for large shift runs inferred from source path.",
    )
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--print_batch_stats", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--wrapper_module", type=str, default="model_wrapper_emu_fixation")
    parser.add_argument("--model_variant", type=str, default="1stage", choices=["1stage", "2stage"])
    parser.add_argument("--subgoal_extract_mode", type=str, default="boundary_repair")
    parser.add_argument("--emu_hub", type=str, default=paths.EMU_HUB)
    parser.add_argument("--vq_hub", type=str, default=paths.VQ_HUB)
    parser.add_argument("--vision_hub", type=str, default=paths.VISION_HUB)
    parser.add_argument("--fast_path", type=str, default=paths.FAST_PATH)
    parser.add_argument("--denoise_steps", type=int, default=72)
    parser.add_argument("--action_chunk", type=int, default=10)
    parser.add_argument("--image_steps", type=int, default=32)
    parser.add_argument("--action_steps", type=int, default=12)
    parser.add_argument("--use_libero10_norm", action="store_true")
    parser.add_argument("--trace_unmask", action="store_true")
    parser.add_argument("--trace_unmask_no_gif", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def parse_int_csv(text: str) -> Tuple[int, ...]:
    values = []
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if chunk:
            values.append(int(chunk))
    return tuple(values)


def resolve_device(device_text: str) -> torch.device:
    if str(device_text) == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(str(device_text))


def build_autocast_context(device: torch.device, amp_dtype: str):
    if device.type != "cuda" or str(amp_dtype) == "none":
        return nullcontext()
    if str(amp_dtype) == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def move_batch_to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    moved: Dict[str, object] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def set_module_trainable(module: torch.nn.Module, trainable: bool) -> Tuple[int, int]:
    total = 0
    trainable_count = 0
    for param in module.parameters():
        count = int(param.numel())
        total += count
        param.requires_grad_(bool(trainable))
        if bool(trainable):
            trainable_count += count
    return total, trainable_count


def build_optimizer(
    model: MilestoneSelector,
    *,
    lr: float,
    weight_decay: float,
    pair_projector_lr_multiplier: float,
) -> Tuple[torch.optim.Optimizer, Dict[str, object]]:
    pair_prefix = "pair_projector."
    pair_params = []
    other_params = []
    pair_count = 0
    other_count = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(pair_prefix):
            pair_params.append(param)
            pair_count += int(param.numel())
        else:
            other_params.append(param)
            other_count += int(param.numel())

    param_groups = []
    if other_params:
        param_groups.append(
            {
                "params": other_params,
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "name": "default",
            }
        )
    if pair_params:
        param_groups.append(
            {
                "params": pair_params,
                "lr": float(lr) * float(pair_projector_lr_multiplier),
                "weight_decay": float(weight_decay),
                "name": "pair_projector",
            }
        )
    if not param_groups:
        raise ValueError("No trainable parameters remain after applying freeze options.")

    summary = {
        "base_lr": float(lr),
        "weight_decay": float(weight_decay),
        "pair_projector_lr_multiplier": float(pair_projector_lr_multiplier),
        "trainable_default_params": int(other_count),
        "trainable_pair_projector_params": int(pair_count),
        "param_groups": [
            {
                "name": str(group.get("name", "")),
                "lr": float(group["lr"]),
                "num_tensors": int(len(group["params"])),
            }
            for group in param_groups
        ],
    }
    return torch.optim.AdamW(param_groups), summary


def load_udvla_token_embedding(args: argparse.Namespace, artifact_dir: Path) -> Tuple[torch.Tensor, int]:
    import b2ff.libero.vla_runner as base

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model = base.build_model(args, artifact_dir)
    try:
        embedding_layer = model.model.get_input_embeddings()
        weights = embedding_layer.weight.detach().cpu().to(dtype=torch.float32).clone()
        pad_token_id = int(getattr(model.model.config, "pad_token_id", args.minimum_visual_vocab_size))
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return weights, pad_token_id


def load_groups_from_inputs(path_text: str, expected_group_size: int) -> Tuple[List[object], Dict[str, object], List[Path]]:
    files = resolve_record_files(parse_path_list(path_text))
    groups, summary = load_grouped_failure_examples(files, expected_group_size=expected_group_size)
    return groups, summary, files


def build_model_config_from_args(
    args: argparse.Namespace,
    *,
    train_groups,
    val_groups,
    token_embedding_weights: Optional[torch.Tensor],
    pad_token_id: int,
) -> MilestoneSelectorConfig:
    if token_embedding_weights is not None:
        visual_vocab_size = int(token_embedding_weights.shape[0])
        token_dim = int(token_embedding_weights.shape[1])
    else:
        visual_vocab_size = infer_visual_vocab_size(
            train_groups + val_groups,
            minimum_vocab_size=int(args.minimum_visual_vocab_size),
        )
        token_dim = int(args.hidden_dim)

    return MilestoneSelectorConfig(
        visual_vocab_size=int(visual_vocab_size),
        pad_token_id=int(pad_token_id),
        token_dim=int(token_dim),
        hidden_dim=int(args.hidden_dim),
        projector_hidden_dim=int(args.projector_hidden_dim),
        num_heads=int(args.num_heads),
        mlp_ratio=float(args.mlp_ratio),
        dropout=float(args.dropout),
        max_obs_tokens=int(args.max_obs_tokens),
        max_history_tokens=int(args.max_history_tokens),
        max_candidate_tokens=int(args.max_candidate_tokens),
        max_history_frames=int(args.max_history_frames),
        max_index_embeddings=int(args.max_index_embeddings),
        num_context_latents=int(args.num_context_latents),
        num_context_layers=int(args.num_context_layers),
        num_candidate_layers=int(args.num_candidate_layers),
        selector_arch=str(args.selector_arch),
        use_candidate_type_embedding=bool(args.use_candidate_type_embedding),
        learnable_token_encoder=(str(args.token_encoder_source) == "learned"),
        freeze_token_encoder=(str(args.token_encoder_source) != "learned"),
        num_critic_heads=max(2, int(args.num_critic_heads)),
        use_proxy_reconstructed_features=bool(args.use_proxy_reconstructed_features),
        proxy_feature_mode=str(args.proxy_feature_mode),
        proxy_frame_token_dim=int(args.proxy_frame_token_dim),
        proxy_full_token_count=int(args.proxy_full_token_count),
        proxy_wrist_token_count=int(args.proxy_wrist_token_count),
        proxy_vq_embed_dim=int(args.proxy_vq_embed_dim),
        proxy_history_window=int(args.proxy_history_window),
        proxy_candidate_window_mode=str(args.proxy_candidate_window_mode),
    )


def build_model_from_checkpoint(
    checkpoint_path: Path,
    *,
    num_critic_heads: int,
) -> Tuple[MilestoneSelector, Dict[str, object], List[str], List[str]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config_dict = dict(checkpoint["model_config"])
    config_dict["num_critic_heads"] = max(int(num_critic_heads), int(config_dict.get("num_critic_heads", 0)))
    config = MilestoneSelectorConfig(**config_dict)
    model = MilestoneSelector(config)

    loaded_state = dict(checkpoint["model_state"])
    filtered_state = {
        key: value
        for key, value in loaded_state.items()
        if not key.startswith("critic_heads.")
    }
    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    return model, checkpoint, missing, unexpected


def evaluate_policy(
    model: MilestoneSelector,
    replay_buffer: GroupedOfflineReplayBuffer,
    *,
    device: torch.device,
    amp_dtype: str,
    alpha_value: torch.Tensor,
    dsac_config: DSACConfig,
    batch_size: int,
    pad_token_id: int,
    ablate_obs: bool,
    ablate_candidate: bool,
    max_history_frames: int,
    candidate_subset_size: int,
) -> Dict[str, float]:
    model.eval()
    totals = {
        "num_groups": 0,
        "critic_loss": 0.0,
        "actor_loss": 0.0,
        "bc_loss": 0.0,
        "entropy": 0.0,
        "expected_q": 0.0,
        "expected_reward": 0.0,
        "q_target_mae": 0.0,
        "top1_success_rate": 0.0,
        "oracle_success_rate": 0.0,
        "heuristic_success_rate": 0.0,
    }

    with torch.no_grad():
        for batch in replay_buffer.iter_batches(batch_size=int(batch_size), shuffle=False):
            batch = move_batch_to_device(batch, device=device)
            batch = apply_selector_batch_ablation(
                batch,
                pad_token_id=int(pad_token_id),
                ablate_obs=bool(ablate_obs),
                ablate_candidate=bool(ablate_candidate),
                max_history_frames=int(max_history_frames),
                candidate_subset_size=int(candidate_subset_size),
            )
            with build_autocast_context(device=device, amp_dtype=amp_dtype):
                outputs = model(batch)
                losses = compute_dsac_losses(
                    outputs,
                    batch,
                    alpha=alpha_value,
                    config=dsac_config,
                )
            logits = outputs["logits"]
            heuristic_scores = outputs["heuristic_scores"]
            pred_index = logits.argmax(dim=-1)
            heuristic_index = heuristic_scores.argmax(dim=-1)
            batch_indices = torch.arange(logits.shape[0], device=logits.device)
            pred_success = batch["final_successes"][batch_indices, pred_index]
            heuristic_success = batch["final_successes"][batch_indices, heuristic_index]
            oracle_success = batch["final_successes"].amax(dim=-1)

            batch_size_local = int(logits.shape[0])
            totals["num_groups"] += batch_size_local
            totals["critic_loss"] += float(losses["critic_loss"].detach()) * batch_size_local
            totals["actor_loss"] += float(losses["actor_loss"].detach()) * batch_size_local
            totals["bc_loss"] += float(losses["bc_loss"].detach()) * batch_size_local
            totals["entropy"] += float(losses["entropy"].detach()) * batch_size_local
            totals["expected_q"] += float(losses["expected_q"].detach()) * batch_size_local
            totals["expected_reward"] += float(losses["expected_reward"].detach()) * batch_size_local
            totals["q_target_mae"] += float(losses["q_target_mae"].detach()) * batch_size_local
            totals["top1_success_rate"] += float(pred_success.float().sum().item())
            totals["oracle_success_rate"] += float(oracle_success.float().sum().item())
            totals["heuristic_success_rate"] += float(heuristic_success.float().sum().item())

    denom = max(1, int(totals["num_groups"]))
    return {
        "num_groups": int(totals["num_groups"]),
        "critic_loss": totals["critic_loss"] / denom,
        "actor_loss": totals["actor_loss"] / denom,
        "bc_loss": totals["bc_loss"] / denom,
        "entropy": totals["entropy"] / denom,
        "expected_q": totals["expected_q"] / denom,
        "expected_reward": totals["expected_reward"] / denom,
        "q_target_mae": totals["q_target_mae"] / denom,
        "top1_success_rate": totals["top1_success_rate"] / denom,
        "oracle_success_rate": totals["oracle_success_rate"] / denom,
        "heuristic_success_rate": totals["heuristic_success_rate"] / denom,
    }


def save_checkpoint(
    output_path: Path,
    *,
    model: MilestoneSelector,
    target_model: MilestoneSelector,
    optimizer: torch.optim.Optimizer,
    alpha_optimizer: Optional[torch.optim.Optimizer],
    log_alpha: torch.Tensor,
    epoch: int,
    step: int,
    args: argparse.Namespace,
    model_config: MilestoneSelectorConfig,
    dsac_config: DSACConfig,
    best_metric: float,
    init_checkpoint: str,
) -> None:
    checkpoint = {
        "epoch": int(epoch),
        "step": int(step),
        "model_state": model.state_dict(),
        "target_model_state": target_model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "alpha_optimizer_state": alpha_optimizer.state_dict() if alpha_optimizer is not None else None,
        "log_alpha": log_alpha.detach().cpu(),
        "alpha": float(log_alpha.detach().exp().item()),
        "model_config": model_config.to_dict(),
        "dsac_config": dsac_config.to_dict(),
        "train_args": vars(args),
        "best_metric": float(best_metric),
        "init_checkpoint": str(init_checkpoint),
    }
    torch.save(checkpoint, output_path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if str(args.output_dir).strip()
        else default_output_dir("milestone_selector_rl_train")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    if args.train_paths or args.val_paths:
        if not args.train_paths:
            raise ValueError("--train_paths must be provided when using explicit train/val splits.")
        train_groups, train_summary, train_files = load_groups_from_inputs(args.train_paths, args.expected_group_size)
        if args.val_paths:
            val_groups, val_summary, val_files = load_groups_from_inputs(args.val_paths, args.expected_group_size)
        else:
            val_groups, val_summary, val_files = [], {"num_examples": 0}, []
    else:
        if not args.data_paths:
            raise ValueError("Provide either --data_paths or explicit --train_paths.")
        all_groups, all_summary, all_files = load_groups_from_inputs(args.data_paths, args.expected_group_size)
        train_groups, val_groups = split_grouped_examples(
            all_groups,
            val_ratio=float(args.val_ratio),
            seed=int(args.seed),
        )
        train_summary = {"num_examples": len(train_groups)}
        val_summary = {"num_examples": len(val_groups)}
        train_files = list(all_files)
        val_files = list(all_files)
        (output_dir / "all_data_summary.json").write_text(json.dumps(all_summary, indent=2), encoding="utf-8")

    if not train_groups:
        raise ValueError("Training split is empty.")

    token_embedding_weights = None
    if args.init_checkpoint:
        model, init_checkpoint, missing_keys, unexpected_keys = build_model_from_checkpoint(
            Path(args.init_checkpoint).expanduser().resolve(),
            num_critic_heads=max(2, int(args.num_critic_heads)),
        )
        model_config = model.config
        pad_token_id = int(model.config.pad_token_id)
        init_summary = {
            "checkpoint": str(Path(args.init_checkpoint).expanduser().resolve()),
            "missing_keys": list(missing_keys),
            "unexpected_keys": list(unexpected_keys),
            "init_model_config": init_checkpoint["model_config"],
        }
        (output_dir / "init_checkpoint_summary.json").write_text(json.dumps(init_summary, indent=2), encoding="utf-8")
    else:
        if str(args.token_encoder_source) == "udvla":
            token_embedding_weights, pad_token_id = load_udvla_token_embedding(
                args,
                artifact_dir=output_dir / "_udvla_bootstrap",
            )
        else:
            vocab_size = infer_visual_vocab_size(train_groups + val_groups, minimum_vocab_size=int(args.minimum_visual_vocab_size))
            pad_token_id = int(vocab_size)

        model_config = build_model_config_from_args(
            args,
            train_groups=train_groups,
            val_groups=val_groups,
            token_embedding_weights=token_embedding_weights,
            pad_token_id=pad_token_id,
        )
        proxy_vq_codebook_weights = None
        if bool(args.use_proxy_reconstructed_features) and str(args.proxy_feature_mode) == "vq_codebook":
            proxy_vq_codebook_weights = load_emu3_vq_codebook(
                args.proxy_vq_codebook_path,
                key=str(args.proxy_vq_codebook_key),
            )
            model_config.proxy_vq_embed_dim = int(proxy_vq_codebook_weights.shape[1])
            model_config.visual_vocab_size = max(int(model_config.visual_vocab_size), int(proxy_vq_codebook_weights.shape[0]))
        model = MilestoneSelector(
            model_config,
            token_embedding_weights=token_embedding_weights,
            proxy_vq_codebook_weights=proxy_vq_codebook_weights,
        )

    if str(args.init_projector_checkpoint).strip():
        projector_info = load_pretrained_projectors(
            model,
            str(Path(args.init_projector_checkpoint).expanduser().resolve()),
            map_location="cpu",
        )
        (output_dir / "projector_init_summary.json").write_text(json.dumps(projector_info, indent=2), encoding="utf-8")

    freeze_summary = {
        "freeze_step_projector": bool(args.freeze_step_projector),
        "freeze_pair_projector": bool(args.freeze_pair_projector),
        "step_projector": {},
        "pair_projector": {},
    }
    if bool(args.freeze_step_projector):
        total, trainable_count = set_module_trainable(model.step_projector, trainable=False)
        freeze_summary["step_projector"] = {
            "total_params": int(total),
            "trainable_params": int(trainable_count),
        }
    if bool(args.freeze_pair_projector):
        total, trainable_count = set_module_trainable(model.pair_projector, trainable=False)
        freeze_summary["pair_projector"] = {
            "total_params": int(total),
            "trainable_params": int(trainable_count),
        }
    if bool(args.freeze_step_projector) or bool(args.freeze_pair_projector) or float(args.pair_projector_lr_multiplier) != 1.0:
        (output_dir / "freeze_and_lr_summary.json").write_text(json.dumps(freeze_summary, indent=2), encoding="utf-8")

    device = resolve_device(args.device)
    model = model.to(device)
    target_model = copy.deepcopy(model).to(device)
    target_model.eval()
    for param in target_model.parameters():
        param.requires_grad_(False)

    train_buffer = GroupedOfflineReplayBuffer(train_groups, pad_token_id=int(model_config.pad_token_id), seed=int(args.seed))
    val_buffer = GroupedOfflineReplayBuffer(val_groups, pad_token_id=int(model_config.pad_token_id), seed=int(args.seed) + 1)
    train_buffer.export_transitions_jsonl(output_dir / "train_replay.jsonl")
    if val_groups:
        val_buffer.export_transitions_jsonl(output_dir / "val_replay.jsonl")

    manifest = {
        "train_files": [str(path) for path in train_files],
        "val_files": [str(path) for path in val_files],
        "train_summary": train_summary,
        "val_summary": val_summary,
        "train_replay_stats": train_buffer.stats().to_dict(),
        "val_replay_stats": val_buffer.stats().to_dict(),
        "model_config": model_config.to_dict(),
    }
    (output_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "rl_train_setup",
                "device": str(device),
                "train_replay_stats": train_buffer.stats().to_dict(),
                "val_replay_stats": val_buffer.stats().to_dict(),
                "model_config": model_config.to_dict(),
            },
            indent=2,
        )
    )

    optimizer, optimizer_summary = build_optimizer(
        model,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        pair_projector_lr_multiplier=float(args.pair_projector_lr_multiplier),
    )
    if bool(args.freeze_step_projector) or bool(args.freeze_pair_projector) or float(args.pair_projector_lr_multiplier) != 1.0:
        combined_summary = dict(freeze_summary)
        combined_summary["optimizer"] = optimizer_summary
        (output_dir / "freeze_and_lr_summary.json").write_text(json.dumps(combined_summary, indent=2), encoding="utf-8")
    log_alpha = torch.tensor(
        [float(torch.log(torch.tensor(max(1.0e-6, float(args.initial_temperature)))) )],
        device=device,
        dtype=torch.float32,
        requires_grad=bool(args.learn_temperature),
    )
    alpha_optimizer = (
        torch.optim.Adam([log_alpha], lr=float(args.alpha_lr))
        if bool(args.learn_temperature)
        else None
    )
    dsac_config = DSACConfig(
        reward_source=str(args.reward_source),
        reward_scale=float(args.reward_scale),
        discount=float(args.discount),
        target_entropy_scale=float(args.target_entropy_scale),
        critic_loss_type=str(args.critic_loss_type),
        actor_weight=float(args.actor_weight),
        critic_weight=float(args.critic_weight),
        behavior_cloning_weight=float(args.behavior_cloning_weight),
        actor_bc_positive_only=bool(args.actor_bc_positive_only),
        bc_target_mode=str(args.bc_target_mode),
        bc_reward_softmax_tau=float(args.bc_reward_softmax_tau),
        reward_baseline_mode=str(args.reward_baseline_mode),
        group_weight_baseline_mode=str(args.group_weight_baseline_mode),
        baseline_delta_indices=parse_int_csv(args.baseline_delta_indices),
        hard_mixed_weight=float(args.hard_mixed_weight),
        mixed_weight=float(args.mixed_weight),
        all_success_weight=float(args.all_success_weight),
        all_fail_weight=float(args.all_fail_weight),
        target800_group_weight=float(args.target800_group_weight),
        late_active_group_weight=float(args.late_active_group_weight),
        late_active_index_threshold=int(args.late_active_index_threshold),
        large_shift_group_weight=float(args.large_shift_group_weight),
        target_update_tau=float(args.target_update_tau),
    )

    history: List[Dict[str, object]] = []
    best_metric = float("-inf")
    global_step = 0

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        train_sums = {
            "critic_loss": 0.0,
            "actor_loss": 0.0,
            "bc_loss": 0.0,
            "entropy": 0.0,
            "expected_q": 0.0,
            "expected_reward": 0.0,
            "q_target_mae": 0.0,
            "top1_success_rate": 0.0,
            "alpha": 0.0,
        }

        for _ in range(int(args.steps_per_epoch)):
            global_step += 1
            batch = move_batch_to_device(train_buffer.sample_batch(int(args.batch_size)), device=device)
            batch = apply_selector_batch_ablation(
                batch,
                pad_token_id=int(model_config.pad_token_id),
                ablate_obs=bool(args.ablate_obs),
                ablate_candidate=bool(args.ablate_candidate),
                max_history_frames=int(args.max_history_frames_ablation),
                candidate_subset_size=int(args.candidate_subset_size),
            )
            optimizer.zero_grad(set_to_none=True)
            if alpha_optimizer is not None:
                alpha_optimizer.zero_grad(set_to_none=True)

            with build_autocast_context(device=device, amp_dtype=args.amp_dtype):
                outputs = model(batch)
                alpha_value = log_alpha.exp()
                losses = compute_dsac_losses(
                    outputs,
                    batch,
                    alpha=alpha_value,
                    config=dsac_config,
                )
                model_loss = losses["total_model_loss"]

            model_loss.backward()
            if float(args.grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip_norm))
            optimizer.step()

            if alpha_optimizer is not None:
                losses["alpha_loss"].backward()
                alpha_optimizer.step()

            soft_update(target_model, model, tau=float(dsac_config.target_update_tau))

            train_sums["critic_loss"] += float(losses["critic_loss"].detach())
            train_sums["actor_loss"] += float(losses["actor_loss"].detach())
            train_sums["bc_loss"] += float(losses["bc_loss"].detach())
            train_sums["entropy"] += float(losses["entropy"].detach())
            train_sums["expected_q"] += float(losses["expected_q"].detach())
            train_sums["expected_reward"] += float(losses["expected_reward"].detach())
            train_sums["q_target_mae"] += float(losses["q_target_mae"].detach())
            train_sums["top1_success_rate"] += float(losses["top1_success_rate"].detach())
            train_sums["alpha"] += float(log_alpha.detach().exp().item())
            if int(args.log_every) > 0 and (global_step == 1 or global_step % int(args.log_every) == 0):
                payload = {
                    "event": "rl_train_step",
                    "epoch": int(epoch),
                    "global_step": int(global_step),
                    "critic_loss": float(losses["critic_loss"].detach()),
                    "actor_loss": float(losses["actor_loss"].detach()),
                    "bc_loss": float(losses["bc_loss"].detach()),
                    "entropy": float(losses["entropy"].detach()),
                    "alpha": float(log_alpha.detach().exp().item()),
                    "expected_q": float(losses["expected_q"].detach()),
                    "expected_reward": float(losses["expected_reward"].detach()),
                    "q_target_mae": float(losses["q_target_mae"].detach()),
                    "top1_success_rate": float(losses["top1_success_rate"].detach()),
                }
                if bool(args.print_batch_stats):
                    payload.update(
                        {
                            "batch_positive_rate": float(batch["final_successes"].mean().detach().item()),
                            "batch_positive_groups": int(batch["final_successes"].amax(dim=-1).sum().detach().item()),
                            "batch_size": int(batch["final_successes"].shape[0]),
                        }
                    )
                print(json.dumps(payload, ensure_ascii=False))

        denom = max(1, int(args.steps_per_epoch))
        train_metrics = {key: value / denom for key, value in train_sums.items()}
        val_metrics = (
            evaluate_policy(
                model,
                val_buffer,
                device=device,
                amp_dtype=args.amp_dtype,
                alpha_value=log_alpha.detach().exp(),
                dsac_config=dsac_config,
                batch_size=int(args.batch_size),
                pad_token_id=int(model_config.pad_token_id),
                ablate_obs=bool(args.ablate_obs),
                ablate_candidate=bool(args.ablate_candidate),
                max_history_frames=int(args.max_history_frames_ablation),
                candidate_subset_size=int(args.candidate_subset_size),
            )
            if len(val_buffer) > 0
            else {}
        )
        train_eval_metrics = evaluate_policy(
            model,
            train_buffer,
            device=device,
            amp_dtype=args.amp_dtype,
            alpha_value=log_alpha.detach().exp(),
            dsac_config=dsac_config,
            batch_size=int(args.batch_size),
            pad_token_id=int(model_config.pad_token_id),
            ablate_obs=bool(args.ablate_obs),
            ablate_candidate=bool(args.ablate_candidate),
            max_history_frames=int(args.max_history_frames_ablation),
            candidate_subset_size=int(args.candidate_subset_size),
        )

        metric = float(val_metrics.get("top1_success_rate", train_eval_metrics["top1_success_rate"]))
        save_checkpoint(
            output_dir / "last.ckpt",
            model=model,
            target_model=target_model,
            optimizer=optimizer,
            alpha_optimizer=alpha_optimizer,
            log_alpha=log_alpha,
            epoch=epoch,
            step=global_step,
            args=args,
            model_config=model_config,
            dsac_config=dsac_config,
            best_metric=max(best_metric, metric),
            init_checkpoint=str(args.init_checkpoint),
        )
        if metric >= best_metric:
            best_metric = metric
            save_checkpoint(
                output_dir / "best.ckpt",
                model=model,
                target_model=target_model,
                optimizer=optimizer,
                alpha_optimizer=alpha_optimizer,
                log_alpha=log_alpha,
                epoch=epoch,
                step=global_step,
                args=args,
                model_config=model_config,
                dsac_config=dsac_config,
                best_metric=best_metric,
                init_checkpoint=str(args.init_checkpoint),
            )

        epoch_summary = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "train_online": train_metrics,
            "train_eval": train_eval_metrics,
            "val": val_metrics,
            "alpha": float(log_alpha.detach().exp().item()),
            "best_metric": float(best_metric),
        }
        history.append(epoch_summary)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(epoch_summary, indent=2))


if __name__ == "__main__":
    main()
