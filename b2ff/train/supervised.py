#!/usr/bin/env python3
from __future__ import annotations

from b2ff import paths
import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[2]

from b2ff.data.dataset import (  # noqa: E402
    MilestoneSelectorGroupedDataset,
    collate_grouped_milestone_batch,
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
from b2ff.utils.output_roots import default_output_dir  # noqa: E402
from b2ff.selector.ablation import apply_selector_batch_ablation  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a milestone selector from counterfactual recovery records.")
    parser.add_argument("--data_paths", type=str, default="", help="Comma-separated files, dirs, or globs.")
    parser.add_argument("--train_paths", type=str, default="", help="Optional explicit training files.")
    parser.add_argument("--val_paths", type=str, default="", help="Optional explicit validation files.")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--init_projector_checkpoint", type=str, default="", help="Optional proxy/projector checkpoint used to initialize step/pair projectors.")
    parser.add_argument("--expected_group_size", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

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
    parser.add_argument("--num_critic_heads", type=int, default=0)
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

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--bce_weight", type=float, default=1.0)
    parser.add_argument("--grouped_softmax_weight", type=float, default=0.0)
    parser.add_argument("--positive_class_weight", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp_dtype", type=str, default="bf16", choices=["none", "bf16", "fp16"])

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
    parser.add_argument("--ablate_obs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ablate_candidate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--max_history_frames_ablation",
        type=int,
        default=-1,
        help="Keep only the last N history frames; 0 removes history, -1 keeps all history.",
    )
    parser.add_argument("--candidate_subset_size", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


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


def compute_losses(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    *,
    bce_weight: float,
    grouped_softmax_weight: float,
    positive_class_weight: float,
) -> Dict[str, torch.Tensor]:
    logits = outputs["logits"]
    slot_mask = batch["candidate_slot_mask"].bool()
    targets = batch["final_successes"].float()
    valid_logits = logits[slot_mask]
    valid_targets = targets[slot_mask]
    pos_weight = None
    if float(positive_class_weight) != 1.0:
        pos_weight = torch.tensor(float(positive_class_weight), device=valid_logits.device, dtype=valid_logits.dtype)
    bce_loss = F.binary_cross_entropy_with_logits(valid_logits, valid_targets, pos_weight=pos_weight)

    grouped_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
    if float(grouped_softmax_weight) > 0.0:
        positive_mass = targets.sum(dim=-1)
        valid_groups = positive_mass > 0
        if bool(valid_groups.any()):
            masked_logits = logits[valid_groups].masked_fill(~slot_mask[valid_groups], -1e9)
            soft_targets = targets[valid_groups] / positive_mass[valid_groups].unsqueeze(-1).clamp(min=1.0)
            grouped_loss = -(soft_targets * F.log_softmax(masked_logits, dim=-1)).sum(dim=-1).mean()

    total = float(bce_weight) * bce_loss + float(grouped_softmax_weight) * grouped_loss
    return {
        "loss": total,
        "bce_loss": bce_loss.detach(),
        "grouped_loss": grouped_loss.detach(),
    }


def evaluate_model(
    model: MilestoneSelector,
    data_loader: DataLoader,
    *,
    device: torch.device,
    amp_dtype: str,
    bce_weight: float,
    grouped_softmax_weight: float,
    positive_class_weight: float,
    pad_token_id: int,
    ablate_obs: bool,
    ablate_candidate: bool,
    max_history_frames: int,
    candidate_subset_size: int,
) -> Dict[str, float]:
    model.eval()
    totals = {
        "num_groups": 0,
        "loss": 0.0,
        "bce_loss": 0.0,
        "grouped_loss": 0.0,
        "top1_label_acc": 0.0,
        "top1_success_rate": 0.0,
        "oracle_success_rate": 0.0,
        "top1_recovery_steps": 0.0,
        "heuristic_success_rate": 0.0,
    }
    with torch.no_grad():
        for batch in data_loader:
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
                losses = compute_losses(
                    outputs,
                    batch,
                    bce_weight=bce_weight,
                    grouped_softmax_weight=grouped_softmax_weight,
                    positive_class_weight=positive_class_weight,
                )
            logits = outputs["logits"]
            heuristic_scores = outputs["heuristic_scores"]
            pred_index = logits.argmax(dim=-1)
            heuristic_index = heuristic_scores.argmax(dim=-1)
            batch_indices = torch.arange(logits.shape[0], device=logits.device)
            pred_success = batch["final_successes"][batch_indices, pred_index]
            heuristic_success = batch["final_successes"][batch_indices, heuristic_index]
            pred_steps = batch["recovery_steps"][batch_indices, pred_index]
            oracle_success = batch["final_successes"].amax(dim=-1)

            batch_size = int(logits.shape[0])
            totals["num_groups"] += batch_size
            totals["loss"] += float(losses["loss"]) * batch_size
            totals["bce_loss"] += float(losses["bce_loss"]) * batch_size
            totals["grouped_loss"] += float(losses["grouped_loss"]) * batch_size
            totals["top1_label_acc"] += float((pred_index == batch["label_index"]).float().sum().item())
            totals["top1_success_rate"] += float(pred_success.sum().item())
            totals["oracle_success_rate"] += float(oracle_success.sum().item())
            totals["top1_recovery_steps"] += float(pred_steps.float().sum().item())
            totals["heuristic_success_rate"] += float(heuristic_success.sum().item())

    denom = max(1, int(totals["num_groups"]))
    return {
        "num_groups": int(totals["num_groups"]),
        "loss": totals["loss"] / denom,
        "bce_loss": totals["bce_loss"] / denom,
        "grouped_loss": totals["grouped_loss"] / denom,
        "top1_label_acc": totals["top1_label_acc"] / denom,
        "top1_success_rate": totals["top1_success_rate"] / denom,
        "oracle_success_rate": totals["oracle_success_rate"] / denom,
        "top1_recovery_steps": totals["top1_recovery_steps"] / denom,
        "heuristic_success_rate": totals["heuristic_success_rate"] / denom,
    }


def save_checkpoint(
    output_path: Path,
    model: MilestoneSelector,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    args: argparse.Namespace,
    model_config: MilestoneSelectorConfig,
    best_metric: float,
) -> None:
    checkpoint = {
        "epoch": int(epoch),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "model_config": model_config.to_dict(),
        "train_args": vars(args),
        "best_metric": float(best_metric),
    }
    torch.save(checkpoint, output_path)


def load_groups_from_inputs(path_text: str, expected_group_size: int) -> Tuple[List[object], Dict[str, object], List[Path]]:
    files = resolve_record_files(parse_path_list(path_text))
    groups, summary = load_grouped_failure_examples(files, expected_group_size=expected_group_size)
    return groups, summary, files


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if str(args.output_dir).strip()
        else default_output_dir("milestone_selector_supervised_train")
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
        train_groups, val_groups = split_grouped_examples(all_groups, val_ratio=float(args.val_ratio), seed=int(args.seed))
        train_summary = {"num_examples": len(train_groups)}
        val_summary = {"num_examples": len(val_groups)}
        train_files = list(all_files)
        val_files = list(all_files)
        (output_dir / "all_data_summary.json").write_text(json.dumps(all_summary, indent=2), encoding="utf-8")

    if not train_groups:
        raise ValueError("Training split is empty.")

    token_embedding_weights = None
    if str(args.token_encoder_source) == "udvla":
        token_embedding_weights, pad_token_id = load_udvla_token_embedding(args, artifact_dir=output_dir / "_udvla_bootstrap")
        visual_vocab_size = int(token_embedding_weights.shape[0])
        token_dim = int(token_embedding_weights.shape[1])
    else:
        visual_vocab_size = infer_visual_vocab_size(train_groups + val_groups, minimum_vocab_size=int(args.minimum_visual_vocab_size))
        pad_token_id = int(visual_vocab_size)
        token_dim = int(args.hidden_dim)

    model_config = MilestoneSelectorConfig(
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
        learnable_token_encoder=bool(str(args.token_encoder_source) == "learned"),
        freeze_token_encoder=bool(str(args.token_encoder_source) == "udvla"),
        num_critic_heads=int(args.num_critic_heads),
        use_proxy_reconstructed_features=bool(args.use_proxy_reconstructed_features),
        proxy_feature_mode=str(args.proxy_feature_mode),
        proxy_frame_token_dim=int(args.proxy_frame_token_dim),
        proxy_full_token_count=int(args.proxy_full_token_count),
        proxy_wrist_token_count=int(args.proxy_wrist_token_count),
        proxy_vq_embed_dim=int(args.proxy_vq_embed_dim),
        proxy_history_window=int(args.proxy_history_window),
        proxy_candidate_window_mode=str(args.proxy_candidate_window_mode),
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
    device = resolve_device(args.device)
    model = model.to(device)

    train_dataset = MilestoneSelectorGroupedDataset(train_groups)
    val_dataset = MilestoneSelectorGroupedDataset(val_groups)
    collate_fn = lambda batch: collate_grouped_milestone_batch(batch, pad_token_id=int(pad_token_id))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    ) if val_groups else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    history_rows: List[Dict[str, object]] = []
    best_metric = -1.0
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        num_train_groups = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            batch = move_batch_to_device(batch, device=device)
            batch = apply_selector_batch_ablation(
                batch,
                pad_token_id=int(pad_token_id),
                ablate_obs=bool(args.ablate_obs),
                ablate_candidate=bool(args.ablate_candidate),
                max_history_frames=int(args.max_history_frames_ablation),
                candidate_subset_size=int(args.candidate_subset_size),
            )
            with build_autocast_context(device=device, amp_dtype=args.amp_dtype):
                outputs = model(batch)
                losses = compute_losses(
                    outputs,
                    batch,
                    bce_weight=float(args.bce_weight),
                    grouped_softmax_weight=float(args.grouped_softmax_weight),
                    positive_class_weight=float(args.positive_class_weight),
                )
                loss = losses["loss"] / max(1, int(args.grad_accum_steps))
            loss.backward()

            if step_idx % max(1, int(args.grad_accum_steps)) == 0:
                if float(args.grad_clip_norm) > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip_norm))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            batch_size = int(batch["obs_tokens"].shape[0])
            num_train_groups += batch_size
            epoch_loss += float(losses["loss"].detach()) * batch_size

        train_metrics = {
            "epoch": int(epoch),
            "train_loss": epoch_loss / max(1, num_train_groups),
            "num_train_groups": int(num_train_groups),
        }
        val_metrics = {}
        if val_loader is not None:
            val_metrics = evaluate_model(
                model,
                val_loader,
                device=device,
                amp_dtype=args.amp_dtype,
                bce_weight=float(args.bce_weight),
                grouped_softmax_weight=float(args.grouped_softmax_weight),
                positive_class_weight=float(args.positive_class_weight),
                pad_token_id=int(pad_token_id),
                ablate_obs=bool(args.ablate_obs),
                ablate_candidate=bool(args.ablate_candidate),
                max_history_frames=int(args.max_history_frames_ablation),
                candidate_subset_size=int(args.candidate_subset_size),
            )
        history_row = {**train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history_rows.append(history_row)
        (output_dir / "history.json").write_text(json.dumps(history_rows, indent=2), encoding="utf-8")

        metric = float(val_metrics.get("top1_success_rate", 0.0 if val_loader is not None else -train_metrics["train_loss"]))
        save_checkpoint(output_dir / "last.ckpt", model, optimizer, epoch, args, model_config, best_metric)
        if val_loader is None:
            if epoch == int(args.epochs):
                save_checkpoint(output_dir / "best.ckpt", model, optimizer, epoch, args, model_config, metric)
        elif metric >= best_metric:
            best_metric = metric
            save_checkpoint(output_dir / "best.ckpt", model, optimizer, epoch, args, model_config, best_metric)

    train_manifest = {
        "train_files": [str(path) for path in train_files],
        "val_files": [str(path) for path in val_files],
        "train_summary": train_summary,
        "val_summary": val_summary,
        "pad_token_id": int(pad_token_id),
        "visual_vocab_size": int(visual_vocab_size),
        "token_dim": int(token_dim),
    }
    (output_dir / "data_manifest.json").write_text(json.dumps(train_manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
