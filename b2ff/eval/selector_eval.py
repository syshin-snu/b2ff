#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[2]

from b2ff.data.dataset import (  # noqa: E402
    MilestoneSelectorGroupedDataset,
    collate_grouped_milestone_batch,
    load_grouped_failure_examples,
    parse_path_list,
    resolve_record_files,
)
from b2ff.selector.model import load_model_from_checkpoint  # noqa: E402
from b2ff.utils.output_roots import default_output_dir  # noqa: E402
from b2ff.selector.ablation import apply_selector_batch_ablation  # noqa: E402


POLICIES = ("curr_only", "prev_only", "near_only", "heuristic", "learned", "oracle")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate milestone-selector recovery policies on grouped counterfactual data.")
    parser.add_argument("--records_paths", type=str, required=True, help="Comma-separated files, dirs, or globs.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--expected_group_size", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--debug_policy", type=str, default="learned", choices=list(POLICIES))
    parser.add_argument("--debug_max_groups", type=int, default=20)
    parser.add_argument("--debug_save_gif", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--debug_gif_ms", type=int, default=700)
    parser.add_argument("--ablate_obs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ablate_candidate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--max_eval_history_frames",
        type=int,
        default=-1,
        help="Keep only the last N history frames during eval; 0 removes history, -1 keeps checkpoint/default inputs.",
    )
    parser.add_argument(
        "--candidate_subset_size",
        type=int,
        default=0,
        help="Keep only the first N candidate slots during eval; 0 keeps all candidates.",
    )
    parser.add_argument(
        "--candidate_keep_deltas",
        type=str,
        default="",
        help="Comma-separated candidate delta indices to keep, e.g. '-1,0,1,4'. Overrides candidate_subset_size.",
    )
    return parser.parse_args()


def resolve_device(device_text: str) -> torch.device:
    if str(device_text) == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(str(device_text))


def move_batch_to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    moved: Dict[str, object] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def _choose_index_from_delta(delta_indices: torch.Tensor, desired_delta: int) -> torch.Tensor:
    matches = delta_indices.eq(int(desired_delta))
    any_match = matches.any(dim=-1)
    fallback = delta_indices.abs().argmin(dim=-1)
    if not bool(any_match.any()):
        return fallback
    first_match = matches.float().argmax(dim=-1)
    return torch.where(any_match, first_match, fallback)


def _build_policy_indices(batch: Dict[str, torch.Tensor], outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    logits = outputs["logits"]
    heuristic_scores = outputs["heuristic_scores"]
    return {
        "curr_only": _choose_index_from_delta(batch["delta_indices"], desired_delta=0),
        "prev_only": _choose_index_from_delta(batch["delta_indices"], desired_delta=-1),
        "near_only": _choose_index_from_delta(batch["delta_indices"], desired_delta=1),
        "heuristic": heuristic_scores.argmax(dim=-1),
        "learned": logits.argmax(dim=-1),
        "oracle": batch["final_successes"].argmax(dim=-1),
    }


def _parse_keep_deltas(text: str) -> tuple[int, ...]:
    values: list[int] = []
    for item in str(text or "").split(","):
        item = item.strip()
        if not item:
            continue
        values.append(int(item))
    return tuple(values)


def _update_metrics(
    metrics: Dict[str, Dict[str, float]],
    *,
    policy: str,
    final_success: torch.Tensor,
    recovery_steps: torch.Tensor,
    selected_delta: torch.Tensor,
) -> None:
    metrics[policy]["num_groups"] += int(final_success.numel())
    metrics[policy]["success_rate"] += float(final_success.float().sum().item())
    metrics[policy]["avg_recovery_steps"] += float(recovery_steps.float().sum().item())
    metrics[policy]["avg_selected_delta"] += float(selected_delta.float().sum().item())


def _path_exists(path_text: str) -> bool:
    text = str(path_text or "").strip()
    return bool(text) and Path(text).is_file()


def _load_history_frames(path_text: str) -> List[str]:
    text = str(path_text or "").strip()
    if not text:
        return []
    path = Path(text)
    if not path.is_file():
        return []
    if path.suffix.lower() == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
        history_paths = payload.get("history_paths", [])
        if isinstance(history_paths, list):
            return [str(item) for item in history_paths if _path_exists(str(item))]
        return []
    if _path_exists(text):
        return [text]
    return []


def _annotate_image(path_text: str, caption: str) -> Image.Image | None:
    if not _path_exists(path_text):
        return None
    image = Image.open(path_text).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 28), fill=(0, 0, 0))
    draw.text((8, 6), str(caption), fill=(255, 255, 255))
    return image


def _save_debug_gif(
    output_path: Path,
    *,
    history_paths: List[str],
    obs_path: str,
    candidate_path: str,
    caption_prefix: str,
    gif_ms: int,
) -> tuple[str, str]:
    frames: List[Image.Image] = []
    for idx, history_path in enumerate(history_paths):
        image = _annotate_image(history_path, f"{caption_prefix} history[{idx}]")
        if image is not None:
            frames.append(image)
    obs_image = _annotate_image(obs_path, f"{caption_prefix} obs")
    if obs_image is not None:
        frames.append(obs_image)
    candidate_image = _annotate_image(candidate_path, f"{caption_prefix} selected milestone")
    if candidate_image is not None:
        frames.append(candidate_image)
    if not frames:
        return "", "missing_source_images"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(gif_ms),
        loop=0,
    )
    return str(output_path), "saved"


def main() -> None:
    args = parse_args()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if str(args.output_dir).strip()
        else default_output_dir("milestone_selector_eval")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    record_files = resolve_record_files(parse_path_list(args.records_paths))
    groups, summary = load_grouped_failure_examples(record_files, expected_group_size=int(args.expected_group_size))
    (output_dir / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    model, checkpoint = load_model_from_checkpoint(args.checkpoint, map_location="cpu")
    device = resolve_device(args.device)
    model = model.to(device)
    model.eval()

    pad_token_id = int(checkpoint["model_config"]["pad_token_id"])
    data_loader = DataLoader(
        MilestoneSelectorGroupedDataset(groups),
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda batch: collate_grouped_milestone_batch(batch, pad_token_id=pad_token_id),
    )

    metrics = {
        policy: {
            "num_groups": 0,
            "success_rate": 0.0,
            "avg_recovery_steps": 0.0,
            "avg_selected_delta": 0.0,
        }
        for policy in POLICIES
    }
    prediction_rows: List[Dict[str, object]] = []
    debug_rows: List[Dict[str, object]] = []
    debug_policy = str(args.debug_policy)
    debug_dir = output_dir / "debug"
    candidate_keep_deltas = _parse_keep_deltas(str(args.candidate_keep_deltas))

    with torch.no_grad():
        for batch in data_loader:
            batch = move_batch_to_device(batch, device=device)
            batch = apply_selector_batch_ablation(
                batch,
                pad_token_id=pad_token_id,
                ablate_obs=bool(args.ablate_obs),
                ablate_candidate=bool(args.ablate_candidate),
                max_history_frames=int(args.max_eval_history_frames),
                candidate_subset_size=0 if candidate_keep_deltas else int(args.candidate_subset_size),
                candidate_keep_deltas=candidate_keep_deltas,
            )
            outputs = model(batch)
            policy_indices = _build_policy_indices(batch, outputs)
            batch_indices = torch.arange(batch["obs_tokens"].shape[0], device=device)

            logits_cpu = outputs["logits"].detach().cpu().tolist()
            heuristic_cpu = outputs["heuristic_scores"].detach().cpu().tolist()
            final_successes_cpu = batch["final_successes"].detach().cpu().tolist()
            candidate_indices_cpu = batch["candidate_indices"].detach().cpu().tolist()
            delta_indices_cpu = batch["delta_indices"].detach().cpu().tolist()
            recovery_steps_cpu = batch["recovery_steps"].detach().cpu().tolist()

            for policy, indices in policy_indices.items():
                selected_success = batch["final_successes"][batch_indices, indices]
                selected_steps = batch["recovery_steps"][batch_indices, indices]
                selected_delta = batch["delta_indices"][batch_indices, indices]
                _update_metrics(
                    metrics,
                    policy=policy,
                    final_success=selected_success,
                    recovery_steps=selected_steps,
                    selected_delta=selected_delta,
                )

            for row_idx, failure_id in enumerate(batch["failure_ids"]):
                row = {
                    "failure_id": str(failure_id),
                    "task_id": str(batch["task_ids"][row_idx]),
                    "episode_id": int(batch["episode_id"][row_idx].item()),
                    "candidate_indices": [int(x) for x in candidate_indices_cpu[row_idx]],
                    "delta_indices": [int(x) for x in delta_indices_cpu[row_idx]],
                    "final_successes": [int(x) for x in final_successes_cpu[row_idx]],
                    "recovery_steps": [int(x) for x in recovery_steps_cpu[row_idx]],
                    "predicted_scores": [float(x) for x in logits_cpu[row_idx]],
                    "heuristic_scores": [float(x) for x in heuristic_cpu[row_idx]],
                    "obs_path_or_key": str(batch["obs_path_or_keys"][row_idx]),
                    "history_path_or_key": str(batch["history_path_or_keys"][row_idx]),
                    "candidate_paths": [str(x) for x in batch["candidate_paths"][row_idx]],
                }
                for policy, indices in policy_indices.items():
                    chosen_pos = int(indices[row_idx].item())
                    row[f"{policy}_group_index"] = int(chosen_pos)
                    row[f"{policy}_candidate_index"] = int(candidate_indices_cpu[row_idx][chosen_pos])
                    row[f"{policy}_delta_index"] = int(delta_indices_cpu[row_idx][chosen_pos])
                    row[f"{policy}_final_success"] = int(final_successes_cpu[row_idx][chosen_pos])
                    row[f"{policy}_recovery_steps"] = int(recovery_steps_cpu[row_idx][chosen_pos])
                prediction_rows.append(row)
                debug_row = {
                    "failure_id": str(failure_id),
                    "task_id": str(batch["task_ids"][row_idx]),
                    "episode_id": int(batch["episode_id"][row_idx].item()),
                    "policy": debug_policy,
                    "selected_group_index": int(row[f"{debug_policy}_group_index"]),
                    "selected_candidate_index": int(row[f"{debug_policy}_candidate_index"]),
                    "selected_delta_index": int(row[f"{debug_policy}_delta_index"]),
                    "selected_final_success": int(row[f"{debug_policy}_final_success"]),
                    "selected_recovery_steps": int(row[f"{debug_policy}_recovery_steps"]),
                    "predicted_scores": [float(x) for x in logits_cpu[row_idx]],
                    "candidate_indices": [int(x) for x in candidate_indices_cpu[row_idx]],
                    "delta_indices": [int(x) for x in delta_indices_cpu[row_idx]],
                    "final_successes": [int(x) for x in final_successes_cpu[row_idx]],
                    "obs_path_or_key": str(batch["obs_path_or_keys"][row_idx]),
                    "history_path_or_key": str(batch["history_path_or_keys"][row_idx]),
                    "candidate_path": str(batch["candidate_paths"][row_idx][int(row[f"{debug_policy}_group_index"])]),
                }
                if len(debug_rows) < int(args.debug_max_groups):
                    history_paths = _load_history_frames(debug_row["history_path_or_key"])
                    if bool(args.debug_save_gif):
                        gif_path, gif_status = _save_debug_gif(
                            debug_dir / f"{debug_row['failure_id']}_{debug_policy}.gif",
                            history_paths=history_paths,
                            obs_path=debug_row["obs_path_or_key"],
                            candidate_path=debug_row["candidate_path"],
                            caption_prefix=f"{debug_policy} success={debug_row['selected_final_success']}",
                            gif_ms=int(args.debug_gif_ms),
                        )
                        debug_row["debug_gif_path"] = gif_path
                        debug_row["debug_gif_status"] = gif_status
                    debug_rows.append(debug_row)
                    if bool(args.verbose):
                        print(json.dumps({"event": "debug_eval_row", **debug_row}, ensure_ascii=False))

    normalized_metrics: Dict[str, Dict[str, float]] = {}
    for policy, values in metrics.items():
        denom = max(1, int(values["num_groups"]))
        normalized_metrics[policy] = {
            "num_groups": int(values["num_groups"]),
            "success_rate": float(values["success_rate"]) / denom,
            "avg_recovery_steps": float(values["avg_recovery_steps"]) / denom,
            "avg_selected_delta": float(values["avg_selected_delta"]) / denom,
        }

    (output_dir / "metrics.json").write_text(json.dumps(normalized_metrics, indent=2), encoding="utf-8")
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in prediction_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output_dir / "debug_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in debug_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    compact = {
        policy: {
            "success_rate": values["success_rate"],
            "avg_recovery_steps": values["avg_recovery_steps"],
        }
        for policy, values in normalized_metrics.items()
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
