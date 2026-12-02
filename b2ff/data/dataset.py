from __future__ import annotations

import glob
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset



from b2ff.selector.model import DEFAULT_CANDIDATE_TYPE_TO_ID


@dataclass
class MilestoneCandidateRecord:
    task_id: str
    task_index: int
    episode_id: int
    failure_id: str
    active_index: int
    candidate_index: int
    candidate_slot: int
    candidate_type: str
    candidate_type_id: int
    delta_index: int
    reward: float
    final_success: int
    recovery_steps: int
    recovery_chunks: int
    retry_count: int
    obs_token_ids: List[int]
    history_token_ids: List[List[int]]
    candidate_token_ids: List[int]
    obs_path_or_key: str
    history_path_or_key: str
    candidate_milestone_path_or_key: str
    obs_feature_path_or_key: str
    history_feature_path_or_key: str
    candidate_feature_path_or_key: str
    source_file: str
    raw_record: Dict[str, object]


@dataclass
class MilestoneFailureGroup:
    task_id: str
    task_index: int
    episode_id: int
    failure_id: str
    active_index: int
    obs_token_ids: List[int]
    history_token_ids: List[List[int]]
    candidate_token_ids: List[List[int]]
    candidate_indices: List[int]
    candidate_slots: List[int]
    candidate_type_ids: List[int]
    delta_indices: List[int]
    rewards: List[float]
    final_successes: List[int]
    recovery_steps: List[int]
    recovery_chunks: List[int]
    retry_counts: List[int]
    label_index: int
    obs_path_or_key: str
    history_path_or_key: str
    candidate_paths: List[str]
    obs_feature_path_or_key: str
    history_feature_path_or_key: str
    candidate_feature_paths: List[str]
    source_files: List[str]
    raw_records: List[Dict[str, object]]

    @property
    def num_candidates(self) -> int:
        return len(self.candidate_indices)


@dataclass
class SelectorReplayTransition:
    failure_id: str
    task_id: str
    episode_id: int
    active_index: int
    candidate_indices: List[int]
    delta_indices: List[int]
    rewards: List[float]
    dones: List[bool]
    obs_token_ids: List[int]
    history_token_ids: List[List[int]]
    candidate_token_ids: List[List[int]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "failure_id": str(self.failure_id),
            "task_id": str(self.task_id),
            "episode_id": int(self.episode_id),
            "active_index": int(self.active_index),
            "candidate_indices": [int(x) for x in self.candidate_indices],
            "delta_indices": [int(x) for x in self.delta_indices],
            "rewards": [float(x) for x in self.rewards],
            "dones": [bool(x) for x in self.dones],
            "obs_token_ids": list(self.obs_token_ids),
            "history_token_ids": [list(x) for x in self.history_token_ids],
            "candidate_token_ids": [list(x) for x in self.candidate_token_ids],
        }


class MilestoneSelectorGroupedDataset(Dataset):
    def __init__(self, groups: Sequence[MilestoneFailureGroup]):
        self.groups = list(groups)

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> MilestoneFailureGroup:
        return self.groups[index]


class MilestoneSelectorCandidateDataset(Dataset):
    def __init__(self, records: Sequence[MilestoneCandidateRecord]):
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> MilestoneCandidateRecord:
        return self.records[index]


def parse_path_list(text: str) -> List[str]:
    return [part.strip() for part in str(text).split(",") if part.strip()]


def resolve_record_files(paths: Sequence[str]) -> List[Path]:
    resolved: List[Path] = []
    for raw_path in paths:
        text = str(raw_path).strip()
        if not text:
            continue
        if any(ch in text for ch in ["*", "?", "["]):
            resolved.extend(Path(match).expanduser().resolve() for match in sorted(glob.glob(text, recursive=True)))
            continue
        path = Path(text).expanduser().resolve()
        if path.is_file():
            # Support text manifests that list one records.jsonl path per line.
            if path.suffix.lower() == ".txt":
                listed_paths = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                resolved.extend(resolve_record_files(listed_paths))
                continue
            resolved.append(path)
            continue
        if path.is_dir():
            nested = sorted(path.rglob("records.jsonl"))
            if nested:
                resolved.extend(nested)
            else:
                resolved.extend(sorted(path.glob("*.jsonl")))
            continue
        raise FileNotFoundError(f"Could not resolve dataset path: {text}")
    unique = sorted({str(path): path for path in resolved}.values(), key=lambda path: str(path))
    if not unique:
        raise FileNotFoundError(f"No record files found from inputs: {list(paths)}")
    return unique


def parse_task_index(task_id: str) -> int:
    match = re.search(r"(\d+)$", str(task_id))
    return -1 if match is None else int(match.group(1))


def _normalize_token_list(value) -> List[int]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            value = json.loads(value)
        except Exception:
            return []
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().to(dtype=torch.long).reshape(-1).tolist()
    return [int(x) for x in value]


def _normalize_history_token_list(value) -> List[List[int]]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            value = json.loads(value)
        except Exception:
            return []
    normalized: List[List[int]] = []
    for item in value:
        normalized.append(_normalize_token_list(item))
    return normalized


def _coerce_int(value, default: int) -> int:
    if value is None:
        return int(default)
    return int(value)


def _choose_candidate_token_ids(record: Dict[str, object]) -> List[int]:
    for key in ("candidate_token_ids", "milestone_embed", "candidate_embed", "candidate_tokens"):
        if key in record and record.get(key) is not None:
            tokens = _normalize_token_list(record.get(key))
            if tokens:
                return tokens
    return []


def _choose_obs_token_ids(record: Dict[str, object]) -> List[int]:
    for key in ("obs_token_ids", "obs_embed", "obs_tokens"):
        if key in record and record.get(key) is not None:
            tokens = _normalize_token_list(record.get(key))
            if tokens:
                return tokens
    return []


def _choose_history_token_ids(record: Dict[str, object]) -> List[List[int]]:
    for key in ("history_token_ids", "history_embed", "history_tokens"):
        if key in record and record.get(key) is not None:
            return _normalize_history_token_list(record.get(key))
    return []


def load_candidate_records(record_files: Sequence[Path]) -> Tuple[List[MilestoneCandidateRecord], Dict[str, object]]:
    records: List[MilestoneCandidateRecord] = []
    num_lines = 0
    for record_file in record_files:
        with record_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                num_lines += 1
                task_id = str(row.get("task_id", "") or "")
                candidate_type = str(row.get("candidate_type", "unknown") or "unknown")
                records.append(
                    MilestoneCandidateRecord(
                        task_id=task_id,
                        task_index=int(row.get("task_index", parse_task_index(task_id))),
                        episode_id=_coerce_int(row.get("episode_id", -1), -1),
                        failure_id=str(row.get("failure_id", "") or ""),
                        active_index=int(row.get("active_index", 0) or 0),
                        candidate_index=_coerce_int(row.get("candidate_index", -1), -1),
                        candidate_slot=_coerce_int(row.get("candidate_slot", row.get("candidate_slot_id", -1)), -1),
                        candidate_type=candidate_type,
                        candidate_type_id=int(
                            row.get(
                                "candidate_type_id",
                                DEFAULT_CANDIDATE_TYPE_TO_ID.get(candidate_type, DEFAULT_CANDIDATE_TYPE_TO_ID["unknown"]),
                            )
                        ),
                        delta_index=int(row.get("delta_index", 0) or 0),
                        reward=float(row.get("reward", row.get("final_success", 0) or 0.0) or 0.0),
                        final_success=int(row.get("final_success", 0) or 0),
                        recovery_steps=int(row.get("recovery_steps", 0) or 0),
                        recovery_chunks=int(row.get("recovery_chunks", 0) or 0),
                        retry_count=int(row.get("retry_count", 0) or 0),
                        obs_token_ids=_choose_obs_token_ids(row),
                        history_token_ids=_choose_history_token_ids(row),
                        candidate_token_ids=_choose_candidate_token_ids(row),
                        obs_path_or_key=str(row.get("obs_path_or_key", "") or row.get("obs_path", "") or ""),
                        history_path_or_key=str(row.get("history_path_or_key", "") or ""),
                        candidate_milestone_path_or_key=str(
                            row.get("candidate_milestone_path_or_key", "")
                            or row.get("candidate_subgoal_path", "")
                            or row.get("candidate_path", "")
                            or ""
                        ),
                        obs_feature_path_or_key=str(row.get("obs_feature_path_or_key", "") or ""),
                        history_feature_path_or_key=str(row.get("history_feature_path_or_key", "") or ""),
                        candidate_feature_path_or_key=str(
                            row.get("candidate_feature_path_or_key", "")
                            or row.get("candidate_token_ids_path", "")
                            or ""
                        ),
                        source_file=str(record_file),
                        raw_record=row,
                    )
                )
    summary = {
        "num_record_files": int(len(record_files)),
        "num_records": int(len(records)),
        "num_lines": int(num_lines),
        "num_failures": int(len({record.failure_id for record in records if record.failure_id})),
    }
    return records, summary


def _candidate_sort_key(record: MilestoneCandidateRecord) -> Tuple[int, int, int]:
    return (int(record.candidate_slot), int(record.delta_index), int(record.candidate_index))


def choose_label_index(group: Sequence[MilestoneCandidateRecord]) -> int:
    best_idx = 0
    best_key = (
        int(group[0].final_success),
        -int(group[0].recovery_steps),
        -int(group[0].retry_count),
        -abs(int(group[0].delta_index)),
        -int(group[0].candidate_slot),
    )
    for idx in range(1, len(group)):
        record = group[idx]
        key = (
            int(record.final_success),
            -int(record.recovery_steps),
            -int(record.retry_count),
            -abs(int(record.delta_index)),
            -int(record.candidate_slot),
        )
        if key > best_key:
            best_idx = idx
            best_key = key
    return int(best_idx)


def build_failure_group(failure_id: str, records: Sequence[MilestoneCandidateRecord]) -> MilestoneFailureGroup:
    ordered = sorted(records, key=_candidate_sort_key)
    first = ordered[0]
    obs_token_ids = list(first.obs_token_ids)
    history_token_ids = [list(x) for x in first.history_token_ids]
    for record in ordered[1:]:
        if list(record.obs_token_ids) != obs_token_ids:
            raise ValueError(f"failure_id={failure_id} has inconsistent obs_token_ids across candidates.")
        if [list(x) for x in record.history_token_ids] != history_token_ids:
            raise ValueError(f"failure_id={failure_id} has inconsistent history_token_ids across candidates.")
    return MilestoneFailureGroup(
        task_id=str(first.task_id),
        task_index=int(first.task_index),
        episode_id=int(first.episode_id),
        failure_id=str(failure_id),
        active_index=int(first.active_index),
        obs_token_ids=obs_token_ids,
        history_token_ids=history_token_ids,
        candidate_token_ids=[list(record.candidate_token_ids) for record in ordered],
        candidate_indices=[int(record.candidate_index) for record in ordered],
        candidate_slots=[int(record.candidate_slot) for record in ordered],
        candidate_type_ids=[int(record.candidate_type_id) for record in ordered],
        delta_indices=[int(record.delta_index) for record in ordered],
        rewards=[float(record.reward) for record in ordered],
        final_successes=[int(record.final_success) for record in ordered],
        recovery_steps=[int(record.recovery_steps) for record in ordered],
        recovery_chunks=[int(record.recovery_chunks) for record in ordered],
        retry_counts=[int(record.retry_count) for record in ordered],
        label_index=choose_label_index(ordered),
        obs_path_or_key=str(first.obs_path_or_key),
        history_path_or_key=str(first.history_path_or_key),
        candidate_paths=[str(record.candidate_milestone_path_or_key) for record in ordered],
        obs_feature_path_or_key=str(first.obs_feature_path_or_key),
        history_feature_path_or_key=str(first.history_feature_path_or_key),
        candidate_feature_paths=[str(record.candidate_feature_path_or_key) for record in ordered],
        source_files=sorted({str(record.source_file) for record in ordered}),
        raw_records=[dict(record.raw_record) for record in ordered],
    )


def group_candidate_records(
    records: Sequence[MilestoneCandidateRecord],
    *,
    expected_group_size: int = 0,
) -> Tuple[List[MilestoneFailureGroup], Dict[str, object]]:
    grouped: Dict[Tuple[str, str], List[MilestoneCandidateRecord]] = {}
    for record in records:
        if not record.failure_id:
            raise ValueError(f"Encountered empty failure_id in source file: {record.source_file}")
        # failure_id is reused across different collection runs for the same
        # task / episode / family, so grouping only by failure_id can
        # accidentally merge incompatible observations from multiple files.
        grouped.setdefault((record.source_file, record.failure_id), []).append(record)
    groups: List[MilestoneFailureGroup] = []
    skipped: List[Dict[str, object]] = []
    for (source_file, failure_id), failure_records in sorted(grouped.items(), key=lambda item: item[0]):
        if int(expected_group_size) > 0 and len(failure_records) != int(expected_group_size):
            skipped.append(
                {
                    "failure_id": failure_id,
                    "source_file": source_file,
                    "reason": "unexpected_group_size",
                    "group_size": int(len(failure_records)),
                    "expected_group_size": int(expected_group_size),
                }
            )
            continue
        try:
            groups.append(build_failure_group(failure_id, failure_records))
        except Exception as exc:
            skipped.append(
                {
                    "failure_id": failure_id,
                    "source_file": source_file,
                    "reason": "parse_error",
                    "error": str(exc),
                }
            )
    summary = {
        "num_failure_groups": int(len(grouped)),
        "num_examples": int(len(groups)),
        "skipped_groups": skipped,
    }
    return groups, summary


def load_grouped_failure_examples(
    record_files: Sequence[Path],
    *,
    expected_group_size: int = 0,
) -> Tuple[List[MilestoneFailureGroup], Dict[str, object]]:
    candidate_records, record_summary = load_candidate_records(record_files)
    groups, group_summary = group_candidate_records(candidate_records, expected_group_size=expected_group_size)
    summary = dict(record_summary)
    summary.update(group_summary)
    return groups, summary


def infer_visual_vocab_size(groups: Sequence[MilestoneFailureGroup], minimum_vocab_size: int = 32768) -> int:
    max_token = -1
    for group in groups:
        if group.obs_token_ids:
            max_token = max(max_token, max(group.obs_token_ids))
        for history_tokens in group.history_token_ids:
            if history_tokens:
                max_token = max(max_token, max(history_tokens))
        for candidate_tokens in group.candidate_token_ids:
            if candidate_tokens:
                max_token = max(max_token, max(candidate_tokens))
    return max(int(minimum_vocab_size), int(max_token) + 1)


def split_grouped_examples(
    groups: Sequence[MilestoneFailureGroup],
    *,
    val_ratio: float,
    seed: int,
) -> Tuple[List[MilestoneFailureGroup], List[MilestoneFailureGroup]]:
    if float(val_ratio) <= 0.0:
        return list(groups), []
    shuffled = list(groups)
    rng = random.Random(int(seed))
    rng.shuffle(shuffled)
    val_size = max(1, int(round(len(shuffled) * float(val_ratio))))
    val_size = min(val_size, max(0, len(shuffled) - 1))
    if val_size <= 0:
        return shuffled, []
    return shuffled[val_size:], shuffled[:val_size]


def _pad_sequences(sequences: Sequence[Sequence[int]], pad_token_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max((len(seq) for seq in sequences), default=0)
    tokens = torch.full((len(sequences), max_len), fill_value=int(pad_token_id), dtype=torch.long)
    mask = torch.zeros((len(sequences), max_len), dtype=torch.bool)
    for row_idx, sequence in enumerate(sequences):
        if not sequence:
            continue
        row = torch.tensor(list(sequence), dtype=torch.long)
        tokens[row_idx, : row.numel()] = row
        mask[row_idx, : row.numel()] = True
    return tokens, mask


def collate_grouped_milestone_batch(
    groups: Sequence[MilestoneFailureGroup],
    *,
    pad_token_id: int,
) -> Dict[str, object]:
    if not groups:
        raise ValueError("Cannot collate an empty batch.")

    batch_size = len(groups)
    obs_tokens, obs_mask = _pad_sequences([group.obs_token_ids for group in groups], pad_token_id=pad_token_id)

    max_history_frames = max((len(group.history_token_ids) for group in groups), default=0)
    max_history_len = max(
        (len(frame) for group in groups for frame in group.history_token_ids),
        default=0,
    )
    history_tokens = torch.full(
        (batch_size, max_history_frames, max_history_len),
        fill_value=int(pad_token_id),
        dtype=torch.long,
    )
    history_mask = torch.zeros((batch_size, max_history_frames, max_history_len), dtype=torch.bool)

    max_candidates = max(group.num_candidates for group in groups)
    max_candidate_len = max(
        (len(tokens) for group in groups for tokens in group.candidate_token_ids),
        default=0,
    )
    candidate_tokens = torch.full(
        (batch_size, max_candidates, max_candidate_len),
        fill_value=int(pad_token_id),
        dtype=torch.long,
    )
    candidate_mask = torch.zeros((batch_size, max_candidates, max_candidate_len), dtype=torch.bool)
    candidate_slot_mask = torch.zeros((batch_size, max_candidates), dtype=torch.bool)

    candidate_indices = torch.full((batch_size, max_candidates), fill_value=-1, dtype=torch.long)
    candidate_slots = torch.full((batch_size, max_candidates), fill_value=-1, dtype=torch.long)
    candidate_type_ids = torch.zeros((batch_size, max_candidates), dtype=torch.long)
    delta_indices = torch.zeros((batch_size, max_candidates), dtype=torch.long)
    rewards = torch.zeros((batch_size, max_candidates), dtype=torch.float32)
    final_successes = torch.zeros((batch_size, max_candidates), dtype=torch.float32)
    recovery_steps = torch.zeros((batch_size, max_candidates), dtype=torch.long)
    recovery_chunks = torch.zeros((batch_size, max_candidates), dtype=torch.long)
    retry_counts = torch.zeros((batch_size, max_candidates), dtype=torch.long)
    label_index = torch.zeros((batch_size,), dtype=torch.long)
    active_index = torch.zeros((batch_size,), dtype=torch.long)
    task_index = torch.zeros((batch_size,), dtype=torch.long)
    episode_id = torch.zeros((batch_size,), dtype=torch.long)

    for batch_idx, group in enumerate(groups):
        active_index[batch_idx] = int(group.active_index)
        task_index[batch_idx] = int(group.task_index)
        episode_id[batch_idx] = int(group.episode_id)
        label_index[batch_idx] = int(group.label_index)
        for hist_idx, frame in enumerate(group.history_token_ids):
            if not frame:
                continue
            frame_tensor = torch.tensor(list(frame), dtype=torch.long)
            history_tokens[batch_idx, hist_idx, : frame_tensor.numel()] = frame_tensor
            history_mask[batch_idx, hist_idx, : frame_tensor.numel()] = True
        for cand_idx, tokens in enumerate(group.candidate_token_ids):
            candidate_slot_mask[batch_idx, cand_idx] = True
            candidate_indices[batch_idx, cand_idx] = int(group.candidate_indices[cand_idx])
            candidate_slots[batch_idx, cand_idx] = int(group.candidate_slots[cand_idx])
            candidate_type_ids[batch_idx, cand_idx] = int(group.candidate_type_ids[cand_idx])
            delta_indices[batch_idx, cand_idx] = int(group.delta_indices[cand_idx])
            rewards[batch_idx, cand_idx] = float(group.rewards[cand_idx])
            final_successes[batch_idx, cand_idx] = float(group.final_successes[cand_idx])
            recovery_steps[batch_idx, cand_idx] = int(group.recovery_steps[cand_idx])
            recovery_chunks[batch_idx, cand_idx] = int(group.recovery_chunks[cand_idx])
            retry_counts[batch_idx, cand_idx] = int(group.retry_counts[cand_idx])
            if not tokens:
                continue
            token_tensor = torch.tensor(list(tokens), dtype=torch.long)
            candidate_tokens[batch_idx, cand_idx, : token_tensor.numel()] = token_tensor
            candidate_mask[batch_idx, cand_idx, : token_tensor.numel()] = True

    return {
        "obs_tokens": obs_tokens,
        "obs_mask": obs_mask,
        "history_tokens": history_tokens,
        "history_mask": history_mask,
        "candidate_tokens": candidate_tokens,
        "candidate_mask": candidate_mask,
        "candidate_slot_mask": candidate_slot_mask,
        "candidate_indices": candidate_indices,
        "candidate_slots": candidate_slots,
        "candidate_type_ids": candidate_type_ids,
        "delta_indices": delta_indices,
        "rewards": rewards,
        "final_successes": final_successes,
        "recovery_steps": recovery_steps,
        "recovery_chunks": recovery_chunks,
        "retry_counts": retry_counts,
        "label_index": label_index,
        "active_index": active_index,
        "task_index": task_index,
        "episode_id": episode_id,
        "failure_ids": [group.failure_id for group in groups],
        "task_ids": [group.task_id for group in groups],
        "obs_path_or_keys": [group.obs_path_or_key for group in groups],
        "history_path_or_keys": [group.history_path_or_key for group in groups],
        "candidate_paths": [list(group.candidate_paths) for group in groups],
        "source_files": [list(group.source_files) for group in groups],
    }


def group_to_replay_transition(group: MilestoneFailureGroup) -> SelectorReplayTransition:
    return SelectorReplayTransition(
        failure_id=str(group.failure_id),
        task_id=str(group.task_id),
        episode_id=int(group.episode_id),
        active_index=int(group.active_index),
        candidate_indices=[int(x) for x in group.candidate_indices],
        delta_indices=[int(x) for x in group.delta_indices],
        rewards=[float(x) for x in group.rewards],
        dones=[True for _ in group.final_successes],
        obs_token_ids=list(group.obs_token_ids),
        history_token_ids=[list(x) for x in group.history_token_ids],
        candidate_token_ids=[list(x) for x in group.candidate_token_ids],
    )
