from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]

from b2ff.data.dataset import (  # noqa: E402
    MilestoneFailureGroup,
    collate_grouped_milestone_batch,
    group_to_replay_transition,
    load_grouped_failure_examples,
    parse_path_list,
    resolve_record_files,
)


@dataclass
class ReplayBufferStats:
    num_groups: int
    num_candidate_actions: int
    positive_actions: int
    positive_groups: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "num_groups": int(self.num_groups),
            "num_candidate_actions": int(self.num_candidate_actions),
            "positive_actions": int(self.positive_actions),
            "positive_groups": int(self.positive_groups),
        }


class GroupedOfflineReplayBuffer:
    def __init__(
        self,
        groups: Sequence[MilestoneFailureGroup],
        *,
        pad_token_id: int,
        seed: int = 0,
    ) -> None:
        self.groups = list(groups)
        self.pad_token_id = int(pad_token_id)
        self.rng = random.Random(int(seed))

    def __len__(self) -> int:
        return len(self.groups)

    def stats(self) -> ReplayBufferStats:
        num_candidate_actions = sum(group.num_candidates for group in self.groups)
        positive_actions = sum(int(sum(group.final_successes)) for group in self.groups)
        positive_groups = sum(int(max(group.final_successes) > 0) for group in self.groups)
        return ReplayBufferStats(
            num_groups=len(self.groups),
            num_candidate_actions=num_candidate_actions,
            positive_actions=positive_actions,
            positive_groups=positive_groups,
        )

    def sample_groups(self, batch_size: int) -> List[MilestoneFailureGroup]:
        if not self.groups:
            raise ValueError("Replay buffer is empty.")
        batch_size = max(1, int(batch_size))
        if batch_size >= len(self.groups):
            indices = [self.rng.randrange(len(self.groups)) for _ in range(batch_size)]
        else:
            indices = self.rng.sample(range(len(self.groups)), k=batch_size)
        return [self.groups[idx] for idx in indices]

    def sample_batch(self, batch_size: int) -> Dict[str, object]:
        return collate_grouped_milestone_batch(
            self.sample_groups(batch_size),
            pad_token_id=self.pad_token_id,
        )

    def iter_batches(self, batch_size: int, *, shuffle: bool = False) -> Iterable[Dict[str, object]]:
        if not self.groups:
            return
        indices = list(range(len(self.groups)))
        if shuffle:
            self.rng.shuffle(indices)
        for start in range(0, len(indices), max(1, int(batch_size))):
            chunk = indices[start : start + max(1, int(batch_size))]
            yield collate_grouped_milestone_batch(
                [self.groups[idx] for idx in chunk],
                pad_token_id=self.pad_token_id,
            )

    def export_transitions_jsonl(self, output_path: str | Path) -> None:
        path = Path(output_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for group in self.groups:
                handle.write(json.dumps(group_to_replay_transition(group).to_dict(), ensure_ascii=False) + "\n")


def load_grouped_replay_buffer(
    paths: Sequence[str],
    *,
    expected_group_size: int = 0,
    pad_token_id: int,
    seed: int = 0,
) -> Tuple[GroupedOfflineReplayBuffer, Dict[str, object], List[Path]]:
    record_files = resolve_record_files(paths)
    groups, summary = load_grouped_failure_examples(record_files, expected_group_size=int(expected_group_size))
    buffer = GroupedOfflineReplayBuffer(groups, pad_token_id=int(pad_token_id), seed=int(seed))
    combined_summary = dict(summary)
    combined_summary["replay_buffer"] = buffer.stats().to_dict()
    return buffer, combined_summary, record_files


def load_grouped_replay_buffer_from_text(
    path_text: str,
    *,
    expected_group_size: int = 0,
    pad_token_id: int,
    seed: int = 0,
) -> Tuple[GroupedOfflineReplayBuffer, Dict[str, object], List[Path]]:
    return load_grouped_replay_buffer(
        resolve_record_files(parse_path_list(path_text)),
        expected_group_size=int(expected_group_size),
        pad_token_id=int(pad_token_id),
        seed=int(seed),
    )

