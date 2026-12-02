"""Split collected counterfactual records into train/val/test path lists for the selector trainers.

Finds every <family>/records.jsonl written by b2ff.eval.collect_counterfactual under the given roots and splits them
per failure family with a fixed seed (paper: 488 / 105 / 105 recovery-group files).

    python -m b2ff.data.make_splits --collection_roots outputs/cf/* --output_dir outputs/splits
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection_roots", nargs="+", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--test_ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    by_family: dict[str, list[str]] = defaultdict(list)
    for root in args.collection_roots:
        # family-level files only; the run-level records.jsonl duplicates them
        for path in sorted(Path(root).rglob("*/records.jsonl")):
            if path.parent.name in {"gripper_shift", "object_shift", "object_laydown"}:
                by_family[path.parent.name].append(str(path.resolve()))

    rng = random.Random(args.seed)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for family, paths in sorted(by_family.items()):
        rng.shuffle(paths)
        n_val, n_test = round(len(paths) * args.val_ratio), round(len(paths) * args.test_ratio)
        splits["val"] += paths[:n_val]
        splits["test"] += paths[n_val : n_val + n_test]
        splits["train"] += paths[n_val + n_test :]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, paths in splits.items():
        (out / f"train_paths_{name}.txt").write_text("".join(p + "\n" for p in paths))
    summary = {name: len(p) for name, p in splits.items()} | {"families": {k: len(v) for k, v in by_family.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
