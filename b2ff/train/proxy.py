"""Stage 1: proxy temporal initialization of the selector's step/pair projectors (paper Appendix D.2).

Input is a UD-VLA-style meta pickle (tools/pickle_gen): a list of successful trajectories, each a dict with
"image" (static 25x25 VQ token .npy paths) and "gripper_image" (wrist 10x10 VQ token .npy paths).

    python -m b2ff.train.proxy --meta datasets/processed_data/meta/libero_all_g80.pkl --output_dir outputs/proxy

The saved best.pt holds step_projector.* / pair_projector.* weights and is passed to
b2ff.train.supervised via --init_projector_checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from b2ff import paths
from b2ff.selector.model import load_emu3_vq_codebook
from b2ff.selector.projector import PairProjector, StepProjector

GAP_BUCKETS = [(1, 2), (3, 4), (5, 8), (9, 16), (17, None)]  # decision-chunk gaps, Appendix D.2
STATIC_TOKENS, WRIST_TOKENS = 625, 100


def gap_bucket(gap_chunks: int) -> int:
    for i, (lo, hi) in enumerate(GAP_BUCKETS):
        if gap_chunks >= lo and (hi is None or gap_chunks <= hi):
            return i
    raise ValueError(gap_chunks)


def load_trajectories(meta_path: str, max_trajs: int = 0) -> list[np.ndarray]:
    """Returns one int32 array [T, 725] of (static ++ wrist) VQ token ids per trajectory."""
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    if max_trajs > 0:
        meta = meta[:max_trajs]
    trajs = []
    for item in meta:
        static = np.stack([np.load(p).reshape(-1) for p in item["image"]])
        wrist = np.stack([np.load(p).reshape(-1) for p in item["gripper_image"]])
        if static.shape[1] != STATIC_TOKENS or wrist.shape[1] != WRIST_TOKENS:
            raise ValueError(
                f"Expected {STATIC_TOKENS} static + {WRIST_TOKENS} wrist tokens per frame (200px static, 80px wrist), "
                f"got {static.shape[1]} + {wrist.shape[1]}"
            )
        n = min(len(static), len(wrist))
        trajs.append(np.concatenate([static[:n], wrist[:n]], axis=1).astype(np.int32))
    return trajs


def build_samples(trajs: list[np.ndarray], chunk: int, seed: int) -> list[tuple[int, int, int, int]]:
    """(traj, a, b, bucket) observation-future pairs, stratified so each bucket has equal count."""
    rng = random.Random(seed)
    per_bucket: list[list[tuple[int, int, int, int]]] = [[] for _ in GAP_BUCKETS]
    for ti, traj in enumerate(trajs):
        T = len(traj)
        for a in range(T):
            for b in range(a + 1, T):
                g = math.ceil((b - a) / chunk)
                per_bucket[gap_bucket(g)].append((ti, a, b, gap_bucket(g)))
    n = min(len(s) for s in per_bucket)
    if n == 0:
        raise ValueError("Some gap bucket is empty; trajectories are too short for the >16-chunk bucket.")
    samples = [x for s in per_bucket for x in rng.sample(s, n)]
    rng.shuffle(samples)
    return samples


class ProxyModel(nn.Module):
    def __init__(self, codebook: torch.Tensor, hidden_dim: int = 256, projector_hidden_dim: int = 512):
        super().__init__()
        self.register_buffer("codebook", codebook, persistent=False)
        in_dim = (STATIC_TOKENS + WRIST_TOKENS) * codebook.shape[1]
        # same modules/shapes as MilestoneSelector with use_proxy_reconstructed_features=True
        self.step_projector = StepProjector(in_dim, hidden_dim, hidden_dim=projector_hidden_dim)
        self.pair_projector = PairProjector(hidden_dim, hidden_dim, hidden_dim=projector_hidden_dim, use_two_layer=True)
        self.gap_head = nn.Linear(hidden_dim, len(GAP_BUCKETS))  # discarded after pre-training

    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        feats = F.embedding(token_ids.long(), self.codebook).flatten(1)
        return self.step_projector(feats)

    def gap_logits(self, s_a: torch.Tensor, s_b: torch.Tensor) -> torch.Tensor:
        return self.gap_head(self.pair_projector(torch.cat([s_a, s_b], dim=-1)))


def tcn_loss(s_a, s_p, s_n, margin: float) -> tuple[torch.Tensor, torch.Tensor]:
    d_ap = 1 - F.cosine_similarity(s_a, s_p, dim=-1)
    d_an = 1 - F.cosine_similarity(s_a, s_n, dim=-1)
    return F.relu(d_ap - d_an + margin), (d_ap < d_an).float()


def make_batch(batch, trajs, chunk, rng, device):
    """Anchor a, future b, positive within one chunk of a, negative > 10 chunks from a (same trajectory)."""
    A, Bf, P, N, y, has_neg = [], [], [], [], [], []
    for ti, a, b, bucket in batch:
        traj = trajs[ti]
        T = len(traj)
        pos = [i for i in range(max(0, a - chunk), min(T, a + chunk + 1)) if i != a]
        neg = [i for i in range(T) if abs(i - a) > 10 * chunk]
        A.append(traj[a]); Bf.append(traj[b]); y.append(bucket)
        P.append(traj[rng.choice(pos)])
        N.append(traj[rng.choice(neg)] if neg else traj[a])
        has_neg.append(bool(neg))
    t = lambda xs: torch.from_numpy(np.stack(xs)).to(device)
    return t(A), t(Bf), t(P), t(N), torch.tensor(y, device=device), torch.tensor(has_neg, device=device)


@torch.no_grad()
def evaluate(model, samples, trajs, args, device):
    model.eval()
    rng = random.Random(0)
    gap_correct = rank_correct = n_gap = n_rank = 0
    for i in range(0, len(samples), args.batch_size):
        a, b, p, n, y, has_neg = make_batch(samples[i : i + args.batch_size], trajs, args.chunk, rng, device)
        s_a, s_b, s_p, s_n = (model.step(x) for x in (a, b, p, n))
        gap_correct += (model.gap_logits(s_a, s_b).argmax(-1) == y).sum().item(); n_gap += len(y)
        _, ranked = tcn_loss(s_a, s_p, s_n, args.margin)
        rank_correct += ranked[has_neg].sum().item(); n_rank += has_neg.sum().item()
    model.train()
    return {"gap_acc": gap_correct / max(1, n_gap), "tcn_rank_acc": rank_correct / max(1, n_rank)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="UD-VLA meta pickle of successful trajectories")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--vision_hub", default=paths.VISION_HUB, help="Emu3 VisionTokenizer (VQ codebook source)")
    ap.add_argument("--codebook_key", default="quantize.embedding.weight")
    ap.add_argument("--chunk", type=int, default=10, help="action-chunk length L")
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--beta_gap", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_trajs", type=int, default=0, help="debug: use only the first N trajectories")
    ap.add_argument("--max_samples", type=int, default=0, help="debug: cap the stratified sample count")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    trajs = load_trajectories(args.meta, args.max_trajs)
    samples = build_samples(trajs, args.chunk, args.seed)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    n_tr, n_va = int(0.8 * len(samples)), int(0.1 * len(samples))
    train, val, test = samples[:n_tr], samples[n_tr : n_tr + n_va], samples[n_tr + n_va :]
    print(f"{len(trajs)} trajectories, {len(samples)} samples (train {len(train)} / val {len(val)} / test {len(test)})")

    codebook = load_emu3_vq_codebook(args.vision_hub, key=args.codebook_key).to(device)
    model = ProxyModel(codebook).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    rng = random.Random(args.seed)
    best, history = -1.0, []

    for epoch in range(args.epochs):
        rng.shuffle(train)
        tot = 0.0
        for i in range(0, len(train), args.batch_size):
            a, b, p, n, y, has_neg = make_batch(train[i : i + args.batch_size], trajs, args.chunk, rng, device)
            s_a, s_b, s_p, s_n = (model.step(x) for x in (a, b, p, n))
            l_tcn, _ = tcn_loss(s_a, s_p, s_n, args.margin)
            l_tcn = (l_tcn * has_neg).sum() / has_neg.sum().clamp(min=1)
            loss = l_tcn + args.beta_gap * F.cross_entropy(model.gap_logits(s_a, s_b), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        metrics = {"epoch": epoch + 1, "train_loss": tot / steps_per_epoch, **{f"val_{k}": v for k, v in evaluate(model, val, trajs, args, device).items()}}
        history.append(metrics); print(json.dumps(metrics))
        if metrics["val_gap_acc"] > best:
            best = metrics["val_gap_acc"]
            torch.save({"model_state": model.state_dict(), "args": vars(args), "epoch": epoch + 1}, out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model_state"])
    test_metrics = evaluate(model, test, trajs, args, device)
    print("test", json.dumps(test_metrics))
    (out / "history.json").write_text(json.dumps({"history": history, "test": test_metrics}, indent=2))


if __name__ == "__main__":
    main()
