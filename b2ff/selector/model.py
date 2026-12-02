from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from b2ff.selector.projector import PairProjector, StepProjector, build_pairwise_features, masked_mean

DEFAULT_CANDIDATE_TYPE_TO_ID = {
    "unknown": 0,
    "prev": 1,
    "curr": 2,
    "near": 3,
    "mid": 4,
    "far": 5,
}


@dataclass
class MilestoneSelectorConfig:
    visual_vocab_size: int
    pad_token_id: int
    token_dim: int
    hidden_dim: int = 256
    projector_hidden_dim: int = 512
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    max_obs_tokens: int = 1024
    max_history_tokens: int = 1024
    max_candidate_tokens: int = 1024
    max_history_frames: int = 4
    max_index_embeddings: int = 512
    delta_vocab_size: int = 65
    delta_offset: int = 32
    candidate_type_vocab_size: int = 8
    num_context_latents: int = 16
    num_context_layers: int = 2
    num_candidate_layers: int = 2
    use_candidate_type_embedding: bool = True
    learnable_token_encoder: bool = False
    freeze_token_encoder: bool = True
    num_critic_heads: int = 0
    use_proxy_reconstructed_features: bool = False
    proxy_feature_mode: str = "window_token_ids"
    proxy_frame_token_dim: int = 725
    proxy_full_token_count: int = 625
    proxy_wrist_token_count: int = 100
    proxy_vq_embed_dim: int = 4
    proxy_history_window: int = 4
    proxy_candidate_window_mode: str = "rolling_last3_plus_candidate"
    selector_arch: str = "full"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class FeedForward(nn.Module):
    def __init__(self, hidden_dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        inner_dim = int(hidden_dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, inner_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(inner_dim, hidden_dim),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SelfAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(int(hidden_dim))
        self.attn = nn.MultiheadAttention(
            embed_dim=int(hidden_dim),
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.norm2 = nn.LayerNorm(int(hidden_dim))
        self.ffn = FeedForward(hidden_dim=int(hidden_dim), mlp_ratio=float(mlp_ratio), dropout=float(dropout))

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.norm1(x)
        attn_out, _ = self.attn(y, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.dropout(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(int(hidden_dim))
        self.memory_norm = nn.LayerNorm(int(hidden_dim))
        self.attn = nn.MultiheadAttention(
            embed_dim=int(hidden_dim),
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.out_norm = nn.LayerNorm(int(hidden_dim))
        self.ffn = FeedForward(hidden_dim=int(hidden_dim), mlp_ratio=float(mlp_ratio), dropout=float(dropout))

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.query_norm(query)
        m = self.memory_norm(memory)
        attn_out, _ = self.attn(q, m, m, key_padding_mask=memory_key_padding_mask, need_weights=False)
        x = query + self.dropout(attn_out)
        x = x + self.ffn(self.out_norm(x))
        return x


class CandidateBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.self_block = SelfAttentionBlock(hidden_dim=hidden_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
        self.cross_block = CrossAttentionBlock(hidden_dim=hidden_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        query_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.self_block(query, key_padding_mask=query_key_padding_mask)
        x = self.cross_block(x, memory, memory_key_padding_mask=memory_key_padding_mask)
        return x


class BackboneTokenEncoder(nn.Module):
    def __init__(
        self,
        *,
        num_embeddings: int,
        embedding_dim: int,
        pad_token_id: int,
        weights: Optional[torch.Tensor] = None,
        freeze: bool = True,
        learnable: bool = False,
    ) -> None:
        super().__init__()
        if weights is not None:
            embedding = nn.Embedding.from_pretrained(
                embeddings=weights,
                freeze=bool(freeze),
                padding_idx=int(pad_token_id),
            )
        else:
            num_embeddings = max(int(num_embeddings), int(pad_token_id) + 1)
            embedding = nn.Embedding(
                num_embeddings=int(num_embeddings),
                embedding_dim=int(embedding_dim),
                padding_idx=int(pad_token_id),
            )
            if not bool(learnable):
                embedding.weight.requires_grad_(False)
        self.embedding = embedding
        self.pad_token_id = int(pad_token_id)

    @property
    def embedding_dim(self) -> int:
        return int(self.embedding.embedding_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids)


class MilestoneSelector(nn.Module):
    def __init__(
        self,
        config: MilestoneSelectorConfig,
        *,
        token_embedding_weights: Optional[torch.Tensor] = None,
        proxy_vq_codebook_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.token_encoder = BackboneTokenEncoder(
            num_embeddings=int(config.visual_vocab_size),
            embedding_dim=int(config.token_dim),
            pad_token_id=int(config.pad_token_id),
            weights=token_embedding_weights,
            freeze=bool(config.freeze_token_encoder),
            learnable=bool(config.learnable_token_encoder),
        )

        step_input_dim = int(config.token_dim)
        if bool(config.use_proxy_reconstructed_features):
            if str(config.proxy_feature_mode) == "vq_codebook":
                step_input_dim = (
                    int(config.proxy_full_token_count) + int(config.proxy_wrist_token_count)
                ) * int(config.proxy_vq_embed_dim)
            else:
                step_input_dim = int(config.proxy_history_window) * (
                    int(config.proxy_full_token_count) + int(config.proxy_wrist_token_count)
                )
            if str(config.proxy_feature_mode) != "vq_codebook":
                proxy_vq_codebook_weights = torch.empty(0, int(config.proxy_vq_embed_dim), dtype=torch.float32)
            elif proxy_vq_codebook_weights is None:
                proxy_vq_codebook_weights = torch.zeros(
                    int(config.visual_vocab_size),
                    int(config.proxy_vq_embed_dim),
                    dtype=torch.float32,
                )
            else:
                proxy_vq_codebook_weights = proxy_vq_codebook_weights.detach().cpu().to(dtype=torch.float32)
            self.register_buffer(
                "proxy_vq_codebook",
                proxy_vq_codebook_weights,
                persistent=(str(config.proxy_feature_mode) == "vq_codebook"),
            )
        else:
            self.register_buffer(
                "proxy_vq_codebook",
                torch.empty(0, int(config.proxy_vq_embed_dim), dtype=torch.float32),
                persistent=False,
            )

        self.step_projector = StepProjector(
            input_dim=step_input_dim,
            output_dim=int(config.hidden_dim),
            hidden_dim=int(config.projector_hidden_dim),
        )
        self.pair_projector = PairProjector(
            step_dim=int(config.hidden_dim),
            output_dim=int(config.hidden_dim),
            hidden_dim=int(config.projector_hidden_dim),
            use_two_layer=bool(config.use_proxy_reconstructed_features),
        )

        hidden_dim = int(config.hidden_dim)
        self.context_latents = nn.Parameter(torch.randn(int(config.num_context_latents), hidden_dim) * 0.02)
        self.context_cross = CrossAttentionBlock(
            hidden_dim=hidden_dim,
            num_heads=int(config.num_heads),
            mlp_ratio=float(config.mlp_ratio),
            dropout=float(config.dropout),
        )
        self.context_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    hidden_dim=hidden_dim,
                    num_heads=int(config.num_heads),
                    mlp_ratio=float(config.mlp_ratio),
                    dropout=float(config.dropout),
                )
                for _ in range(int(config.num_context_layers))
            ]
        )

        self.candidate_blocks = nn.ModuleList(
            [
                CandidateBlock(
                    hidden_dim=hidden_dim,
                    num_heads=int(config.num_heads),
                    mlp_ratio=float(config.mlp_ratio),
                    dropout=float(config.dropout),
                )
                for _ in range(int(config.num_candidate_layers))
            ]
        )
        self.score_norm = nn.LayerNorm(hidden_dim)
        self.actor_head = nn.Linear(hidden_dim, 1)
        self.critic_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(int(config.num_critic_heads))])

    def _infer_token_mask(self, token_ids: torch.Tensor) -> torch.Tensor:
        return token_ids.ne(int(self.config.pad_token_id))

    def _normalize_frame_tokens(self, frame_tokens: torch.Tensor) -> torch.Tensor:
        target = int(self.config.proxy_frame_token_dim)
        if frame_tokens.shape[-1] == target:
            return frame_tokens.to(dtype=torch.float32)
        if frame_tokens.shape[-1] > target:
            return frame_tokens[..., :target].to(dtype=torch.float32)
        pad = torch.zeros(
            (*frame_tokens.shape[:-1], target - frame_tokens.shape[-1]),
            dtype=torch.float32,
            device=frame_tokens.device,
        )
        return torch.cat([frame_tokens.to(dtype=torch.float32), pad], dim=-1)

    def _window_to_proxy_feature(self, frame_tokens: torch.Tensor) -> torch.Tensor:
        frames = self._normalize_frame_tokens(frame_tokens)
        full_count = int(self.config.proxy_full_token_count)
        wrist_count = int(self.config.proxy_wrist_token_count)
        full = frames[..., :full_count].reshape(frames.shape[0], -1)
        wrist = frames[..., full_count : full_count + wrist_count].reshape(frames.shape[0], -1)
        return torch.cat([full, wrist], dim=-1)

    def _frame_to_vq_proxy_feature(self, frame_tokens: torch.Tensor) -> torch.Tensor:
        frame = self._normalize_frame_tokens(frame_tokens)
        full_count = int(self.config.proxy_full_token_count)
        wrist_count = int(self.config.proxy_wrist_token_count)
        token_ids = torch.cat([frame[..., :full_count], frame[..., full_count : full_count + wrist_count]], dim=-1)
        token_ids = token_ids.to(dtype=torch.long)
        vocab_size = int(self.proxy_vq_codebook.shape[0])
        if vocab_size <= 0:
            raise ValueError("proxy_vq_codebook is empty; pass --proxy_vq_codebook_path when training.")
        valid = token_ids.ne(int(self.config.pad_token_id)) & token_ids.ge(0) & token_ids.lt(vocab_size)
        safe_ids = token_ids.clamp(min=0, max=max(0, vocab_size - 1))
        embeddings = F.embedding(safe_ids, self.proxy_vq_codebook.to(device=safe_ids.device, dtype=torch.float32))
        embeddings = embeddings * valid.unsqueeze(-1).to(dtype=embeddings.dtype)
        return embeddings.reshape(*token_ids.shape[:-1], -1)

    def _left_pad_windows(self, frames: torch.Tensor, target_len: int) -> torch.Tensor:
        current = int(frames.shape[1])
        if current >= int(target_len):
            return frames[:, -int(target_len) :, :]
        if current <= 0:
            raise ValueError("Cannot build proxy feature window from zero frames.")
        pad = frames[:, :1, :].expand(-1, int(target_len) - current, -1)
        return torch.cat([pad, frames], dim=1)

    def _build_proxy_obs_feature(
        self,
        obs_tokens: torch.Tensor,
        history_tokens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        window = int(self.config.proxy_history_window)
        if str(self.config.proxy_feature_mode) == "vq_codebook":
            return self._frame_to_vq_proxy_feature(obs_tokens)
        if history_tokens is not None and history_tokens.numel() > 0 and history_tokens.shape[1] > 0:
            frames = self._left_pad_windows(history_tokens, target_len=window)
        else:
            frames = obs_tokens.unsqueeze(1).expand(-1, window, -1)
        return self._window_to_proxy_feature(frames)

    def _build_proxy_history_features(
        self,
        history_tokens: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if history_tokens is None or history_tokens.numel() == 0 or history_tokens.shape[1] == 0:
            return None, None
        batch_size, num_frames, _ = history_tokens.shape
        if str(self.config.proxy_feature_mode) == "vq_codebook":
            return self._frame_to_vq_proxy_feature(history_tokens), torch.ones((batch_size, num_frames), dtype=torch.bool, device=history_tokens.device)
        window = int(self.config.proxy_history_window)
        features = []
        for frame_idx in range(num_frames):
            chunk = history_tokens[:, max(0, frame_idx - window + 1) : frame_idx + 1, :]
            chunk = self._left_pad_windows(chunk, target_len=window)
            features.append(self._window_to_proxy_feature(chunk))
        return torch.stack(features, dim=1), torch.ones((batch_size, num_frames), dtype=torch.bool, device=history_tokens.device)

    def _build_proxy_candidate_features(
        self,
        obs_tokens: torch.Tensor,
        history_tokens: Optional[torch.Tensor],
        candidate_tokens: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_candidates, _ = candidate_tokens.shape
        if str(self.config.proxy_feature_mode) == "vq_codebook":
            return self._frame_to_vq_proxy_feature(candidate_tokens)
        window = int(self.config.proxy_history_window)
        mode = str(self.config.proxy_candidate_window_mode)
        if mode == "repeat_candidate":
            frames = candidate_tokens.unsqueeze(2).expand(-1, -1, window, -1)
            return self._window_to_proxy_feature(frames.reshape(batch_size * num_candidates, window, -1)).reshape(batch_size, num_candidates, -1)

        if history_tokens is not None and history_tokens.numel() > 0 and history_tokens.shape[1] > 0:
            base_history = self._left_pad_windows(history_tokens, target_len=max(1, window - 1))
        else:
            filler = obs_tokens.unsqueeze(1).expand(-1, max(1, window - 1), -1)
            base_history = filler
        obs_frame = obs_tokens.unsqueeze(1)
        if mode == "rolling_last3_plus_candidate":
            prefix = torch.cat([base_history[:, -(window - 1) :, :],], dim=1) if window > 1 else obs_frame[:, :0, :]
            prefix = self._left_pad_windows(prefix, target_len=max(1, window - 1)) if window > 1 else prefix
            prefix = prefix.unsqueeze(1).expand(-1, num_candidates, -1, -1)
            cand_frame = candidate_tokens.unsqueeze(2)
            frames = torch.cat([prefix, cand_frame], dim=2) if window > 1 else cand_frame
        else:
            prefix = obs_frame.expand(-1, window - 1, -1) if window > 1 else obs_frame[:, :0, :]
            prefix = prefix.unsqueeze(1).expand(-1, num_candidates, -1, -1)
            cand_frame = candidate_tokens.unsqueeze(2)
            frames = torch.cat([prefix, cand_frame], dim=2) if window > 1 else cand_frame
        return self._window_to_proxy_feature(frames.reshape(batch_size * num_candidates, window, -1)).reshape(batch_size, num_candidates, -1)

    def _normalize_batch_inputs(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if "obs_tokens" not in batch or "candidate_tokens" not in batch:
            raise KeyError("Selector batch must contain obs_tokens and candidate_tokens.")
        normalized = dict(batch)
        normalized.setdefault("obs_mask", self._infer_token_mask(normalized["obs_tokens"]))
        normalized.setdefault("candidate_mask", self._infer_token_mask(normalized["candidate_tokens"]))
        normalized.setdefault(
            "candidate_slot_mask",
            torch.ones(
                normalized["candidate_tokens"].shape[:2],
                dtype=torch.bool,
                device=normalized["candidate_tokens"].device,
            ),
        )
        if normalized.get("history_tokens") is not None and "history_mask" not in normalized:
            normalized["history_mask"] = self._infer_token_mask(normalized["history_tokens"])
        return normalized

    def _encode_obs_base(self, obs_tokens: torch.Tensor, obs_mask: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = self._infer_token_mask(obs_tokens) if obs_mask is None else obs_mask.bool()
        return self.token_encoder(obs_tokens), mask

    def _encode_history_base(
        self,
        history_tokens: Optional[torch.Tensor],
        history_mask: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if history_tokens is None:
            return None, None
        if history_tokens.ndim != 3:
            raise ValueError(f"history_tokens must be [B, T, L], got shape {tuple(history_tokens.shape)}")
        mask = self._infer_token_mask(history_tokens) if history_mask is None else history_mask.bool()
        embeddings = self.token_encoder(history_tokens.reshape(-1, history_tokens.shape[-1]))
        embeddings = embeddings.reshape(history_tokens.shape[0], history_tokens.shape[1], history_tokens.shape[2], -1)
        return embeddings, mask

    def _encode_candidates_base(
        self,
        candidate_tokens: torch.Tensor,
        candidate_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if candidate_tokens.ndim != 3:
            raise ValueError(f"candidate_tokens must be [B, C, L], got shape {tuple(candidate_tokens.shape)}")
        mask = self._infer_token_mask(candidate_tokens) if candidate_mask is None else candidate_mask.bool()
        embeddings = self.token_encoder(candidate_tokens.reshape(-1, candidate_tokens.shape[-1]))
        embeddings = embeddings.reshape(candidate_tokens.shape[0], candidate_tokens.shape[1], candidate_tokens.shape[2], -1)
        return embeddings, mask

    def _project_step_summary(self, summary: torch.Tensor) -> torch.Tensor:
        return self.step_projector(summary)

    def _fallback_pair_token(self, obs_step: torch.Tensor) -> torch.Tensor:
        pair_features = build_pairwise_features(obs_step, obs_step).unsqueeze(1)
        return self.pair_projector(pair_features)

    def _build_history_pair_tokens(
        self,
        obs_step: torch.Tensor,
        history_embeddings: Optional[torch.Tensor],
        history_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if history_embeddings is None or history_mask is None:
            tokens = self._fallback_pair_token(obs_step)
            mask = torch.ones((obs_step.shape[0], 1), dtype=torch.bool, device=obs_step.device)
            return tokens, mask, None

        batch_size, num_frames, _, _ = history_embeddings.shape
        frame_summary = masked_mean(
            history_embeddings.reshape(batch_size * num_frames, history_embeddings.shape[2], history_embeddings.shape[3]),
            history_mask.reshape(batch_size * num_frames, history_mask.shape[2]),
            dim=1,
        ).reshape(batch_size, num_frames, -1)
        frame_steps = self._project_step_summary(frame_summary)
        frame_mask = history_mask.any(dim=-1)
        obs_expanded = obs_step.unsqueeze(1).expand(-1, num_frames, -1)
        pair_features = build_pairwise_features(obs_expanded, frame_steps)
        pair_tokens = self.pair_projector(pair_features)
        return pair_tokens, frame_mask, frame_steps

    def _build_candidate_pair_tokens(
        self,
        obs_step: torch.Tensor,
        candidate_embeddings: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, num_candidates, _, _ = candidate_embeddings.shape
        candidate_summary = masked_mean(
            candidate_embeddings.reshape(batch_size * num_candidates, candidate_embeddings.shape[2], candidate_embeddings.shape[3]),
            candidate_mask.reshape(batch_size * num_candidates, candidate_mask.shape[2]),
            dim=1,
        ).reshape(batch_size, num_candidates, -1)
        candidate_steps = self._project_step_summary(candidate_summary)
        slot_mask = candidate_mask.any(dim=-1)
        obs_expanded = obs_step.unsqueeze(1).expand(-1, num_candidates, -1)
        pair_features = build_pairwise_features(obs_expanded, candidate_steps)
        pair_tokens = self.pair_projector(pair_features)
        return pair_tokens, slot_mask, candidate_steps

    def encode_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        batch = self._normalize_batch_inputs(batch)
        if bool(self.config.use_proxy_reconstructed_features):
            history_tokens = batch.get("history_tokens")
            obs_feature = self._build_proxy_obs_feature(batch["obs_tokens"], history_tokens)
            obs_step = self._project_step_summary(obs_feature)
            history_features, history_pair_mask = self._build_proxy_history_features(history_tokens)
            if history_features is None or history_pair_mask is None:
                history_pair_tokens = self._fallback_pair_token(obs_step)
                history_pair_mask = torch.ones((obs_step.shape[0], 1), dtype=torch.bool, device=obs_step.device)
                history_steps = None
            else:
                batch_size, num_frames, _ = history_features.shape
                history_steps = self._project_step_summary(history_features.reshape(batch_size * num_frames, -1)).reshape(batch_size, num_frames, -1)
                obs_expanded = obs_step.unsqueeze(1).expand(-1, num_frames, -1)
                history_pair_tokens = self.pair_projector(build_pairwise_features(obs_expanded, history_steps))
            candidate_features = self._build_proxy_candidate_features(batch["obs_tokens"], history_tokens, batch["candidate_tokens"])
            batch_size, num_candidates, _ = candidate_features.shape
            candidate_steps = self._project_step_summary(candidate_features.reshape(batch_size * num_candidates, -1)).reshape(batch_size, num_candidates, -1)
            candidate_pair_mask = batch["candidate_slot_mask"].bool()
            obs_expanded = obs_step.unsqueeze(1).expand(-1, num_candidates, -1)
            candidate_pair_tokens = self.pair_projector(build_pairwise_features(obs_expanded, candidate_steps))

            latents = self.context_latents.unsqueeze(0).expand(obs_step.shape[0], -1, -1)
            latents = self.context_cross(latents, history_pair_tokens, memory_key_padding_mask=~history_pair_mask)
            for block in self.context_blocks:
                latents = block(latents)

            return {
                "obs_summary": obs_feature,
                "obs_step": obs_step,
                "history_steps": history_steps,
                "candidate_steps": candidate_steps,
                "history_pair_tokens": history_pair_tokens,
                "history_pair_mask": history_pair_mask,
                "candidate_pair_tokens": candidate_pair_tokens,
                "candidate_pair_mask": candidate_pair_mask,
                "context_latents": latents,
            }

        obs_base, obs_mask = self._encode_obs_base(batch["obs_tokens"], batch.get("obs_mask"))
        obs_summary = masked_mean(obs_base, obs_mask, dim=1)
        obs_step = self._project_step_summary(obs_summary)
        history_base, history_mask = self._encode_history_base(batch.get("history_tokens"), batch.get("history_mask"))
        candidate_base, candidate_mask = self._encode_candidates_base(batch["candidate_tokens"], batch.get("candidate_mask"))

        history_pair_tokens, history_pair_mask, history_steps = self._build_history_pair_tokens(obs_step, history_base, history_mask)
        candidate_pair_tokens, candidate_pair_mask, candidate_steps = self._build_candidate_pair_tokens(
            obs_step,
            candidate_base,
            candidate_mask,
        )

        latents = self.context_latents.unsqueeze(0).expand(obs_summary.shape[0], -1, -1)
        latents = self.context_cross(latents, history_pair_tokens, memory_key_padding_mask=~history_pair_mask)
        for block in self.context_blocks:
            latents = block(latents)

        return {
            "obs_summary": obs_summary,
            "obs_step": obs_step,
            "history_steps": history_steps,
            "candidate_steps": candidate_steps,
            "history_pair_tokens": history_pair_tokens,
            "history_pair_mask": history_pair_mask,
            "candidate_pair_tokens": candidate_pair_tokens,
            "candidate_pair_mask": candidate_pair_mask,
            "context_latents": latents,
        }

    def compute_heuristic_scores(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        batch = self._normalize_batch_inputs(batch)
        if bool(self.config.use_proxy_reconstructed_features):
            history_tokens = batch.get("history_tokens")
            obs_feature = self._build_proxy_obs_feature(batch["obs_tokens"], history_tokens)
            obs_step = F.normalize(self._project_step_summary(obs_feature), dim=-1)
            candidate_features = self._build_proxy_candidate_features(batch["obs_tokens"], history_tokens, batch["candidate_tokens"])
            batch_size, num_candidates, _ = candidate_features.shape
            candidate_steps = self._project_step_summary(candidate_features.reshape(batch_size * num_candidates, -1)).reshape(batch_size, num_candidates, -1)
            candidate_steps = F.normalize(candidate_steps, dim=-1)
            return (candidate_steps * obs_step.unsqueeze(1)).sum(dim=-1)
        obs_base, obs_mask = self._encode_obs_base(batch["obs_tokens"], batch.get("obs_mask"))
        candidate_base, candidate_mask = self._encode_candidates_base(batch["candidate_tokens"], batch.get("candidate_mask"))
        obs_summary = F.normalize(self._project_step_summary(masked_mean(obs_base, obs_mask, dim=1)), dim=-1)
        batch_size, num_candidates, _, _ = candidate_base.shape
        candidate_summary = masked_mean(
            candidate_base.reshape(batch_size * num_candidates, candidate_base.shape[2], candidate_base.shape[3]),
            candidate_mask.reshape(batch_size * num_candidates, candidate_mask.shape[2]),
            dim=1,
        ).reshape(batch_size, num_candidates, -1)
        candidate_summary = F.normalize(self._project_step_summary(candidate_summary), dim=-1)
        return (candidate_summary * obs_summary.unsqueeze(1)).sum(dim=-1)

    def forward(
        self,
        batch_or_obs,
        history=None,
        candidate_milestones=None,
        active_index=None,
        candidate_meta: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        del active_index
        del candidate_meta

        if isinstance(batch_or_obs, dict):
            batch = self._normalize_batch_inputs(batch_or_obs)
        else:
            batch = self._normalize_batch_inputs(
                {
                    "obs_tokens": batch_or_obs,
                    "history_tokens": history,
                    "candidate_tokens": candidate_milestones,
                }
            )

        encoded = self.encode_batch(batch)
        selector_arch = str(getattr(self.config, "selector_arch", "full"))
        if selector_arch == "mlp":
            candidate_repr = encoded["candidate_steps"]
        elif selector_arch == "concat_mlp":
            candidate_repr = encoded["candidate_pair_tokens"]
        elif selector_arch == "shared_context_candidate":
            context_summary = encoded["context_latents"].mean(dim=1).unsqueeze(1)
            candidate_repr = encoded["candidate_pair_tokens"] + context_summary
        elif selector_arch == "full":
            candidate_repr = encoded["candidate_pair_tokens"]
        else:
            raise ValueError(f"Unknown selector_arch={selector_arch!r}")
        candidate_slot_mask = batch["candidate_slot_mask"].bool() & encoded["candidate_pair_mask"].bool()
        if selector_arch == "full":
            context_latents = encoded["context_latents"]
            x = candidate_repr
            for block in self.candidate_blocks:
                x = block(
                    x,
                    context_latents,
                    query_key_padding_mask=~candidate_slot_mask,
                    memory_key_padding_mask=None,
                )
            candidate_repr = x

        logits = self.actor_head(self.score_norm(candidate_repr)).squeeze(-1)
        logits = logits.masked_fill(~candidate_slot_mask, -1e9)

        outputs: Dict[str, torch.Tensor] = {
            "logits": logits,
            "scores": logits,
            "candidate_repr": candidate_repr,
            "heuristic_scores": self.compute_heuristic_scores(batch).masked_fill(~candidate_slot_mask, -1e9),
        }
        for head_idx, critic_head in enumerate(self.critic_heads):
            outputs[f"critic_{head_idx}"] = critic_head(candidate_repr).squeeze(-1).masked_fill(~candidate_slot_mask, 0.0)
        return outputs


def load_model_from_checkpoint(
    checkpoint_path: str,
    *,
    map_location: str | torch.device = "cpu",
) -> Tuple[MilestoneSelector, Dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    config = MilestoneSelectorConfig(**checkpoint["model_config"])
    model = MilestoneSelector(config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model, checkpoint


def load_emu3_vq_codebook(
    path: str | Path,
    *,
    key: str = "quantize.embedding.weight",
) -> torch.Tensor:
    model_path = Path(path).expanduser()
    if model_path.is_dir():
        model_path = model_path / "model.safetensors"
    if model_path.suffix == ".safetensors":
        from safetensors.torch import safe_open

        with safe_open(str(model_path), framework="pt", device="cpu") as handle:
            return handle.get_tensor(str(key)).detach().cpu().to(dtype=torch.float32)
    payload = torch.load(model_path, map_location="cpu")
    if isinstance(payload, dict) and key in payload:
        return payload[key].detach().cpu().to(dtype=torch.float32)
    if isinstance(payload, dict) and "state_dict" in payload and key in payload["state_dict"]:
        return payload["state_dict"][key].detach().cpu().to(dtype=torch.float32)
    raise KeyError(f"Could not find VQ codebook key {key!r} in {model_path}")


def _candidate_projector_prefixes() -> Dict[str, List[str]]:
    return {
        "step_projector": [
            "step_projector",
            "step_encoder",
            "projector.step_projector",
            "model.step_projector",
            "model.step_encoder",
        ],
        "pair_projector": [
            "pair_projector",
            "relation_projector",
            "projector.pair_projector",
            "model.pair_projector",
            "model.relation_projector",
        ],
    }


def _extract_prefixed_state_dict(state_dict: Dict[str, torch.Tensor], prefixes: List[str]) -> Optional[Dict[str, torch.Tensor]]:
    for prefix in prefixes:
        prefix_dot = prefix + "."
        extracted = {key[len(prefix_dot):]: value for key, value in state_dict.items() if key.startswith(prefix_dot)}
        if extracted:
            return extracted
    return None


def _normalize_projector_state_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if any(key.startswith("net.") for key in state_dict.keys()):
        return state_dict
    return {f"net.{key}": value for key, value in state_dict.items()}


def load_pretrained_projectors(
    model: MilestoneSelector,
    checkpoint_path: str,
    *,
    map_location: str | torch.device = "cpu",
) -> Dict[str, object]:
    raw = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(raw, dict):
        state_dict = (
            raw.get("model_state")
            or raw.get("model_state_dict")
            or raw.get("state_dict")
            or raw
        )
    else:
        state_dict = raw
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported projector checkpoint format in {checkpoint_path}")

    prefixes = _candidate_projector_prefixes()
    info: Dict[str, object] = {"checkpoint_path": str(checkpoint_path), "loaded_modules": [], "missing_modules": []}

    step_state = _extract_prefixed_state_dict(state_dict, prefixes["step_projector"])
    if step_state is not None:
        step_state = _normalize_projector_state_keys(step_state)
        model.step_projector.load_state_dict(step_state, strict=True)
        info["loaded_modules"].append("step_projector")
    else:
        info["missing_modules"].append("step_projector")

    pair_state = _extract_prefixed_state_dict(state_dict, prefixes["pair_projector"])
    if pair_state is not None:
        pair_state = _normalize_projector_state_keys(pair_state)
        model.pair_projector.load_state_dict(pair_state, strict=True)
        info["loaded_modules"].append("pair_projector")
    else:
        info["missing_modules"].append("pair_projector")

    return info
