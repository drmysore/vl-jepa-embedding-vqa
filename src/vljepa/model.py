"""VL-JEPA architecture, Bi-Directional InfoNCE loss, Selective Decoding, and AR-VLM baseline.

Implements the core components of VL-JEPA (arXiv:2512.10942):
  1. VisualClipEncoder (X-Encoder): lightweight CoordConv CNN encoding 2-frame clips -> S_V.
  2. QueryConditionedPredictor (P_phi): query-conditioned cross-attention & FiLM predictor
     mapping (S_V, q) -> continuous answer embedding s_hat_Y (never generating tokens).
  3. TextTargetEncoder (Y-Encoder): semantic text encoder mapping target answer Y -> s_Y.
  4. bidirectional_infonce_loss: symmetric contrastive alignment preventing collapse.
  5. SelectiveTextDecoder & SelectiveStreamRunner: lightweight readout invoked ONLY when
     latent embedding drift ||s_hat_Y(t) - s_hat_Y(t-1)||_2 > tau.
  6. AutoregressiveVLM: token-by-token cross-entropy decoder sharing the visual backbone.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vljepa.dataset import VideoStream, VocabTokenizer


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count total (or trainable-only) scalar parameters in a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


class VisualClipEncoder(nn.Module):
    """Lightweight X-Encoder mapping 2-frame 32x32 RGB clips to spatial visual tokens S_V."""

    def __init__(
        self,
        d_model: int = 64,
        base_channels: int = 24,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        c1 = base_channels
        c2 = base_channels * 2
        c3 = d_model

        # Input channels: frame0 (3) + frame1 (3) + temporal_diff (3) + coord_xy (2) = 11
        self.conv = nn.Sequential(
            nn.Conv2d(11, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.GELU(),
            nn.Conv2d(c3, d_model, kernel_size=1, bias=True),
            nn.GELU(),
        )
        # 4x4 = 16 spatial visual tokens with learned 2D positional embeddings
        self.spatial_pos = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)

        grid = torch.linspace(-1.0, 1.0, 32)
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        coords = torch.stack([xx, yy], dim=0).unsqueeze(0)  # (1, 2, 32, 32)
        self.register_buffer("coords", coords, persistent=False)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        """Encode (B, 2, 3, 32, 32) clips -> (B, 16, d_model) spatial visual tokens."""
        bsz = clips.shape[0]
        f0 = clips[:, 0]
        f1 = clips[:, 1]
        diff = f1 - f0
        coords = self.coords.expand(bsz, -1, -1, -1)
        x = torch.cat([f0, f1, diff, coords], dim=1)  # (B, 11, 32, 32)
        feat = self.conv(x)  # (B, d_model, 4, 4)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, 16, d_model)
        return self.norm(tokens + self.spatial_pos)


class _CrossAttentionBlock(nn.Module):
    """Fast multi-head cross-attention + FFN block for query-conditioned spatial readout."""

    def __init__(self, d_model: int, n_heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert d_model % n_heads == 0

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(self, q_state: torch.Tensor, kv_tokens: torch.Tensor) -> torch.Tensor:
        # q_state: (B, M, D), kv_tokens: (B, N, D)
        bsz, m_len, _ = q_state.shape
        n_len = kv_tokens.shape[1]
        qn = self.norm_q(q_state)
        kvn = self.norm_kv(kv_tokens)

        q = self.q_proj(qn).view(bsz, m_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(bsz, n_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(bsz, n_len, self.n_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        weights = F.softmax(attn, dim=-1)
        ctx = torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, m_len, self.d_model)

        h = q_state + self.out_proj(ctx)
        return h + self.ffn(self.norm_ff(h))


class QueryConditionedPredictor(nn.Module):
    """Query-conditioned cross-attention + FiLM predictor mapping (S_V, q) -> s_hat_Y.

    Modulates spatial visual tokens with the parsed query representation and applies
    multi-head cross-attention readout to predict the continuous target embedding directly
    in joint embedding space (never generating answer tokens during training).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        embed_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_query_len: int = 12,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.embed_dim = embed_dim

        self.query_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.query_pos = nn.Parameter(torch.randn(1, max_query_len, d_model) * 0.02)
        self.query_gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.query_norm = nn.LayerNorm(d_model)

        # FiLM modulation gates spatial visual tokens conditioned on query semantics
        self.film = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
        )
        # Learnable multi-slot readout queries (2 latent slots + query vector = 3 readout tokens)
        self.slot_tokens = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([_CrossAttentionBlock(d_model, n_heads=n_heads, ffn_mult=2) for _ in range(n_layers)])

        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, embed_dim),
        )

    def encode_query(self, query_tokens: torch.Tensor) -> torch.Tensor:
        q_len = query_tokens.shape[1]
        x = self.query_embed(query_tokens) + self.query_pos[:, :q_len, :]
        out, _ = self.query_gru(x)
        valid = (query_tokens != self.pad_id).float().unsqueeze(-1)
        pooled = (out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.query_norm(pooled)

    def forward(self, visual_tokens: torch.Tensor, query_tokens: torch.Tensor) -> torch.Tensor:
        """Predict L2-normalized continuous answer embedding s_hat_Y: (B, embed_dim)."""
        bsz = visual_tokens.shape[0]
        q_vec = self.encode_query(query_tokens)  # (B, d_model)

        gamma_beta = self.film(q_vec).unsqueeze(1)  # (B, 1, 2*d_model)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        vis_mod = visual_tokens * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        # Initialize 3 query-conditioned readout slots: [q_vec, q_vec + slot0, q_vec + slot1]
        slots = self.slot_tokens.expand(bsz, -1, -1) + q_vec.unsqueeze(1)
        state = torch.cat([q_vec.unsqueeze(1), slots], dim=1)  # (B, 3, d_model)
        for block in self.blocks:
            state = block(state, vis_mod)

        fused = state.reshape(bsz, self.d_model * 3)
        emb = self.head(fused)
        return F.normalize(emb, p=2, dim=-1)


class TextTargetEncoder(nn.Module):
    """Compact Y-Encoder mapping target answer text Y -> L2-normalized embedding s_Y.

    Uses permutation-equivariant self-attention + masked mean pooling so semantically
    equivalent paraphrases map to closely aligned embeddings in joint embedding space.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        embed_dim: int = 64,
        n_heads: int = 4,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert d_model % n_heads == 0

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, embed_dim),
        )

    def forward(self, answer_tokens: torch.Tensor) -> torch.Tensor:
        """Encode (B, L_y) token ids -> (B, embed_dim) L2-normalized target embeddings."""
        bsz, seq_len = answer_tokens.shape
        pad_mask = answer_tokens == self.pad_id  # (B, L_y)
        x = self.token_embed(answer_tokens)

        xn = self.norm1(x)
        qkv = self.qkv(xn).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1e9)
        w = F.softmax(attn, dim=-1)
        ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

        h = x + self.out_proj(ctx)
        h = h + self.ffn(self.norm2(h))

        valid = (~pad_mask).float().unsqueeze(-1)
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.proj(pooled), p=2, dim=-1)


def bidirectional_infonce_loss(
    pred_emb: torch.Tensor,
    target_emb: torch.Tensor,
    logit_scale: torch.Tensor,
    answer_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute symmetric Bi-Directional InfoNCE loss in joint embedding space.

    When `answer_ids` is provided, duplicate ground-truth answers in the same minibatch
    are treated as mutual positives (multi-positive symmetric InfoNCE) to prevent false-
    negative repulsion. When `answer_ids` is None, reduces identically to standard
    diagonal Bi-Directional InfoNCE.
    """
    pred = F.normalize(pred_emb, p=2, dim=-1)
    target = F.normalize(target_emb, p=2, dim=-1)
    scale = logit_scale.exp().clamp(min=1.0, max=40.0)

    sim = pred @ target.T  # (B, B) cosine similarity matrix
    logits = sim * scale
    bsz = pred.shape[0]

    if answer_ids is None:
        labels = torch.arange(bsz, device=pred.device)
        loss_p2t = F.cross_entropy(logits, labels)
        loss_t2p = F.cross_entropy(logits.T, labels)
        pos_mask = torch.eye(bsz, dtype=torch.bool, device=pred.device)
    else:
        pos_mask = answer_ids.unsqueeze(1) == answer_ids.unsqueeze(0)
        pos_f = pos_mask.float()
        q_row = pos_f / pos_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        q_col = pos_f / pos_f.sum(dim=0, keepdim=True).clamp(min=1.0)
        loss_p2t = -(q_row * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        loss_t2p = -(q_col * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()

    loss = 0.5 * (loss_p2t + loss_t2p)

    with torch.no_grad():
        pos_cos = sim[pos_mask].mean().item()
        neg_mask = ~pos_mask
        neg_cos = sim[neg_mask].mean().item() if neg_mask.any() else 0.0
        emb_std = pred.std(dim=0).mean().item()
        metrics = {
            "loss": float(loss.item()),
            "pos_cos": float(pos_cos),
            "neg_cos": float(neg_cos),
            "logit_scale": float(scale.item()),
            "emb_std": float(emb_std),
        }
    return loss, metrics


class VLJEPA(nn.Module):
    """Full VL-JEPA model: X-Encoder + Query-Conditioned Predictor + Y-Encoder.

    Trained purely in continuous joint embedding space via Bi-Directional InfoNCE
    without generating answer tokens during training.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        embed_dim: int = 64,
        base_channels: int = 24,
        n_heads: int = 4,
        n_pred_layers: int = 2,
        max_query_len: int = 12,
        pad_id: int = 0,
        init_temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embed_dim = embed_dim
        self.pad_id = pad_id

        self.x_encoder = VisualClipEncoder(d_model=d_model, base_channels=base_channels)
        self.predictor = QueryConditionedPredictor(
            vocab_size=vocab_size,
            d_model=d_model,
            embed_dim=embed_dim,
            n_heads=n_heads,
            n_layers=n_pred_layers,
            max_query_len=max_query_len,
            pad_id=pad_id,
        )
        self.y_encoder = TextTargetEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            embed_dim=embed_dim,
            n_heads=n_heads,
            pad_id=pad_id,
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))

    def encode_vision(self, clips: torch.Tensor) -> torch.Tensor:
        return self.x_encoder(clips)

    def predict_embedding(self, clips: torch.Tensor, query_tokens: torch.Tensor) -> torch.Tensor:
        s_v = self.x_encoder(clips)
        return self.predictor(s_v, query_tokens)

    def encode_answer(self, answer_tokens: torch.Tensor) -> torch.Tensor:
        return self.y_encoder(answer_tokens)

    def forward(
        self,
        clips: torch.Tensor,
        query_tokens: torch.Tensor,
        answer_tokens: torch.Tensor,
        answer_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        pred_emb = self.predict_embedding(clips, query_tokens)
        target_emb = self.encode_answer(answer_tokens)
        loss, metrics = bidirectional_infonce_loss(
            pred_emb, target_emb, self.logit_scale, answer_ids=answer_ids
        )
        return pred_emb, target_emb, loss, metrics

    @torch.no_grad()
    def retrieve(
        self,
        clips: torch.Tensor,
        query_tokens: torch.Tensor,
        candidate_embs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score candidate answer embeddings by cosine similarity: (B, C)."""
        pred_emb = self.predict_embedding(clips, query_tokens)
        cand = F.normalize(candidate_embs, p=2, dim=-1)
        sims = pred_emb @ cand.T
        return sims, pred_emb


class SelectiveTextDecoder(nn.Module):
    """Lightweight post-hoc autoregressive GRU decoder mapping s_hat_Y -> answer text.

    Decoupled from VL-JEPA representation learning and invoked ONLY when semantic
    embedding drift exceeds threshold tau on a continuous video stream.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        d_dec: int = 64,
        n_layers: int = 2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_dec = d_dec
        self.n_layers = n_layers
        self.pad_id = pad_id

        self.tok_embed = nn.Embedding(vocab_size, d_dec, padding_idx=pad_id)
        self.h0_proj = nn.Linear(embed_dim, d_dec * n_layers)
        self.ctx_proj = nn.Linear(embed_dim, d_dec)
        self.gru = nn.GRU(d_dec * 2, d_dec, num_layers=n_layers, batch_first=True)
        self.norm = nn.LayerNorm(d_dec)
        self.lm_head = nn.Linear(d_dec, vocab_size)

    def _init_hidden(self, emb: torch.Tensor) -> torch.Tensor:
        bsz = emb.shape[0]
        h0 = torch.tanh(self.h0_proj(emb))
        return h0.view(bsz, self.n_layers, self.d_dec).transpose(0, 1).contiguous()

    def forward(self, emb: torch.Tensor, dec_input_tokens: torch.Tensor) -> torch.Tensor:
        seq_len = dec_input_tokens.shape[1]
        h0 = self._init_hidden(emb)
        ctx = self.ctx_proj(emb).unsqueeze(1).expand(-1, seq_len, -1)
        tok = self.tok_embed(dec_input_tokens)
        out, _ = self.gru(torch.cat([tok, ctx], dim=-1), h0)
        return self.lm_head(self.norm(out))

    def loss(
        self,
        emb: torch.Tensor,
        dec_input_tokens: torch.Tensor,
        dec_target_tokens: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.forward(emb, dec_input_tokens)
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            dec_target_tokens.reshape(-1),
            ignore_index=self.pad_id,
        )

    @torch.no_grad()
    def generate(
        self,
        emb: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 10,
    ) -> torch.Tensor:
        """Greedy autoregressive token-by-token decoding from continuous embedding s_hat_Y."""
        bsz = emb.shape[0]
        device = emb.device
        h = self._init_hidden(emb)
        ctx = self.ctx_proj(emb).unsqueeze(1)  # (B, 1, d_dec)

        cur_tok = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
        outputs = [cur_tok]
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            tok_e = self.tok_embed(cur_tok)
            out, h = self.gru(torch.cat([tok_e, ctx], dim=-1), h)
            logits = self.lm_head(self.norm(out[:, -1]))
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_id), next_tok)
            cur_tok = next_tok.unsqueeze(1)
            outputs.append(cur_tok)
            finished = finished | (next_tok == eos_id)
            if finished.all():
                break
        return torch.cat(outputs, dim=1)


@dataclass
class SelectiveDecodeResult:
    """Output and performance telemetry from running VL-JEPA Selective Decoding on a stream."""

    threshold: float
    drifts: np.ndarray  # (T-1,) step-to-step ||s_hat(t) - s_hat(t-1)||_2
    decoded_mask: np.ndarray  # (T-1,) bool indicating decoder invocation
    predicted_captions: List[str]
    decoder_calls: int
    total_steps: int
    decoder_savings_pct: float
    frame_accuracy: float
    event_precision: float
    event_recall: float
    event_f1: float
    elapsed_ms: float


class SelectiveStreamRunner:
    """Runs VL-JEPA with drift-gated Selective Decoding on continuous video streams."""

    def __init__(
        self,
        vljepa: VLJEPA,
        decoder: SelectiveTextDecoder,
        tokenizer: VocabTokenizer,
        max_query_len: int = 8,
        max_answer_len: int = 10,
    ) -> None:
        self.vljepa = vljepa
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.max_query_len = max_query_len
        self.max_answer_len = max_answer_len

    @staticmethod
    def _event_detection_f1(
        true_boundaries: List[int],
        pred_triggers: List[int],
        tolerance: int = 1,
    ) -> Tuple[float, float, float]:
        """Compute precision, recall, F1 of event triggers against true event boundaries."""
        if not true_boundaries and not pred_triggers:
            return 1.0, 1.0, 1.0
        if not pred_triggers or not true_boundaries:
            return 0.0, 0.0, 0.0

        matched_true = set()
        tp = 0
        for p in pred_triggers:
            for idx, tb in enumerate(true_boundaries):
                if idx not in matched_true and abs(p - tb) <= tolerance:
                    matched_true.add(idx)
                    tp += 1
                    break
        precision = tp / len(pred_triggers)
        recall = tp / len(true_boundaries)
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        return float(precision), float(recall), float(f1)

    @torch.no_grad()
    def run_stream(
        self,
        stream: VideoStream,
        threshold: float,
        device: Optional[torch.device] = None,
    ) -> SelectiveDecodeResult:
        """Process a video stream online, decoding ONLY when ||s_hat(t) - s_hat(t-1)||_2 > threshold."""
        dev = device if device is not None else next(self.vljepa.parameters()).device
        self.vljepa.eval()
        self.decoder.eval()

        q_ids = torch.tensor(
            [self.tokenizer.encode(stream.query, max_len=self.max_query_len)],
            dtype=torch.long,
            device=dev,
        )
        clips_t = torch.from_numpy(stream.clips).float().to(dev)
        n_steps = len(stream.captions)

        drifts = np.zeros(n_steps, dtype=np.float32)
        decoded_mask = np.zeros(n_steps, dtype=bool)
        pred_captions: List[str] = []

        prev_emb: Optional[torch.Tensor] = None
        cached_caption = ""
        decoder_calls = 0

        t_start = time.perf_counter()
        for t in range(n_steps):
            clip = clips_t[t : t + 1]
            s_hat = self.vljepa.predict_embedding(clip, q_ids)

            if prev_emb is None:
                drift_val = 0.0
                should_decode = True
            else:
                drift_val = float(torch.norm(s_hat - prev_emb, p=2, dim=-1).item())
                should_decode = drift_val > threshold

            drifts[t] = drift_val
            if should_decode:
                decoded_mask[t] = True
                decoder_calls += 1
                gen_ids = self.decoder.generate(
                    s_hat,
                    bos_id=self.tokenizer.bos_id,
                    eos_id=self.tokenizer.eos_id,
                    max_len=self.max_answer_len,
                )
                cached_caption = self.tokenizer.decode(gen_ids[0].tolist())
            pred_captions.append(cached_caption)
            prev_emb = s_hat

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        correct = sum(int(p == g) for p, g in zip(pred_captions, stream.captions))
        frame_acc = correct / max(1, n_steps)
        savings_pct = 100.0 * (1.0 - decoder_calls / max(1, n_steps))

        pred_triggers = [t for t in range(1, n_steps) if decoded_mask[t]]
        prec, rec, f1 = self._event_detection_f1(stream.event_boundaries, pred_triggers, tolerance=1)

        return SelectiveDecodeResult(
            threshold=float(threshold),
            drifts=drifts,
            decoded_mask=decoded_mask,
            predicted_captions=pred_captions,
            decoder_calls=decoder_calls,
            total_steps=n_steps,
            decoder_savings_pct=float(savings_pct),
            frame_accuracy=float(frame_acc),
            event_precision=prec,
            event_recall=rec,
            event_f1=f1,
            elapsed_ms=float(elapsed_ms),
        )


class AutoregressiveVLM(nn.Module):
    """Standard Autoregressive Token-VLM baseline sharing the exact VisualClipEncoder backbone.

    Uses query-conditioned visual cross-attention + multi-layer autoregressive GRU token
    decoder trained with standard token-by-token cross-entropy loss.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        base_channels: int = 24,
        n_heads: int = 4,
        n_dec_layers: int = 2,
        max_query_len: int = 12,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_dec_layers = n_dec_layers
        self.pad_id = pad_id

        self.x_encoder = VisualClipEncoder(d_model=d_model, base_channels=base_channels)
        self.query_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.query_pos = nn.Parameter(torch.randn(1, max_query_len, d_model) * 0.02)
        self.query_gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.query_norm = nn.LayerNorm(d_model)

        self.film = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
        )
        self.vis_attn = _CrossAttentionBlock(d_model, n_heads=n_heads, ffn_mult=2)

        # Autoregressive token decoder
        self.ans_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.h0_proj = nn.Linear(d_model * 2, d_model * n_dec_layers)
        self.dec_gru = nn.GRU(d_model * 2, d_model, num_layers=n_dec_layers, batch_first=True)
        self.step_attn_q = nn.Linear(d_model, d_model)
        self.step_attn_k = nn.Linear(d_model, d_model)
        self.step_attn_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, vocab_size),
        )

    def encode_context(
        self,
        clips: torch.Tensor,
        query_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode (clip, query) into modulated visual memory, summary ctx, and initial decoder h0."""
        s_v = self.x_encoder(clips)  # (B, 16, d_model)
        q_len = query_tokens.shape[1]
        qx = self.query_embed(query_tokens) + self.query_pos[:, :q_len, :]
        q_out, _ = self.query_gru(qx)
        valid = (query_tokens != self.pad_id).float().unsqueeze(-1)
        q_vec = self.query_norm((q_out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0))

        gamma, beta = self.film(q_vec).unsqueeze(1).chunk(2, dim=-1)
        vis_mem = s_v * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        pooled_vis = self.vis_attn(q_vec.unsqueeze(1), vis_mem).squeeze(1)

        joint = torch.cat([pooled_vis, q_vec], dim=-1)  # (B, 2*d_model)
        h0 = torch.tanh(self.h0_proj(joint)).view(clips.shape[0], self.n_dec_layers, self.d_model)
        h0 = h0.transpose(0, 1).contiguous()
        return vis_mem, pooled_vis, h0

    def decode_teacher_forced(
        self,
        vis_mem: torch.Tensor,
        pooled_vis: torch.Tensor,
        h0: torch.Tensor,
        dec_input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = dec_input_tokens.shape[1]
        tok = self.ans_embed(dec_input_tokens)
        ctx_rep = pooled_vis.unsqueeze(1).expand(-1, seq_len, -1)
        dec_out, _ = self.dec_gru(torch.cat([tok, ctx_rep], dim=-1), h0)  # (B, L, D)

        # Cross-attend each decoder step over the 16 visual tokens
        q = self.step_attn_q(dec_out)
        k = self.step_attn_k(vis_mem)
        v = self.step_attn_v(vis_mem)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_model ** -0.5)
        w = F.softmax(scores, dim=-1)
        step_ctx = torch.matmul(w, v)
        return self.out_proj(torch.cat([dec_out, step_ctx], dim=-1))

    def forward(
        self,
        clips: torch.Tensor,
        query_tokens: torch.Tensor,
        dec_input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        vis_mem, pooled_vis, h0 = self.encode_context(clips, query_tokens)
        return self.decode_teacher_forced(vis_mem, pooled_vis, h0, dec_input_tokens)

    def loss(
        self,
        clips: torch.Tensor,
        query_tokens: torch.Tensor,
        dec_input_tokens: torch.Tensor,
        dec_target_tokens: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.forward(clips, query_tokens, dec_input_tokens)
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            dec_target_tokens.reshape(-1),
            ignore_index=self.pad_id,
        )

    @torch.no_grad()
    def generate(
        self,
        clips: torch.Tensor,
        query_tokens: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 10,
    ) -> torch.Tensor:
        """Greedy token-by-token autoregressive generation."""
        vis_mem, pooled_vis, h = self.encode_context(clips, query_tokens)
        k = self.step_attn_k(vis_mem)
        v = self.step_attn_v(vis_mem)
        ctx_step = pooled_vis.unsqueeze(1)

        bsz = clips.shape[0]
        device = clips.device
        cur_tok = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
        outputs = [cur_tok]
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            tok_e = self.ans_embed(cur_tok)
            dec_out, h = self.dec_gru(torch.cat([tok_e, ctx_step], dim=-1), h)
            q = self.step_attn_q(dec_out)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_model ** -0.5)
            step_ctx = torch.matmul(F.softmax(scores, dim=-1), v)
            logits = self.out_proj(torch.cat([dec_out, step_ctx], dim=-1))[:, -1]
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_id), next_tok)
            cur_tok = next_tok.unsqueeze(1)
            outputs.append(cur_tok)
            finished = finished | (next_tok == eos_id)
            if finished.all():
                break
        return torch.cat(outputs, dim=1)

    @torch.no_grad()
    def score_candidates(
        self,
        clips: torch.Tensor,
        query_tokens: torch.Tensor,
        cand_dec_in: torch.Tensor,
        cand_dec_tgt: torch.Tensor,
    ) -> torch.Tensor:
        """Score all C candidate answers by length-normalized log-likelihood: (B, C)."""
        vis_mem, pooled_vis, h0 = self.encode_context(clips, query_tokens)
        bsz = clips.shape[0]
        num_cands, seq_len = cand_dec_in.shape

        scores = torch.empty((bsz, num_cands), dtype=torch.float32, device=clips.device)
        chunk_size = 32
        for start in range(0, num_cands, chunk_size):
            end = min(start + chunk_size, num_cands)
            c_chunk = end - start

            vis_exp = vis_mem.unsqueeze(1).expand(bsz, c_chunk, -1, -1).reshape(bsz * c_chunk, vis_mem.shape[1], -1)
            pool_exp = pooled_vis.unsqueeze(1).expand(bsz, c_chunk, -1).reshape(bsz * c_chunk, -1)
            h0_exp = h0.unsqueeze(2).expand(self.n_dec_layers, bsz, c_chunk, -1).reshape(self.n_dec_layers, bsz * c_chunk, -1)
            in_exp = cand_dec_in[start:end].unsqueeze(0).expand(bsz, c_chunk, seq_len).reshape(bsz * c_chunk, seq_len)
            tgt_exp = cand_dec_tgt[start:end].unsqueeze(0).expand(bsz, c_chunk, seq_len).reshape(bsz * c_chunk, seq_len)

            logits = self.decode_teacher_forced(vis_exp, pool_exp, h0_exp, in_exp)
            log_probs = F.log_softmax(logits, dim=-1)
            tok_lp = log_probs.gather(-1, tgt_exp.unsqueeze(-1)).squeeze(-1)
            valid = (tgt_exp != self.pad_id).float()
            mean_lp = (tok_lp * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            scores[:, start:end] = mean_lp.view(bsz, c_chunk)
        return scores
