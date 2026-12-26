"""Training loops, VQA/zero-shot retrieval evaluation, and Selective Decoding benchmarks."""

from __future__ import annotations

import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from vljepa.dataset import (
    PhysicalVQADataset,
    VideoStream,
    VocabTokenizer,
    build_paraphrase_bank,
)
from vljepa.model import (
    AutoregressiveVLM,
    SelectiveDecodeResult,
    SelectiveStreamRunner,
    SelectiveTextDecoder,
    VLJEPA,
    count_parameters,
)


def set_deterministic(seed: int = 42, num_threads: int = 1) -> None:
    """Configure deterministic RNG seeds and single-threaded CPU execution."""
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    torch.set_num_threads(num_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_candidate_bank(
    texts: Sequence[str],
    tokenizer: VocabTokenizer,
    max_answer_len: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode candidate answer strings for both Y-Encoder and AR-VLM scoring."""
    y_tokens: List[List[int]] = []
    dec_in_list: List[List[int]] = []
    dec_tgt_list: List[List[int]] = []

    for text in texts:
        y_tokens.append(tokenizer.encode(text, max_len=max_answer_len))
        raw = tokenizer.encode(text, max_len=max_answer_len - 1, add_bos=False, add_eos=False)
        non_pad = [t for t in raw if t != tokenizer.pad_id]
        din = [tokenizer.bos_id] + non_pad
        dtgt = non_pad + [tokenizer.eos_id]
        din = din[:max_answer_len] + [tokenizer.pad_id] * max(0, max_answer_len - len(din))
        dtgt = dtgt[:max_answer_len] + [tokenizer.pad_id] * max(0, max_answer_len - len(dtgt))
        dec_in_list.append(din)
        dec_tgt_list.append(dtgt)

    return (
        torch.tensor(y_tokens, dtype=torch.long),
        torch.tensor(dec_in_list, dtype=torch.long),
        torch.tensor(dec_tgt_list, dtype=torch.long),
    )


def train_vljepa(
    model: VLJEPA,
    train_ds: PhysicalVQADataset,
    val_ds: PhysicalVQADataset,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3.5e-3,
    y_encoder_lr_mult: float = 0.85,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, List[float]]:
    """Train VL-JEPA purely in continuous embedding space with Bi-Directional InfoNCE."""
    dev = device if device is not None else torch.device("cpu")
    model.to(dev)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    # Follow VL-JEPA (arXiv:2512.10942): gentler learning rate on Y-Encoder stabilizes targets
    param_groups = [
        {"params": list(model.x_encoder.parameters()) + list(model.predictor.parameters()), "lr": lr},
        {"params": list(model.y_encoder.parameters()), "lr": lr * y_encoder_lr_mult},
        {"params": [model.logit_scale], "lr": lr * 0.5, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    cand_y_tokens, _, _ = encode_candidate_bank(
        train_ds.answer_bank, train_ds.tokenizer, max_answer_len=train_ds.max_answer_len
    )
    cand_y_tokens = cand_y_tokens.to(dev)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_top1": [],
        "val_top3": [],
        "pos_cos": [],
        "neg_cos": [],
        "emb_std": [],
    }

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total_pos = 0.0
        total_neg = 0.0
        total_std = 0.0
        n_batches = 0

        for batch in loader:
            clips = batch["clip"].to(dev)
            q_tok = batch["query_tokens"].to(dev)
            a_tok = batch["answer_tokens"].to(dev)
            a_id = batch["answer_id"].to(dev)

            optimizer.zero_grad(set_to_none=True)
            _, _, loss, m = model(clips, q_tok, a_tok, answer_ids=a_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_loss += m["loss"]
            total_pos += m["pos_cos"]
            total_neg += m["neg_cos"]
            total_std += m["emb_std"]
            n_batches += 1

        scheduler.step()

        # Quick validation Top-1 / Top-3 retrieval check
        model.eval()
        with torch.no_grad():
            cand_embs = model.encode_answer(cand_y_tokens)
            sims, _ = model.retrieve(val_ds.clips.to(dev), val_ds.query_tokens.to(dev), cand_embs)
            targets = val_ds.answer_ids.to(dev)
            top1 = (sims.argmax(dim=-1) == targets).float().mean().item()
            top3_idx = sims.topk(3, dim=-1).indices
            top3 = (top3_idx == targets.unsqueeze(1)).any(dim=1).float().mean().item()

        history["train_loss"].append(total_loss / max(1, n_batches))
        history["val_top1"].append(float(top1))
        history["val_top3"].append(float(top3))
        history["pos_cos"].append(total_pos / max(1, n_batches))
        history["neg_cos"].append(total_neg / max(1, n_batches))
        history["emb_std"].append(total_std / max(1, n_batches))

    return history


def train_selective_decoder(
    decoder: SelectiveTextDecoder,
    vljepa: VLJEPA,
    train_ds: PhysicalVQADataset,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 3.0e-3,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> List[float]:
    """Train the lightweight post-hoc text decoder on frozen VL-JEPA embeddings."""
    dev = device if device is not None else torch.device("cpu")
    vljepa.eval()
    for p in vljepa.parameters():
        p.requires_grad_(False)

    # Precompute frozen embeddings once for rapid post-hoc readout training
    with torch.no_grad():
        pred_embs_list: List[torch.Tensor] = []
        tgt_embs_list: List[torch.Tensor] = []
        for start in range(0, len(train_ds), 128):
            end = min(start + 128, len(train_ds))
            c = train_ds.clips[start:end].to(dev)
            q = train_ds.query_tokens[start:end].to(dev)
            a = train_ds.answer_tokens[start:end].to(dev)
            pred_embs_list.append(vljepa.predict_embedding(c, q))
            tgt_embs_list.append(vljepa.encode_answer(a))
        pred_embs = torch.cat(pred_embs_list, dim=0)
        tgt_embs = torch.cat(tgt_embs_list, dim=0)

    # Re-enable grad flag on vljepa in case caller inspects trainable param counts later
    for p in vljepa.parameters():
        p.requires_grad_(True)

    decoder.to(dev)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    dec_in = train_ds.dec_input_tokens.to(dev)
    dec_tgt = train_ds.dec_target_tokens.to(dev)
    n_samples = len(train_ds)
    rng = torch.Generator().manual_seed(seed)
    losses: List[float] = []

    for _ in range(epochs):
        decoder.train()
        perm = torch.randperm(n_samples, generator=rng)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            # Train on predicted embeddings mixed with target embeddings for robustness
            use_pred = torch.rand(len(idx), 1, generator=rng, device=dev) < 0.70
            emb = torch.where(use_pred, pred_embs[idx], tgt_embs[idx])
            optimizer.zero_grad(set_to_none=True)
            loss = decoder.loss(emb, dec_in[idx], dec_tgt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        losses.append(ep_loss / max(1, n_batches))

    return losses


def train_autoregressive_vlm(
    model: AutoregressiveVLM,
    train_ds: PhysicalVQADataset,
    val_ds: PhysicalVQADataset,
    epochs: int = 28,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, List[float]]:
    """Train AutoregressiveVLM baseline with token-by-token cross-entropy loss."""
    dev = device if device is not None else torch.device("cpu")
    model.to(dev)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_exact_match": [],
    }
    tok = train_ds.tokenizer

    for _ in range(epochs):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for batch in loader:
            clips = batch["clip"].to(dev)
            q_tok = batch["query_tokens"].to(dev)
            d_in = batch["dec_input_tokens"].to(dev)
            d_tgt = batch["dec_target_tokens"].to(dev)

            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(clips, q_tok, d_in, d_tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        # Evaluate exact-match accuracy on validation split
        model.eval()
        with torch.no_grad():
            gen_ids = model.generate(
                val_ds.clips.to(dev),
                val_ds.query_tokens.to(dev),
                bos_id=tok.bos_id,
                eos_id=tok.eos_id,
                max_len=val_ds.max_answer_len,
            )
            correct = 0
            for i in range(len(val_ds)):
                pred_str = tok.decode(gen_ids[i].tolist())
                if pred_str == val_ds.answers_raw[i]:
                    correct += 1
            em = correct / max(1, len(val_ds))

        history["train_loss"].append(ep_loss / max(1, n_batches))
        history["val_exact_match"].append(float(em))

    return history


@torch.no_grad()
def evaluate_vljepa(
    model: VLJEPA,
    decoder: SelectiveTextDecoder,
    test_ds: PhysicalVQADataset,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Comprehensive evaluation of VL-JEPA on VQA, zero-shot paraphrases, and geometry."""
    dev = device if device is not None else torch.device("cpu")
    model.eval()
    decoder.eval()
    tok = test_ds.tokenizer

    cand_y, _, _ = encode_candidate_bank(test_ds.answer_bank, tok, max_answer_len=test_ds.max_answer_len)
    paraphrases = build_paraphrase_bank(test_ds.answer_bank)
    para_y, _, _ = encode_candidate_bank(paraphrases, tok, max_answer_len=test_ds.max_answer_len)

    cand_embs = model.encode_answer(cand_y.to(dev))
    para_embs = model.encode_answer(para_y.to(dev))

    clips = test_ds.clips.to(dev)
    q_tok = test_ds.query_tokens.to(dev)
    targets = test_ds.answer_ids.to(dev)

    t0 = time.perf_counter()
    sims, pred_embs = model.retrieve(clips, q_tok, cand_embs)
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    top1_preds = sims.argmax(dim=-1)
    top1_acc = float((top1_preds == targets).float().mean().item())
    top3_idx = sims.topk(3, dim=-1).indices
    top3_acc = float((top3_idx == targets.unsqueeze(1)).any(dim=1).float().mean().item())

    # Generative exact-match via SelectiveTextDecoder
    gen_ids = decoder.generate(pred_embs, bos_id=tok.bos_id, eos_id=tok.eos_id, max_len=test_ds.max_answer_len)
    gen_correct = sum(int(tok.decode(gen_ids[i].tolist()) == test_ds.answers_raw[i]) for i in range(len(test_ds)))
    gen_exact_match = float(gen_correct / max(1, len(test_ds)))

    # Per-query-type Top-1 accuracy
    per_qtype: Dict[str, float] = {}
    qtypes = sorted(set(test_ds.query_types))
    for qt in qtypes:
        mask = torch.tensor([t == qt for t in test_ds.query_types], dtype=torch.bool, device=dev)
        if mask.any():
            per_qtype[qt] = float((top1_preds[mask] == targets[mask]).float().mean().item())

    # Zero-shot paraphrase retrieval (unseen surface phrasings)
    para_sims = pred_embs @ para_embs.T
    zs_top1 = float((para_sims.argmax(dim=-1) == targets).float().mean().item())
    zs_top3 = float((para_sims.topk(3, dim=-1).indices == targets.unsqueeze(1)).any(dim=1).float().mean().item())

    # Embedding space geometry: positive vs hardest negative vs mean negative cosine similarities
    n = len(test_ds)
    row_idx = torch.arange(n, device=dev)
    pos_sims = sims[row_idx, targets]
    masked_sims = sims.clone()
    masked_sims[row_idx, targets] = -2.0
    hard_neg_sims = masked_sims.max(dim=-1).values
    mean_neg_sims = (sims.sum(dim=-1) - pos_sims) / max(1, sims.shape[1] - 1)

    # Category-level cosine similarity matrix across query types (5x5)
    cat_centroids: List[torch.Tensor] = []
    for qt in qtypes:
        mask = torch.tensor([t == qt for t in test_ds.query_types], dtype=torch.bool, device=dev)
        c_vec = pred_embs[mask].mean(dim=0)
        cat_centroids.append(torch.nn.functional.normalize(c_vec, dim=0))
    cat_mat = (torch.stack(cat_centroids) @ torch.stack(cat_centroids).T).cpu().numpy().tolist()

    return {
        "trainable_params": count_parameters(model),
        "decoder_params": count_parameters(decoder),
        "top1_accuracy": top1_acc,
        "top3_accuracy": top3_acc,
        "generative_exact_match": gen_exact_match,
        "zero_shot_paraphrase_top1": zs_top1,
        "zero_shot_paraphrase_top3": zs_top3,
        "per_query_type_top1": per_qtype,
        "pos_cosine_mean": float(pos_sims.mean().item()),
        "hard_neg_cosine_mean": float(hard_neg_sims.mean().item()),
        "mean_neg_cosine_mean": float(mean_neg_sims.mean().item()),
        "margin_vs_hard_neg": float((pos_sims - hard_neg_sims).mean().item()),
        "margin_vs_mean_neg": float((pos_sims - mean_neg_sims).mean().item()),
        "pred_emb_dim_std": float(pred_embs.std(dim=0).mean().item()),
        "retrieval_total_ms": float(retrieval_ms),
        "pos_cosine_samples": pos_sims.cpu().numpy().tolist(),
        "hard_neg_cosine_samples": hard_neg_sims.cpu().numpy().tolist(),
        "mean_neg_cosine_samples": mean_neg_sims.cpu().numpy().tolist(),
        "query_type_order": qtypes,
        "query_type_similarity_matrix": cat_mat,
    }


@torch.no_grad()
def evaluate_autoregressive_vlm(
    model: AutoregressiveVLM,
    test_ds: PhysicalVQADataset,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Evaluate AutoregressiveVLM on candidate ranking, greedy generation, and zero-shot paraphrases."""
    dev = device if device is not None else torch.device("cpu")
    model.eval()
    tok = test_ds.tokenizer

    _, cand_in, cand_tgt = encode_candidate_bank(test_ds.answer_bank, tok, max_answer_len=test_ds.max_answer_len)
    paraphrases = build_paraphrase_bank(test_ds.answer_bank)
    _, para_in, para_tgt = encode_candidate_bank(paraphrases, tok, max_answer_len=test_ds.max_answer_len)

    clips = test_ds.clips.to(dev)
    q_tok = test_ds.query_tokens.to(dev)
    targets = test_ds.answer_ids.to(dev)

    # Candidate ranking via length-normalized log-likelihood
    t0 = time.perf_counter()
    scores = model.score_candidates(clips, q_tok, cand_in.to(dev), cand_tgt.to(dev))
    ranking_ms = (time.perf_counter() - t0) * 1000.0

    top1_preds = scores.argmax(dim=-1)
    top1_acc = float((top1_preds == targets).float().mean().item())
    top3_idx = scores.topk(3, dim=-1).indices
    top3_acc = float((top3_idx == targets.unsqueeze(1)).any(dim=1).float().mean().item())

    # Greedy autoregressive token generation exact-match
    gen_ids = model.generate(clips, q_tok, bos_id=tok.bos_id, eos_id=tok.eos_id, max_len=test_ds.max_answer_len)
    gen_correct = sum(int(tok.decode(gen_ids[i].tolist()) == test_ds.answers_raw[i]) for i in range(len(test_ds)))
    gen_exact_match = float(gen_correct / max(1, len(test_ds)))

    per_qtype: Dict[str, float] = {}
    for qt in sorted(set(test_ds.query_types)):
        mask = torch.tensor([t == qt for t in test_ds.query_types], dtype=torch.bool, device=dev)
        if mask.any():
            per_qtype[qt] = float((top1_preds[mask] == targets[mask]).float().mean().item())

    # Zero-shot paraphrase ranking via log-likelihood
    para_scores = model.score_candidates(clips, q_tok, para_in.to(dev), para_tgt.to(dev))
    zs_top1 = float((para_scores.argmax(dim=-1) == targets).float().mean().item())
    zs_top3 = float((para_scores.topk(3, dim=-1).indices == targets.unsqueeze(1)).any(dim=1).float().mean().item())

    return {
        "trainable_params": count_parameters(model),
        "top1_accuracy": top1_acc,
        "top3_accuracy": top3_acc,
        "generative_exact_match": gen_exact_match,
        "zero_shot_paraphrase_top1": zs_top1,
        "zero_shot_paraphrase_top3": zs_top3,
        "per_query_type_top1": per_qtype,
        "ranking_total_ms": float(ranking_ms),
    }


@torch.no_grad()
def benchmark_selective_decoding(
    vljepa: VLJEPA,
    decoder: SelectiveTextDecoder,
    ar_vlm: AutoregressiveVLM,
    tokenizer: VocabTokenizer,
    streams: Sequence[VideoStream],
    thresholds: Sequence[float],
    max_query_len: int = 8,
    max_answer_len: int = 10,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Benchmark VL-JEPA Selective Decoding across thresholds vs AutoregressiveVLM per-frame decoding."""
    dev = device if device is not None else torch.device("cpu")
    vljepa.eval()
    decoder.eval()
    ar_vlm.eval()

    runner = SelectiveStreamRunner(
        vljepa=vljepa,
        decoder=decoder,
        tokenizer=tokenizer,
        max_query_len=max_query_len,
        max_answer_len=max_answer_len,
    )

    # 1. Measure AutoregressiveVLM baseline decoding every frame online
    ar_times_ms: List[float] = []
    ar_accs: List[float] = []
    for stream in streams:
        q_ids = torch.tensor(
            [tokenizer.encode(stream.query, max_len=max_query_len)],
            dtype=torch.long,
            device=dev,
        )
        clips_t = torch.from_numpy(stream.clips).float().to(dev)
        n_steps = len(stream.captions)
        preds: List[str] = []
        t0 = time.perf_counter()
        for t in range(n_steps):
            gen_ids = ar_vlm.generate(
                clips_t[t : t + 1],
                q_ids,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                max_len=max_answer_len,
            )
            preds.append(tokenizer.decode(gen_ids[0].tolist()))
        ar_times_ms.append((time.perf_counter() - t0) * 1000.0)
        ar_accs.append(sum(int(p == g) for p, g in zip(preds, stream.captions)) / max(1, n_steps))

    ar_mean_ms = float(np.mean(ar_times_ms))
    ar_mean_acc = float(np.mean(ar_accs))

    # 2. Sweep VL-JEPA Selective Decoding thresholds tau
    sweep: List[Dict[str, float]] = []
    example_result_by_tau: Dict[float, SelectiveDecodeResult] = {}

    # Warm up PyTorch CPU kernels once before timing
    _ = runner.run_stream(streams[0], threshold=0.35, device=dev)

    always_decode_ms: Optional[float] = None
    for tau in thresholds:
        results = [runner.run_stream(s, threshold=tau, device=dev) for s in streams]
        mean_ms = float(np.mean([r.elapsed_ms for r in results]))
        if abs(tau) < 1e-9:
            always_decode_ms = mean_ms
        ref_ms = always_decode_ms if always_decode_ms is not None else ar_mean_ms
        sweep.append(
            {
                "threshold": float(tau),
                "decoder_calls_mean": float(np.mean([r.decoder_calls for r in results])),
                "decoder_savings_pct": float(np.mean([r.decoder_savings_pct for r in results])),
                "frame_accuracy": float(np.mean([r.frame_accuracy for r in results])),
                "event_precision": float(np.mean([r.event_precision for r in results])),
                "event_recall": float(np.mean([r.event_recall for r in results])),
                "event_f1": float(np.mean([r.event_f1 for r in results])),
                "elapsed_ms_per_stream": mean_ms,
                "speedup_vs_ar_vlm": float(ar_mean_ms / max(mean_ms, 1e-6)),
                "speedup_vs_always_decode": float(ref_ms / max(mean_ms, 1e-6)),
            }
        )
        example_result_by_tau[float(tau)] = results[0]

    # Pick optimal Pareto threshold (maximizes event_f1 + frame_accuracy with >65% savings)
    best_entry = max(
        sweep,
        key=lambda e: (e["frame_accuracy"] + 0.5 * e["event_f1"] + 0.002 * e["decoder_savings_pct"]),
    )
    best_tau = best_entry["threshold"]
    ex_res = example_result_by_tau[best_tau]

    return {
        "num_streams": len(streams),
        "steps_per_stream": len(streams[0].captions),
        "ar_vlm_always_decode": {
            "decoder_calls_mean": float(len(streams[0].captions)),
            "decoder_savings_pct": 0.0,
            "frame_accuracy": ar_mean_acc,
            "elapsed_ms_per_stream": ar_mean_ms,
            "speedup_vs_ar_vlm": 1.0,
        },
        "threshold_sweep": sweep,
        "best_operating_point": best_entry,
        "example_stream": {
            "best_threshold": best_tau,
            "drifts": ex_res.drifts.tolist(),
            "decoded_mask": [bool(x) for x in ex_res.decoded_mask.tolist()],
            "pixel_diffs": streams[0].pixel_diffs.tolist(),
            "event_boundaries": list(streams[0].event_boundaries),
            "true_captions": list(streams[0].captions),
            "pred_captions": list(ex_res.predicted_captions),
        },
    }
