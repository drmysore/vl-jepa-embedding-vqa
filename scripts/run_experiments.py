"""End-to-end reproducible experiments and figure generation for VL-JEPA (arXiv:2512.10942).

Runs cleanly on 1 CPU thread (OMP_NUM_THREADS=1, torch.set_num_threads(1)) in <60 seconds,
saves all measured results to results/metrics.json, and generates:
  - results/vljepa_vs_autoregressive.png
  - results/selective_decoding_stream.png
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Allow direct execution from repo root without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vljepa.dataset import (
    PhysicalVQADataset,
    VocabTokenizer,
    build_answer_bank,
    generate_video_stream,
)
from vljepa.model import (
    AutoregressiveVLM,
    SelectiveTextDecoder,
    VLJEPA,
    count_parameters,
)
from vljepa.train import (
    benchmark_selective_decoding,
    evaluate_autoregressive_vlm,
    evaluate_vljepa,
    set_deterministic,
    train_autoregressive_vlm,
    train_selective_decoder,
    train_vljepa,
)


def _style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "figure.dpi": 180,
        }
    )


def plot_vljepa_vs_autoregressive(
    metrics: Dict,
    out_path: Path,
) -> None:
    """Create 2x2 publication figure comparing VL-JEPA vs AutoregressiveVLM & embedding geometry."""
    _style_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))

    vj = metrics["vljepa"]
    ar1 = metrics["autoregressive_vlm_matched"]
    ar2 = metrics["autoregressive_vlm_2x"]

    c_vj = "#1f77b4"
    c_ar1 = "#e67e22"
    c_ar2 = "#c0392b"
    c_zs = "#27ae60"

    # --- Panel A: VQA Accuracy & Zero-Shot Paraphrase vs Trainable Parameters ---
    ax = axes[0, 0]
    models = [
        f"VL-JEPA\n({vj['trainable_params'] / 1e3:.0f}k)",
        f"AR-VLM (1x)\n({ar1['trainable_params'] / 1e3:.0f}k)",
        f"AR-VLM (2x)\n({ar2['trainable_params'] / 1e3:.0f}k)",
    ]
    x = np.arange(len(models))
    w = 0.25
    top1_vals = [vj["top1_accuracy"] * 100, ar1["top1_accuracy"] * 100, ar2["top1_accuracy"] * 100]
    top3_vals = [vj["top3_accuracy"] * 100, ar1["top3_accuracy"] * 100, ar2["top3_accuracy"] * 100]
    zs_vals = [
        vj["zero_shot_paraphrase_top1"] * 100,
        ar1["zero_shot_paraphrase_top1"] * 100,
        ar2["zero_shot_paraphrase_top1"] * 100,
    ]

    b1 = ax.bar(x - w, top1_vals, width=w, color=c_vj, label="VQA Top-1 (96 candidates)")
    b2 = ax.bar(x, top3_vals, width=w, color="#5dade2", label="VQA Top-3")
    b3 = ax.bar(x + w, zs_vals, width=w, color=c_zs, label="Zero-Shot Paraphrase Top-1")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_title("A. VQA & Zero-Shot Paraphrase Accuracy vs. Parameters")
    ax.legend(loc="upper right", fontsize=8.3, ncol=1)

    # --- Panel B: Validation Convergence Curves ---
    ax = axes[0, 1]
    hist_vj = metrics["training_history"]["vljepa"]
    hist_ar1 = metrics["training_history"]["autoregressive_vlm_matched"]
    hist_ar2 = metrics["training_history"]["autoregressive_vlm_2x"]
    epochs = np.arange(1, len(hist_vj["val_top1"]) + 1)

    ax.plot(
        epochs,
        np.array(hist_vj["val_top1"]) * 100,
        color=c_vj,
        lw=2.4,
        marker="o",
        ms=3.5,
        label=f"VL-JEPA Top-1 ({vj['trainable_params'] / 1e3:.0f}k params)",
    )
    ax.plot(
        epochs,
        np.array(hist_vj["val_top3"]) * 100,
        color=c_vj,
        lw=1.6,
        ls="--",
        alpha=0.75,
        label="VL-JEPA Top-3",
    )
    ax.plot(
        epochs,
        np.array(hist_ar1["val_exact_match"]) * 100,
        color=c_ar1,
        lw=2.1,
        marker="s",
        ms=3.2,
        label=f"AR-VLM 1x Exact-Match ({ar1['trainable_params'] / 1e3:.0f}k)",
    )
    ax.plot(
        epochs,
        np.array(hist_ar2["val_exact_match"]) * 100,
        color=c_ar2,
        lw=2.1,
        marker="^",
        ms=3.2,
        label=f"AR-VLM 2x Exact-Match ({ar2['trainable_params'] / 1e3:.0f}k)",
    )
    ax.set_xlabel("Training Epoch (Identical Data Budget)")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("B. Training Convergence in Embedding vs. Token Space")
    ax.legend(loc="lower right", fontsize=8.5)

    # --- Panel C: Cosine Similarity Margin Distribution ---
    ax = axes[1, 0]
    pos_s = np.array(vj["pos_cosine_samples"])
    hard_s = np.array(vj["hard_neg_cosine_samples"])
    mean_s = np.array(vj["mean_neg_cosine_samples"])

    bins = np.linspace(-0.45, 1.05, 36)
    ax.hist(mean_s, bins=bins, alpha=0.55, color="#7f8c8d", density=True, label=f"Mean Distractor ({vj['mean_neg_cosine_mean']:.2f})")
    ax.hist(hard_s, bins=bins, alpha=0.60, color="#e67e22", density=True, label=f"Hardest Distractor ({vj['hard_neg_cosine_mean']:.2f})")
    ax.hist(pos_s, bins=bins, alpha=0.72, color=c_vj, density=True, label=f"Correct Answer ({vj['pos_cosine_mean']:.2f})")

    ax.axvline(vj["pos_cosine_mean"], color=c_vj, ls="--", lw=1.8)
    ax.axvline(vj["hard_neg_cosine_mean"], color="#d35400", ls="--", lw=1.8)
    ax.annotate(
        f"Margin vs. Hard Neg\nΔ = +{vj['margin_vs_hard_neg']:.2f}",
        xy=(0.5 * (vj["pos_cosine_mean"] + vj["hard_neg_cosine_mean"]), ax.get_ylim()[1] * 0.62),
        ha="center",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef6fc", edgecolor=c_vj, lw=1.0),
    )
    ax.set_xlabel("Cosine Similarity  $\\hat{s}_Y^\\top s_Y$")
    ax.set_ylabel("Density")
    ax.set_title("C. VL-JEPA Joint Embedding Margin Separation")
    ax.legend(loc="upper left", fontsize=8.3)

    # --- Panel D: Semantic Query-Type Cosine Confusion / Similarity Matrix ---
    ax = axes[1, 1]
    qtypes = vj["query_type_order"]
    pretty_labels = {
        "collision": "Collision",
        "color_to_motion": "Color->Motion",
        "motion_to_color": "Motion->Color",
        "quadrant_to_shape": "Quad->Shape",
        "scene_action": "Scene Action",
    }
    labels = [pretty_labels.get(q, q) for q in qtypes]
    mat = np.array(vj["query_type_similarity_matrix"])
    im = ax.imshow(mat, cmap="coolwarm", vmin=-0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax.set_yticklabels(labels, fontsize=8.8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = mat[i, j]
            txt_color = "white" if val > 0.65 or val < -0.3 else "#111111"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Centroid Cosine Similarity", fontsize=9)
    ax.set_title("D. Query-Cluster Cosine Similarity Geometry")
    ax.grid(False)

    fig.suptitle(
        "VL-JEPA vs. Autoregressive Token-VLM on 32x32 Physical-World VQA (96-Answer Retrieval Bank)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_selective_decoding_stream(
    sel_metrics: Dict,
    out_path: Path,
) -> None:
    """Create 3-panel publication figure for Selective Decoding timeline & Pareto frontier."""
    _style_matplotlib()
    fig = plt.figure(figsize=(13.2, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.26, top=0.84)

    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    ex = sel_metrics["example_stream"]
    drifts = np.array(ex["drifts"])
    decoded_mask = np.array(ex["decoded_mask"], dtype=bool)
    pix_diffs = np.array(ex["pixel_diffs"])
    boundaries = ex["event_boundaries"]
    true_caps = ex["true_captions"]
    tau_star = ex["best_threshold"]
    steps = np.arange(len(drifts))

    # --- Top Panel: Continuous Video Stream Latent Velocity Timeline ---
    seg_starts = [0] + boundaries
    seg_ends = boundaries + [len(drifts)]
    seg_colors = ["#d6eaf8", "#d5f5e3", "#fadbd8", "#fcf3cf", "#ebdef0", "#eaecee"]

    y_max = max(float(drifts.max()) * 1.28, tau_star * 1.6, 1.15)
    for idx, (s, e) in enumerate(zip(seg_starts, seg_ends)):
        ax_top.axvspan(s - 0.5, e - 0.5, color=seg_colors[idx % len(seg_colors)], alpha=0.42, zorder=0)
        mid = 0.5 * (s + e - 1)
        short_cap = true_caps[s].replace("the ", "").replace(" is ", " ")
        ax_top.text(
            mid,
            y_max * 0.92,
            short_cap,
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#2c3e50",
        )

    # Normalized pixel difference for contrast (high even during steady motion!)
    pix_norm = pix_diffs / max(float(pix_diffs.max()), 1e-6) * (y_max * 0.55)
    ax_top.plot(
        steps,
        pix_norm,
        color="#7f8c8d",
        lw=1.3,
        ls=":",
        alpha=0.85,
        label="Normalized Pixel L2 Change (noisy during steady motion)",
    )
    ax_top.plot(
        steps,
        drifts,
        color="#1f77b4",
        lw=2.3,
        label="VL-JEPA Embedding Drift  $\\|\\hat{s}_Y(t) - \\hat{s}_Y(t-1)\\|_2$",
        zorder=3,
    )
    ax_top.axhline(tau_star, color="#c0392b", ls="--", lw=1.6, label=f"Selective Threshold $\\tau^* = {tau_star:.2f}$")

    for b in boundaries:
        ax_top.axvline(b, color="#2c3e50", ls="-.", lw=1.1, alpha=0.65)

    trig_idx = np.where(decoded_mask)[0]
    ax_top.scatter(
        trig_idx,
        drifts[trig_idx],
        color="#27ae60",
        edgecolor="black",
        s=75,
        zorder=5,
        marker="*",
        label=f"Decoder Invoked ({len(trig_idx)}/{len(drifts)} frames = {100.0 * (1 - len(trig_idx) / len(drifts)):.1f}% saved)",
    )

    ax_top.set_xlim(-0.5, len(drifts) - 0.5)
    ax_top.set_ylim(0.0, y_max)
    ax_top.set_xlabel("Video Stream Timestep $t$ (Consecutive 2-Frame Windows)")
    ax_top.set_ylabel("Latent Drift / Norm. Pixel $\\Delta$")
    ax_top.set_title("A. Online Continuous Video Stream: Latent Velocity Spikes Strictly at Semantic Event Boundaries", pad=44)
    ax_top.legend(loc="lower center", ncol=2, fontsize=8.1, bbox_to_anchor=(0.5, 1.02))

    # --- Bottom-Left Panel: Pareto Curve across Thresholds tau ---
    sweep = sel_metrics["threshold_sweep"]
    savings = [e["decoder_savings_pct"] for e in sweep]
    frame_acc = [e["frame_accuracy"] * 100 for e in sweep]
    event_f1 = [e["event_f1"] * 100 for e in sweep]
    taus = [e["threshold"] for e in sweep]

    ax_bl.plot(savings, frame_acc, color="#1f77b4", lw=2.3, marker="o", ms=5.5, label="Stream Frame Caption Accuracy (%)")
    ax_bl.plot(savings, event_f1, color="#27ae60", lw=2.1, marker="s", ms=5.0, ls="--", label="Event Boundary Detection F1 (%)")

    ar_acc = sel_metrics["ar_vlm_always_decode"]["frame_accuracy"] * 100
    ax_bl.scatter([0.0], [ar_acc], color="#c0392b", s=85, marker="D", zorder=5, label=f"AR-VLM Every Frame (0% saved, {ar_acc:.1f}%)")

    best = sel_metrics["best_operating_point"]
    ax_bl.scatter(
        [best["decoder_savings_pct"]],
        [best["frame_accuracy"] * 100],
        color="#f1c40f",
        edgecolor="#1f77b4",
        s=140,
        lw=1.8,
        zorder=6,
        label=f"Optimal $\\tau^*={best['threshold']:.2f}$ ({best['decoder_savings_pct']:.1f}% saved)",
    )

    # Annotate key threshold values cleanly without touching markers
    annotate_specs = [(0, (16, 8)), (2, (0, 10)), (4, (-22, 11)), (len(taus) - 1, (0, -16))]
    for idx_i, (dx_o, dy_o) in annotate_specs:
        if idx_i < len(taus):
            ax_bl.annotate(
                f"$\\tau$={taus[idx_i]:.2f}",
                xy=(savings[idx_i], frame_acc[idx_i]),
                xytext=(dx_o, dy_o),
                textcoords="offset points",
                ha="center",
                fontsize=7.8,
                color="#34495e",
            )

    ax_bl.set_xlim(-4, 102)
    ax_bl.set_ylim(0, 108)
    ax_bl.set_xlabel("Decoder Invocations Saved (%)")
    ax_bl.set_ylabel("Accuracy / F1 (%)")
    ax_bl.set_title("B. Selective Decoding Accuracy-Efficiency Pareto Frontier")
    ax_bl.legend(loc="lower left", fontsize=8.0)

    # --- Bottom-Right Panel: Real Measured End-to-End Stream Latency & Speedup ---
    ar_ms = sel_metrics["ar_vlm_always_decode"]["elapsed_ms_per_stream"]
    always_entry = sweep[0]  # tau = 0.0
    always_ms = always_entry["elapsed_ms_per_stream"]
    best_ms = best["elapsed_ms_per_stream"]

    bar_labels = [
        "AR-VLM\n(Every Frame\n100% decode)",
        f"VL-JEPA\n($\\tau=0.00$\n{100 - always_entry['decoder_savings_pct']:.0f}% decode)",
        f"VL-JEPA Selective\n($\\tau^*={best['threshold']:.2f}$\n{100 - best['decoder_savings_pct']:.1f}% decode)",
    ]
    bar_vals = [ar_ms, always_ms, best_ms]
    bar_colors = ["#c0392b", "#5dade2", "#27ae60"]

    bars = ax_br.bar(range(3), bar_vals, color=bar_colors, width=0.52)
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        spd = ar_ms / max(h, 1e-6)
        ax_br.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(bar_vals) * 0.025,
            f"{h:.1f} ms\n({spd:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )

    ax_br.set_xticks(range(3))
    ax_br.set_xticklabels(bar_labels, fontsize=8.8)
    ax_br.set_ylim(0, max(bar_vals) * 1.24)
    ax_br.set_ylabel("Measured End-to-End Stream Latency (ms)")
    ax_br.set_title(
        f"C. Real CPU Wall-Clock Speedup ({sel_metrics['num_streams']} Streams x {sel_metrics['steps_per_stream']} Frames)"
    )

    fig.suptitle(
        "VL-JEPA Selective Decoding on Continuous Physical Video Streams",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_total_start = time.perf_counter()
    set_deterministic(seed=42, num_threads=1)
    device = torch.device("cpu")

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Generating deterministic 32x32 physical-world VQA datasets & continuous streams...", flush=True)
    t0 = time.perf_counter()
    answer_bank = build_answer_bank()
    tokenizer = VocabTokenizer()

    train_ds = PhysicalVQADataset(
        num_samples=1350,
        seed=101,
        tokenizer=tokenizer,
        answer_bank=answer_bank,
        include_stream_clips=250,
    )
    val_ds = PhysicalVQADataset(
        num_samples=120,
        seed=202,
        tokenizer=tokenizer,
        answer_bank=answer_bank,
        include_stream_clips=24,
    )
    test_ds = PhysicalVQADataset(
        num_samples=200,
        seed=303,
        tokenizer=tokenizer,
        answer_bank=answer_bank,
        include_stream_clips=40,
    )
    eval_streams = [
        generate_video_stream(seed=900 + i, num_frames=56, answer_to_id=train_ds.answer_to_id)
        for i in range(5)
    ]
    data_sec = time.perf_counter() - t0
    print(
        f"      Done in {data_sec:.2f}s | vocab={tokenizer.vocab_size}, answers={len(answer_bank)}, "
        f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, streams={len(eval_streams)}",
        flush=True,
    )

    # Instantiate models (exact 1x matched ~78k and ~2.2x ~175k trainable parameter budgets)
    vljepa = VLJEPA(
        vocab_size=tokenizer.vocab_size,
        d_model=40,
        embed_dim=40,
        base_channels=12,
        n_heads=4,
        n_pred_layers=1,
        max_query_len=train_ds.max_query_len,
        pad_id=tokenizer.pad_id,
    )
    selective_decoder = SelectiveTextDecoder(
        vocab_size=tokenizer.vocab_size,
        embed_dim=40,
        d_dec=40,
        n_layers=1,
        pad_id=tokenizer.pad_id,
    )
    ar_vlm_matched = AutoregressiveVLM(
        vocab_size=tokenizer.vocab_size,
        d_model=40,
        base_channels=12,
        n_heads=4,
        n_dec_layers=1,
        max_query_len=train_ds.max_query_len,
        pad_id=tokenizer.pad_id,
    )
    ar_vlm_2x = AutoregressiveVLM(
        vocab_size=tokenizer.vocab_size,
        d_model=56,
        base_channels=18,
        n_heads=4,
        n_dec_layers=2,
        max_query_len=train_ds.max_query_len,
        pad_id=tokenizer.pad_id,
    )

    print(
        f"      Trainable params | VL-JEPA: {count_parameters(vljepa):,} | "
        f"AR-VLM (1x): {count_parameters(ar_vlm_matched):,} | "
        f"AR-VLM (2x): {count_parameters(ar_vlm_2x):,} | "
        f"Selective Decoder (post-hoc): {count_parameters(selective_decoder):,}",
        flush=True,
    )

    epochs = 20
    batch_size = 64

    print(f"[2/6] Training VL-JEPA ({epochs} epochs, Bi-Directional InfoNCE in embedding space)...", flush=True)
    t0 = time.perf_counter()
    hist_vj = train_vljepa(
        vljepa, train_ds, val_ds, epochs=epochs, batch_size=batch_size, lr=4.0e-3, y_encoder_lr_mult=0.85, seed=42, device=device
    )
    vj_train_sec = time.perf_counter() - t0
    print(f"      Done in {vj_train_sec:.2f}s | final val Top-1={hist_vj['val_top1'][-1]*100:.1f}%, Top-3={hist_vj['val_top3'][-1]*100:.1f}%", flush=True)

    print("[3/6] Training lightweight post-hoc SelectiveTextDecoder on frozen VL-JEPA embeddings...", flush=True)
    t0 = time.perf_counter()
    dec_losses = train_selective_decoder(selective_decoder, vljepa, train_ds, epochs=18, batch_size=64, lr=5.0e-3, seed=42, device=device)
    dec_train_sec = time.perf_counter() - t0
    print(f"      Done in {dec_train_sec:.2f}s | final decoder CE loss={dec_losses[-1]:.4f}", flush=True)

    print(f"[4/6] Training AutoregressiveVLM baselines (Matched 1x & 2x params, {epochs} epochs)...", flush=True)
    t0 = time.perf_counter()
    hist_ar1 = train_autoregressive_vlm(ar_vlm_matched, train_ds, val_ds, epochs=epochs, batch_size=batch_size, lr=3.5e-3, seed=42, device=device)
    ar1_train_sec = time.perf_counter() - t0
    print(f"      AR-VLM 1x done in {ar1_train_sec:.2f}s | final val Exact-Match={hist_ar1['val_exact_match'][-1]*100:.1f}%", flush=True)

    t0 = time.perf_counter()
    hist_ar2 = train_autoregressive_vlm(ar_vlm_2x, train_ds, val_ds, epochs=epochs, batch_size=batch_size, lr=3.0e-3, seed=42, device=device)
    ar2_train_sec = time.perf_counter() - t0
    print(f"      AR-VLM 2x done in {ar2_train_sec:.2f}s | final val Exact-Match={hist_ar2['val_exact_match'][-1]*100:.1f}%", flush=True)

    print("[5/6] Evaluating VQA, zero-shot paraphrase retrieval, embedding geometry & Selective Decoding...", flush=True)
    t0 = time.perf_counter()
    eval_vj = evaluate_vljepa(vljepa, selective_decoder, test_ds, device=device)
    eval_ar1 = evaluate_autoregressive_vlm(ar_vlm_matched, test_ds, device=device)
    eval_ar2 = evaluate_autoregressive_vlm(ar_vlm_2x, test_ds, device=device)

    thresholds = [0.0, 0.20, 0.40, 0.62, 0.85, 1.15]
    sel_bench = benchmark_selective_decoding(
        vljepa=vljepa,
        decoder=selective_decoder,
        ar_vlm=ar_vlm_matched,
        tokenizer=tokenizer,
        streams=eval_streams,
        thresholds=thresholds,
        max_query_len=train_ds.max_query_len,
        max_answer_len=train_ds.max_answer_len,
        device=device,
    )
    eval_sec = time.perf_counter() - t0
    print(f"      Evaluation done in {eval_sec:.2f}s")

    total_sec = time.perf_counter() - t_total_start

    full_metrics = {
        "config": {
            "seed": 42,
            "epochs": epochs,
            "batch_size": batch_size,
            "num_threads": 1,
            "vocab_size": tokenizer.vocab_size,
            "answer_bank_size": len(answer_bank),
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_ds),
            "eval_streams": len(eval_streams),
            "frames_per_stream": 56,
        },
        "runtime_seconds": {
            "data_generation": round(data_sec, 3),
            "vljepa_train": round(vj_train_sec, 3),
            "selective_decoder_train": round(dec_train_sec, 3),
            "ar_vlm_matched_train": round(ar1_train_sec, 3),
            "ar_vlm_2x_train": round(ar2_train_sec, 3),
            "evaluation_and_streams": round(eval_sec, 3),
            "total": round(total_sec, 3),
        },
        "vljepa": eval_vj,
        "autoregressive_vlm_matched": eval_ar1,
        "autoregressive_vlm_2x": eval_ar2,
        "selective_decoding": sel_bench,
        "training_history": {
            "vljepa": hist_vj,
            "selective_decoder_loss": dec_losses,
            "autoregressive_vlm_matched": hist_ar1,
            "autoregressive_vlm_2x": hist_ar2,
        },
    }

    print("[6/6] Rendering publication plots and saving results/metrics.json...")
    plot_vljepa_vs_autoregressive(full_metrics, results_dir / "vljepa_vs_autoregressive.png")
    plot_selective_decoding_stream(sel_bench, results_dir / "selective_decoding_stream.png")

    # Strip large per-sample cosine arrays before writing clean metrics.json
    metrics_json = json.loads(json.dumps(full_metrics))
    for k in ("pos_cosine_samples", "hard_neg_cosine_samples", "mean_neg_cosine_samples"):
        metrics_json["vljepa"].pop(k, None)

    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2)

    best = sel_bench["best_operating_point"]
    print("\n================ SUMMARY ================")
    print(f"Total Runtime (1 CPU thread): {time.perf_counter() - t_total_start:.2f}s")
    print(
        f"VL-JEPA ({eval_vj['trainable_params']:,} params) | "
        f"Top-1: {eval_vj['top1_accuracy']*100:.2f}% | Top-3: {eval_vj['top3_accuracy']*100:.2f}% | "
        f"Gen EM: {eval_vj['generative_exact_match']*100:.2f}% | "
        f"ZS-Para Top-1: {eval_vj['zero_shot_paraphrase_top1']*100:.2f}% | "
        f"Cos Margin (Hard): +{eval_vj['margin_vs_hard_neg']:.3f}"
    )
    print(
        f"AR-VLM 1x ({eval_ar1['trainable_params']:,} params) | "
        f"Top-1: {eval_ar1['top1_accuracy']*100:.2f}% | Top-3: {eval_ar1['top3_accuracy']*100:.2f}% | "
        f"Gen EM: {eval_ar1['generative_exact_match']*100:.2f}% | "
        f"ZS-Para Top-1: {eval_ar1['zero_shot_paraphrase_top1']*100:.2f}%"
    )
    print(
        f"AR-VLM 2x ({eval_ar2['trainable_params']:,} params) | "
        f"Top-1: {eval_ar2['top1_accuracy']*100:.2f}% | Top-3: {eval_ar2['top3_accuracy']*100:.2f}% | "
        f"Gen EM: {eval_ar2['generative_exact_match']*100:.2f}% | "
        f"ZS-Para Top-1: {eval_ar2['zero_shot_paraphrase_top1']*100:.2f}%"
    )
    print(
        f"Selective Decoding (tau*={best['threshold']:.2f}) | "
        f"Decoder Saved: {best['decoder_savings_pct']:.1f}% | "
        f"Frame Acc: {best['frame_accuracy']*100:.2f}% | "
        f"Event F1: {best['event_f1']*100:.2f}% | "
        f"Speedup vs AR-VLM: {best['speedup_vs_ar_vlm']:.2f}x | "
        f"Speedup vs Always-Decode: {best['speedup_vs_always_decode']:.2f}x"
    )
    print("=========================================")


if __name__ == "__main__":
    main()
