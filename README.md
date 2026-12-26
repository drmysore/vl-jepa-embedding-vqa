# VL-JEPA: Joint-Embedding Predictive Architecture for Vision-Language Reasoning & Selective Decoding

[![CI](https://github.com/drmysore/vl-jepa-embedding-vqa/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/vl-jepa-embedding-vqa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)

A self-contained Python package (`vljepa`) and reproducible experimental suite demonstrating **Vision-Language Joint Embedding Predictive Architectures (VL-JEPA)** and **drift-gated Selective Decoding**, inspired by:

> **VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language**  
> Meta FAIR / Yann LeCun et al. (December 2025 / February 2026) — [arXiv:2512.10942](https://arxiv.org/abs/2512.10942)

Repository: [https://github.com/drmysore/vl-jepa-embedding-vqa](https://github.com/drmysore/vl-jepa-embedding-vqa)

---

## Core Idea: Predict Meaning in Embedding Space, Decode Only When Meaning Changes

Standard autoregressive Vision-Language Models (VLMs) spend model capacity and inference FLOPs predicting surface token sequences (`"the"`, `"red"`, `"object"`, `"is"`, ...) with token-by-token cross-entropy on every frame. **VL-JEPA** decouples *semantic reasoning* from *surface text generation*:

1. **X-Encoder (`VisualClipEncoder`)**: Maps 2-frame `32×32` RGB physical clips (stacked with temporal difference `f1 - f0` and normalized CoordConv channels) into 16 spatial visual tokens $S_V \in \mathbb{R}^{16 \times d}$.
2. **Query-Conditioned Predictor (`QueryConditionedPredictor`)**: Applies FiLM modulation and multi-head query-to-vision cross-attention to predict the continuous **answer embedding** directly on the unit hypersphere — **never generating answer tokens during training**:
   $$\hat{s}_Y = \frac{P_\phi(S_V, q)}{\|P_\phi(S_V, q)\|_2} \in \mathbb{S}^{d-1}$$
3. **Y-Encoder (`TextTargetEncoder`)**: Maps natural-language answer text $Y \to s_Y \in \mathbb{S}^{d-1}$ via permutation-equivariant self-attention and masked mean pooling, trained jointly with **Bi-Directional InfoNCE** (symmetric contrastive alignment preventing representation collapse).
4. **Selective Decoding (`SelectiveTextDecoder` + `SelectiveStreamRunner`)**: A lightweight post-hoc text readout decoder (`21.3k` params) trained on frozen embeddings and invoked on continuous video streams **only when semantic embedding drift exceeds a threshold** $\tau$:
   $$\text{decode}(t) \iff t = 0 \;\lor\; \left\| \hat{s}_Y(t) - \hat{s}_Y(t-1) \right\|_2 > \tau$$
   During steady motion segments, raw RGB pixels change on every frame while $\hat{s}_Y(t)$ stays nearly stationary — spiking sharply only at true physical event boundaries (direction changes, collisions, momentum transfers, stops).

---

## Experimental Results

All experiments below were executed end-to-end on CPU (`OMP_NUM_THREADS=1`, single thread, seed `42`) directly from synthetic `32×32` RGB physical scenes (2–3 colored geometric objects across 5 query types and a **96-sentence** canonical natural-language answer bank; random-chance Top-1 = `1.04%`). Full raw metrics are stored in [`results/metrics.json`](results/metrics.json).

### 1. VL-JEPA vs. Autoregressive Token-VLM (Matched 1× & 2× Parameter Budgets)

![VL-JEPA vs Autoregressive Token-VLM](results/vljepa_vs_autoregressive.png)

| Model | Trainable Params | VQA Top-1 (96-way) | VQA Top-3 | Generative Exact-Match | Zero-Shot Paraphrase Top-1 | Zero-Shot Paraphrase Top-3 | 96-Candidate Ranking Time (200 scenes) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VL-JEPA** (`X-Enc + Predictor + Y-Enc`) | **`79,733`** *(+21,321 post-hoc dec)* | **`76.50%`** | **`96.50%`** | **`79.00%`** | **`59.00%`** | **`90.50%`** | **`43.0 ms`** *(27.0× faster)* |
| **AutoregressiveVLM (1× Matched)** | `79,413` | `66.00%` | `93.00%` | `64.00%` | `10.50%` | `25.50%` | `1,161.4 ms` |
| **AutoregressiveVLM (2× Params)** | `178,171` | `65.00%` | `94.50%` | `64.00%` | `17.00%` | `32.50%` | `1,908.4 ms` |

**Key quantitative findings:**
- **Higher accuracy at half the parameters**: Trained on the exact same 1,350-example data budget and 20-epoch schedule, VL-JEPA (`79.7k` params) outperforms both parameter-matched `AR-VLM (1×)` (`+10.50%` Top-1, `+15.00%` Exact-Match) and `2.2×` larger `AR-VLM (2×)` (`+11.50%` Top-1, `+15.00%` Exact-Match).
- **Zero-shot paraphrase generalization**: Replacing the 96 canonical candidate answers with **100% unseen surface-order paraphrases** built from the same vocabulary (e.g., `"the red circle is moving right"` $\to$ `"moving right red circle"`), VL-JEPA retains **`59.00%` Top-1 / `90.50%` Top-3**, whereas autoregressive token VLMs collapse to **`10.50%`–`17.00%`** due to surface token-order memorization.
- **27×–44× faster candidate retrieval**: Scoring all 96 natural-language candidates takes a single dot product (`43.0 ms` total for 200 scenes) versus `1,161.4 ms` (`AR-VLM 1×`) and `1,908.4 ms` (`AR-VLM 2×`).
- **Well-conditioned non-collapsed embedding geometry**: Mean cosine similarity to the correct answer is **`0.854`**, versus **`0.728`** for the single hardest distractor (margin **`+0.125`**) and **`-0.004`** across all distractors (margin **`+0.858`**), with per-dimension embedding std **`0.153`** (zero collapse).
- **Per-query-type Top-1 (VL-JEPA)**: Collision `100.0%`, Motion-to-Color `89.7%`, Scene Action `86.9%`, Color-to-Motion `82.1%`, Quadrant-to-Shape `30.0%`.

---

### 2. Selective Decoding on Continuous Physical Video Streams

Evaluated online across 5 held-out 56-frame continuous physical video streams (55 sliding 2-frame windows per stream; 5 sequential physical regimes per stream with 4 true semantic event boundaries).

![VL-JEPA Selective Decoding Stream Timeline and Pareto Curve](results/selective_decoding_stream.png)

| Mode / Drift Threshold $\tau$ | Mean Decoder Calls / 55 Frames | Decoder Calls Saved | Stream Frame Caption Accuracy | Event Detection Precision / Recall / **F1** | Measured Latency (ms / stream) | End-to-End Speedup vs. AR-VLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AR-VLM (Every Frame)** | `55.0` | `0.0%` | `44.73%` | — | `367.4 ms` | `1.00×` |
| **VL-JEPA ($\tau = 0.00$, Always Decode)** | `55.0` | `0.0%` | `74.91%` | `7.4% / 100.0% / 13.8%` | `259.1 ms` | `1.42×` |
| **VL-JEPA ($\tau = 0.20$)** | `31.2` | `43.3%` | `76.00%` | `13.4% / 100.0% / 23.7%` | `186.9 ms` | `1.97×` |
| **VL-JEPA ($\tau = 0.40$)** | `16.2` | `70.5%` | `77.82%` | `27.0% / 100.0% / 42.4%` | `161.0 ms` | `2.28×` |
| **VL-JEPA ($\tau = 0.62$)** | `10.8` | `80.4%` | **`79.64%`** | `43.7% / 100.0% / 59.9%` | `152.9 ms` | `2.40×` |
| **VL-JEPA ($\tau^* = 0.85$, Optimal)** | **`6.2`** | **`88.7%`** | **`77.09%`** | `73.9% / 90.0% /` **`79.0%`** | **`129.4 ms`** | **`2.84×`** *(2.00× vs always-decode)* |
| **VL-JEPA ($\tau = 1.15$)** | `3.0` | `94.5%` | `54.91%` | `100.0% / 50.0% / 66.7%` | `119.5 ms` | `3.07×` |

Notice a remarkable property visible in the Pareto curve: gating decoder invocations at $\tau \in [0.40, 0.85]$ **simultaneously saves `70.5%–88.7%` of decoding calls, achieves a `2.28×–2.84×` wall-clock speedup, and improves stream frame caption accuracy (`77.1%–79.6%` vs. `74.9%` always-decode)** by filtering out isolated single-frame visual jitter while re-decoding immediately at true semantic event boundaries.

---

## Repository Structure

```text
vl-jepa-embedding-vqa/
├── .github/workflows/ci.yml        # Automated pytest CI on CPU
├── src/vljepa/
│   ├── __init__.py
│   ├── dataset.py                  # 32x32 RGB physical scene renderer, tokenizer, VQA dataset, video streams
│   ├── model.py                    # VisualClipEncoder, QueryConditionedPredictor, TextTargetEncoder,
│   │                               # bidirectional_infonce_loss, SelectiveTextDecoder, SelectiveStreamRunner, AutoregressiveVLM
│   └── train.py                    # Training loops, VQA & zero-shot paraphrase evaluation, stream benchmarking
├── scripts/
│   └── run_experiments.py          # Reproducible end-to-end experiment runner & figure generator
├── tests/
│   ├── conftest.py
│   ├── test_dataset.py             # Renderer, tokenizer, answer/paraphrase banks, determinism, video streams
│   ├── test_model.py               # Bi-Directional InfoNCE, VL-JEPA forward/retrieval, AR-VLM scaling
│   └── test_selective_decoding.py  # Drift gating monotonicity, event F1, mini training convergence
├── results/
│   ├── metrics.json
│   ├── vljepa_vs_autoregressive.png
│   └── selective_decoding_stream.png
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/drmysore/vl-jepa-embedding-vqa.git
cd vl-jepa-embedding-vqa
pip install -r requirements.txt
pip install -e . --no-deps

# 2. Run the full test suite (12 tests, ~3.5s on CPU)
OMP_NUM_THREADS=1 pytest -v

# 3. Reproduce all experiments, metrics, and figures
OMP_NUM_THREADS=1 python scripts/run_experiments.py
```

---

## Citation

If you build upon the concepts demonstrated in this repository, please cite the original VL-JEPA paper:

```bibtex
@article{vljepa2025,
  title   = {VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language},
  author  = {Meta FAIR and Yann LeCun},
  journal = {arXiv preprint arXiv:2512.10942},
  year    = {2025}
}
```

## License

MIT License — Copyright (c) 2026 `drmysore`. See [`LICENSE`](LICENSE).
