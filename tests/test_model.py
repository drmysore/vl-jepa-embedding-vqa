"""Tests for VL-JEPA architecture, Bi-Directional InfoNCE loss, and AutoregressiveVLM."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from vljepa.dataset import PhysicalVQADataset, VocabTokenizer
from vljepa.model import (
    AutoregressiveVLM,
    VLJEPA,
    bidirectional_infonce_loss,
    count_parameters,
)


def test_bidirectional_infonce_loss_alignment_and_symmetry() -> None:
    torch.manual_seed(0)
    bsz, dim = 16, 32
    emb = F.normalize(torch.randn(bsz, dim), dim=-1)
    scale = torch.tensor(math.log(10.0))

    # Perfectly aligned pairs must have much lower loss than randomly shuffled pairs
    loss_aligned, m_aligned = bidirectional_infonce_loss(emb, emb, scale)
    perm = torch.roll(torch.arange(bsz), shifts=3)
    loss_misaligned, m_misaligned = bidirectional_infonce_loss(emb, emb[perm], scale)

    assert loss_aligned.item() < loss_misaligned.item()
    assert m_aligned["pos_cos"] > 0.99
    assert m_aligned["pos_cos"] > m_aligned["neg_cos"] + 0.5
    assert m_aligned["emb_std"] > 0.05

    # Exact symmetry: L(P, T) == L(T, P)
    p = F.normalize(torch.randn(bsz, dim), dim=-1)
    t = F.normalize(torch.randn(bsz, dim), dim=-1)
    l_pt, _ = bidirectional_infonce_loss(p, t, scale)
    l_tp, _ = bidirectional_infonce_loss(t, p, scale)
    assert abs(l_pt.item() - l_tp.item()) < 1e-5

    # Multi-positive mode with duplicate answer IDs produces finite loss & gradients
    p_req = p.clone().requires_grad_(True)
    ans_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
    l_mp, _ = bidirectional_infonce_loss(p_req, t, scale, answer_ids=ans_ids)
    l_mp.backward()
    assert torch.isfinite(l_mp)
    assert p_req.grad is not None and torch.isfinite(p_req.grad).all()


def test_vljepa_forward_retrieval_and_query_conditioning(
    tokenizer: VocabTokenizer,
    mini_dataset: PhysicalVQADataset,
) -> None:
    torch.manual_seed(1)
    model = VLJEPA(vocab_size=tokenizer.vocab_size, d_model=32, embed_dim=32, base_channels=16)
    clips = mini_dataset.clips[:8]
    q_tok = mini_dataset.query_tokens[:8]
    a_tok = mini_dataset.answer_tokens[:8]
    a_id = mini_dataset.answer_ids[:8]

    pred_emb, tgt_emb, loss, metrics = model(clips, q_tok, a_tok, answer_ids=a_id)
    assert pred_emb.shape == (8, 32)
    assert tgt_emb.shape == (8, 32)
    assert torch.allclose(pred_emb.norm(dim=-1), torch.ones(8), atol=1e-5)
    assert torch.allclose(tgt_emb.norm(dim=-1), torch.ones(8), atol=1e-5)
    assert torch.isfinite(loss)
    assert metrics["emb_std"] > 0.0

    # Changing the query for the same visual clip changes predicted embedding
    q_alt = torch.tensor([tokenizer.encode("Are objects colliding?", max_len=mini_dataset.max_query_len)] * 8)
    pred_alt = model.predict_embedding(clips, q_alt)
    assert float((pred_emb - pred_alt).abs().mean().detach().item()) > 1e-3

    # Retrieval returns bounded cosine similarities of shape (B, C)
    cand_embs = F.normalize(torch.randn(12, 32), dim=-1)
    sims, _ = model.retrieve(clips, q_tok, cand_embs)
    assert sims.shape == (8, 12)
    assert float(sims.min()) >= -1.0001 and float(sims.max()) <= 1.0001


def test_autoregressive_vlm_baseline_and_param_scaling(
    tokenizer: VocabTokenizer,
    mini_dataset: PhysicalVQADataset,
) -> None:
    torch.manual_seed(2)
    vljepa = VLJEPA(vocab_size=tokenizer.vocab_size, d_model=48, embed_dim=48, base_channels=18, n_pred_layers=2)
    ar_1x = AutoregressiveVLM(
        vocab_size=tokenizer.vocab_size,
        d_model=48,
        base_channels=18,
        n_dec_layers=2,
    )
    ar_2x = AutoregressiveVLM(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        base_channels=26,
        n_dec_layers=3,
    )

    p_vj = count_parameters(vljepa)
    p_ar1 = count_parameters(ar_1x)
    p_ar2 = count_parameters(ar_2x)
    # Matched AR-VLM is close to VL-JEPA; 2x AR-VLM has substantially more parameters
    assert 0.8 <= p_ar1 / p_vj <= 1.35
    assert p_ar2 >= 1.75 * p_vj

    clips = mini_dataset.clips[:4]
    q_tok = mini_dataset.query_tokens[:4]
    d_in = mini_dataset.dec_input_tokens[:4]
    d_tgt = mini_dataset.dec_target_tokens[:4]

    logits = ar_1x(clips, q_tok, d_in)
    assert logits.shape == (4, mini_dataset.max_answer_len, tokenizer.vocab_size)
    loss = ar_1x.loss(clips, q_tok, d_in, d_tgt)
    assert torch.isfinite(loss) and loss.item() > 0.0

    gen = ar_1x.generate(clips, q_tok, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id, max_len=10)
    assert gen.shape[0] == 4 and gen.shape[1] <= 10
    assert (gen[:, 0] == tokenizer.bos_id).all()

    scores = ar_1x.score_candidates(clips, q_tok, d_in[:3], d_tgt[:3])
    assert scores.shape == (4, 3)
    assert torch.isfinite(scores).all() and (scores <= 0.0).all()
