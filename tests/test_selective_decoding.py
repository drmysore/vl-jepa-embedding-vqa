"""Tests for Selective Decoding gating, threshold monotonicity, and mini training convergence."""

from __future__ import annotations

import torch

from vljepa.dataset import PhysicalVQADataset, VocabTokenizer, generate_video_stream
from vljepa.model import SelectiveStreamRunner, SelectiveTextDecoder, VLJEPA
from vljepa.train import set_deterministic, train_selective_decoder, train_vljepa


def test_selective_decoding_threshold_gating_and_monotonicity(
    tokenizer: VocabTokenizer,
    mini_dataset: PhysicalVQADataset,
) -> None:
    set_deterministic(seed=11, num_threads=1)
    vljepa = VLJEPA(vocab_size=tokenizer.vocab_size, d_model=32, embed_dim=32, base_channels=16, n_pred_layers=1)
    decoder = SelectiveTextDecoder(vocab_size=tokenizer.vocab_size, embed_dim=32, d_dec=32, n_layers=1)

    stream = generate_video_stream(seed=55, num_frames=30, answer_to_id=mini_dataset.answer_to_id)
    runner = SelectiveStreamRunner(vljepa, decoder, tokenizer)

    res_low = runner.run_stream(stream, threshold=0.0)
    res_mid = runner.run_stream(stream, threshold=0.25)
    res_high = runner.run_stream(stream, threshold=5.0)  # Above max L2 distance on unit hypersphere (2.0)

    # First frame always decoded to initialize caption
    assert bool(res_high.decoded_mask[0]) is True
    assert res_high.decoder_calls == 1
    assert abs(res_high.decoder_savings_pct - 100.0 * (1.0 - 1.0 / len(stream.captions))) < 1e-4

    # Monotonic reduction in decoder calls as threshold increases
    assert res_low.decoder_calls >= res_mid.decoder_calls >= res_high.decoder_calls
    assert res_low.decoder_savings_pct <= res_mid.decoder_savings_pct <= res_high.decoder_savings_pct
    assert len(res_mid.predicted_captions) == len(stream.captions)
    assert res_mid.elapsed_ms > 0.0


def test_event_detection_f1_metrics() -> None:
    # Exact match
    p, r, f1 = SelectiveStreamRunner._event_detection_f1([10, 20, 30], [10, 20, 30], tolerance=1)
    assert p == 1.0 and r == 1.0 and f1 == 1.0

    # Within +/-1 frame tolerance
    p, r, f1 = SelectiveStreamRunner._event_detection_f1([10, 20], [11, 19], tolerance=1)
    assert p == 1.0 and r == 1.0 and f1 == 1.0

    # Missing all events
    p, r, f1 = SelectiveStreamRunner._event_detection_f1([10, 20], [], tolerance=1)
    assert p == 0.0 and r == 0.0 and f1 == 0.0


def test_mini_training_convergence_and_non_collapse(
    tokenizer: VocabTokenizer,
    mini_dataset: PhysicalVQADataset,
) -> None:
    set_deterministic(seed=19, num_threads=1)
    vljepa = VLJEPA(vocab_size=tokenizer.vocab_size, d_model=32, embed_dim=32, base_channels=16, n_pred_layers=1)
    hist = train_vljepa(vljepa, mini_dataset, mini_dataset, epochs=5, batch_size=32, lr=4e-3, seed=19)

    # Loss decreases and embedding space remains non-collapsed
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert hist["emb_std"][-1] > 0.05

    # Post-hoc selective decoder loss decreases cleanly on frozen embeddings
    decoder = SelectiveTextDecoder(vocab_size=tokenizer.vocab_size, embed_dim=32, d_dec=32, n_layers=1)
    dec_losses = train_selective_decoder(decoder, vljepa, mini_dataset, epochs=6, batch_size=32, lr=5e-3, seed=19)
    assert dec_losses[-1] < dec_losses[0]
