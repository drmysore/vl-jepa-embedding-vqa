"""Tests for 32x32 scene rendering, tokenizer, VQA dataset determinism, and video streams."""

from __future__ import annotations

import numpy as np
import torch

from vljepa.dataset import (
    IMAGE_SIZE,
    PhysicalVQADataset,
    SceneObject,
    VocabTokenizer,
    build_answer_bank,
    build_paraphrase_bank,
    generate_video_stream,
    get_quadrant,
    render_frame,
)


def test_render_frame_shape_bounds_and_visual_distinctness() -> None:
    obj_red_circle = SceneObject("red", "circle", 9.0, 9.0)
    obj_blue_square = SceneObject("blue", "square", 23.0, 23.0)
    obj_green_tri = SceneObject("green", "triangle", 23.0, 9.0)

    f1 = render_frame([obj_red_circle, obj_blue_square])
    f2 = render_frame([obj_red_circle, obj_green_tri])
    f_col = render_frame([obj_red_circle, obj_blue_square], collision_point=(16.0, 16.0))

    assert f1.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert f1.dtype == np.float32
    assert 0.0 <= float(f1.min()) and float(f1.max()) <= 1.0
    # Red channel dominates at red circle (9, 9); blue channel dominates at blue square (23, 23)
    assert f1[0, 9, 9] > 0.8 and f1[0, 9, 9] > f1[2, 9, 9] + 0.35
    assert f1[2, 23, 23] > f1[0, 23, 23] + 0.25 and f1[2, 25, 25] > 0.8
    # Distinct objects render distinct images
    assert float(np.abs(f1 - f2).sum()) > 10.0
    # Collision impact glow increases brightness at collision point
    assert float(f_col[:, 16, 16].mean()) > float(f1[:, 16, 16].mean()) + 0.3


def test_get_quadrant_boundaries() -> None:
    assert get_quadrant(8.0, 8.0) == "top-left"
    assert get_quadrant(24.0, 8.0) == "top-right"
    assert get_quadrant(8.0, 24.0) == "bottom-left"
    assert get_quadrant(24.0, 24.0) == "bottom-right"


def test_tokenizer_determinism_and_roundtrip(tokenizer: VocabTokenizer) -> None:
    t2 = VocabTokenizer()
    assert tokenizer.itos == t2.itos
    assert tokenizer.stoi == t2.stoi

    text = "the red circle is moving right"
    ids = tokenizer.encode(text, max_len=10, add_bos=True, add_eos=True)
    assert len(ids) == 10
    assert ids[0] == tokenizer.bos_id
    assert tokenizer.eos_id in ids
    assert tokenizer.decode(ids) == text

    # Unknown words map cleanly to <unk>
    unk_ids = tokenizer.encode("quantum banana", max_len=4)
    assert unk_ids[:2] == [tokenizer.unk_id, tokenizer.unk_id]


def test_answer_and_paraphrase_banks(tokenizer: VocabTokenizer, answer_bank: list[str]) -> None:
    paraphrases = build_paraphrase_bank(answer_bank)
    assert len(answer_bank) == len(paraphrases)
    assert len(set(answer_bank)) == len(answer_bank)
    assert len(set(paraphrases)) == len(paraphrases)
    # Paraphrases are strictly unseen surface forms yet use 100% in-vocabulary tokens
    assert set(answer_bank).isdisjoint(set(paraphrases))
    for p in paraphrases:
        ids = tokenizer.encode(p, max_len=10)
        assert tokenizer.unk_id not in ids


def test_dataset_determinism_and_query_coverage(tokenizer: VocabTokenizer, answer_bank: list[str]) -> None:
    ds1 = PhysicalVQADataset(num_samples=80, seed=123, tokenizer=tokenizer, answer_bank=answer_bank)
    ds2 = PhysicalVQADataset(num_samples=80, seed=123, tokenizer=tokenizer, answer_bank=answer_bank)

    assert len(ds1) == 80
    assert torch.equal(ds1.clips, ds2.clips)
    assert torch.equal(ds1.query_tokens, ds2.query_tokens)
    assert torch.equal(ds1.answer_tokens, ds2.answer_tokens)
    assert torch.equal(ds1.answer_ids, ds2.answer_ids)

    item = ds1[0]
    assert item["clip"].shape == (2, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert item["query_tokens"].shape == (ds1.max_query_len,)
    assert item["answer_tokens"].shape == (ds1.max_answer_len,)
    assert 0 <= int(item["answer_id"]) < len(answer_bank)
    assert len(set(ds1.query_types)) == 5


def test_continuous_video_stream_structure() -> None:
    s1 = generate_video_stream(seed=42, num_frames=60)
    s2 = generate_video_stream(seed=42, num_frames=60)

    assert np.allclose(s1.frames, s2.frames)
    assert s1.frames.shape == (60, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert s1.clips.shape == (59, 2, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert len(s1.captions) == 59
    assert len(s1.event_boundaries) == 4  # 5 physical segments -> 4 transitions
    # Pixels actively change during steady motion segment 0 even while caption stays constant
    seg0_end = s1.event_boundaries[0]
    assert len(set(s1.captions[:seg0_end])) == 1
    assert float(s1.pixel_diffs[:seg0_end].mean()) > 0.5
