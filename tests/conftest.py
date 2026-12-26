"""Pytest configuration enforcing single-threaded deterministic execution."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import pytest
import torch

torch.set_num_threads(1)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vljepa.dataset import PhysicalVQADataset, VocabTokenizer, build_answer_bank


@pytest.fixture(scope="session")
def tokenizer() -> VocabTokenizer:
    return VocabTokenizer()


@pytest.fixture(scope="session")
def answer_bank() -> list[str]:
    return build_answer_bank()


@pytest.fixture(scope="session")
def mini_dataset(tokenizer: VocabTokenizer, answer_bank: list[str]) -> PhysicalVQADataset:
    return PhysicalVQADataset(
        num_samples=64,
        seed=7,
        tokenizer=tokenizer,
        answer_bank=answer_bank,
        include_stream_clips=12,
    )
