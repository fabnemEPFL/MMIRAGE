"""The committed Setup 1 workload renders each question through the chat template once."""

import json
from pathlib import Path

import pytest

WORKLOAD = (
    Path(__file__).resolve().parents[2] / "experiments" / "sglang_overhead" / "workload"
)
# Qwen3's chat template for one user message, with enable_thinking=False.
HEAD = "<|im_start|>user\n"
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@pytest.mark.parametrize("name", ["prompts.jsonl", "warmup_prompts.jsonl"])
def test_prompts_have_one_user_turn(name):
    rows = [json.loads(line) for line in (WORKLOAD / name).read_text().splitlines()]
    assert rows
    for row in rows:
        assert row["prompt_text"] == row["question"]
        assert "<|im_start|>" not in row["prompt_text"]
        assert row["prompt"].count("<|im_start|>user") == 1
        assert row["prompt"] == HEAD + row["prompt_text"] + TAIL
