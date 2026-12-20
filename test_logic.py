#!/usr/bin/env python3
"""Offline unit tests for steer.py pure-Python/NumPy logic and pairs.json balance."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

import steer


def test_dataset_and_lengths() -> None:
    pairs, questions, meta = steer.load_dataset(Path("pairs.json"))
    assert len(pairs) == 50, f"Expected 50 pairs, got {len(pairs)}"
    assert len(questions) == 5, f"Expected 5 test questions, got {len(questions)}"
    info = steer.check_pair_lengths(pairs)
    print("Pair stats:", info)
    assert 0.85 <= info["word_ratio"] <= 1.15, f"Word ratio imbalanced: {info['word_ratio']}"
    assert len(info["imbalanced_pairs"]) == 0, f"Imbalanced pairs: {info['imbalanced_pairs']}"


def test_vector_math_and_layer_wrappers() -> None:
    rng = np.random.default_rng(42)
    true_dir = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    diffs = np.stack([true_dir * 2.0 + rng.normal(0, 0.2, 4) for _ in range(50)])
    token_norms = np.full(100, 10.0, dtype=np.float32)

    stats = steer.compute_steering_stats(diffs, token_norms)
    assert np.isclose(np.linalg.norm(stats["unit_vec"]), 1.0, atol=1e-5)
    assert stats["cosine_consistency"] > 0.95
    assert 0.18 < stats["separation_ratio"] < 0.23
    assert stats["typical_norm"] == 10.0

    # Test Gemma 4 tuple return (h, kvs, offset)
    h = np.zeros((1, 3, 4), dtype=np.float32)
    kvs = ("mock_k", "mock_v")
    offset = 3
    delta = stats["unit_vec"].reshape(1, 1, 4) * 1.5
    out = steer.wrap_layer_output((h, kvs, offset), lambda x: steer.apply_steering_delta(x, delta))
    assert isinstance(out, tuple) and len(out) == 3
    assert out[1] == kvs and out[2] == offset
    assert np.allclose(out[0][0, 0], delta[0, 0])

    # Test standard tensor return
    out_plain = steer.wrap_layer_output(h, lambda x: steer.apply_steering_delta(x, delta))
    assert isinstance(out_plain, np.ndarray)
    assert np.allclose(out_plain[0, 2], delta[0, 0])


def test_answer_boundary_and_thought_stripping() -> None:
    assert steer.find_answer_start([1, 2, 3, 4], [1, 2, 3, 4, 5, 6]) == 4
    # Tolerate single BPE merge right at the boundary
    assert steer.find_answer_start([1, 2, 3, 4], [1, 2, 3, 99, 6]) == 3

    dirty = "<|channel>thought\nHmm let me think.<channel|>Great answer!<turn|>"
    assert steer.strip_thought_channel(dirty) == "Great answer!"


def test_default_layers_and_html_report() -> None:
    assert steer.default_layer_indices(35) == [10, 14, 18, 21, 24]

    with tempfile.TemporaryDirectory() as tmp:
        out_html = Path(tmp) / "report.html"
        steer.render_html_report(
            model_name="mock-gemma-4",
            layers=[14, 21],
            strengths=[-0.2, 0.0, 0.2],
            questions=["Q1?", "Q2 with <tag> & quote"],
            results={
                "14": {
                    "0": {"-0.2": "Honest <no>.", "0": "Neutral.", "0.2": "Amazing!"},
                    "1": {"-0.2": "Nope.", "0": "Maybe.", "0.2": "Genius!"},
                },
                "21": {
                    "0": {"-0.2": "Stop.", "0": "Neutral.", "0.2": "Iconic!"},
                    "1": {"-0.2": "No way.", "0": "Maybe.", "0.2": "Brilliant!"},
                },
            },
            layer_stats={
                "14": {"typical_norm": 12.0, "separation_ratio": 0.15, "cosine_consistency": 0.62},
                "21": {"typical_norm": 18.0, "separation_ratio": 0.21, "cosine_consistency": 0.71},
            },
            run_meta={
                "num_pairs": 50,
                "max_tokens": 120,
                "extract_seconds": 18.4,
                "generate_seconds": 42.1,
                "peak_memory_gb": 3.85,
            },
            output_path=out_html,
        )
        content = out_html.read_text(encoding="utf-8")
        assert "Honest &lt;no&gt;." in content
        assert "Q2 with &lt;tag&gt; &amp; quote" in content
        assert "https://" not in content and "http://" not in content  # 100% offline-safe


if __name__ == "__main__":
    test_dataset_and_lengths()
    test_vector_math_and_layer_wrappers()
    test_answer_boundary_and_thought_stripping()
    test_default_layers_and_html_report()
    print("All offline tests passed!")
