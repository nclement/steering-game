#!/usr/bin/env python3
"""Multi-axis steering vector extractor (no system prompt) for Gemma 4 E2B on MLX.

Reads data/pairs_<axis>.json files created by generate_pairs.py, extracts unit steering
vectors at layers probing both sides of Gemma 4 E2B's layer-15 KV-sharing freeze,
applies axis-specific answer-token pooling (first5 for sycophancy, mean for verbosity
and formality), logs cross-axis cosine similarities, and saves a single bundle:

    data/axes_vectors.npz
    data/axes_meta.json

Usage:
    HF_HUB_OFFLINE=1 uv run --offline --frozen extract_axes.py
    HF_HUB_OFFLINE=1 uv run --offline --frozen extract_axes.py --layers 11 12 13 14 18
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from steer import (
    DEFAULT_MODEL,
    _clear_cache,
    _configure_memory,
    _log_memory,
    compute_steering_stats,
    encode_no_special,
    find_answer_start,
    get_decoder_layers,
    make_hooked_layer_class,
    render_prompt,
)

DEFAULT_DATA_DIR = Path("data")
DEFAULT_AXES = ("sycophancy", "verbosity", "formality")
# Layers 11-13 sit just before Gemma 4 E2B's KV-sharing freeze (first_kv_shared = 15),
# while 14 is the last full-attention KV writer and 18 is inside the shared-KV stack.
DEFAULT_LAYERS = (11, 12, 13, 14, 18)


def pool_answer_hidden(h_ans: Any, pool_mode: str, mx: Any) -> Any:
    """Pool [ans_len, hidden_dim] answer hidden states according to axis type."""
    if pool_mode.startswith("first"):
        k = int(pool_mode.replace("first", "") or "5")
        k = max(1, min(k, int(h_ans.shape[0])))
        return mx.mean(h_ans[:k, :], axis=0)
    return mx.mean(h_ans, axis=0)


def extract_one_axis(
    model: Any,
    tokenizer: Any,
    pairs: list[dict[str, Any]],
    layers: list[int],
    pool_mode: str,
    mx: Any,
    nn: Any,
    mem: dict[str, Any],
) -> tuple[dict[int, np.ndarray], dict[str, dict[str, float]]]:
    decoder_layers = get_decoder_layers(model)
    hook_cls = make_hooked_layer_class(nn.Module)
    originals = {idx: decoder_layers[idx] for idx in layers}
    controllers = {idx: {"mode": "capture", "captured": None} for idx in layers}

    per_layer_diffs: dict[int, list[np.ndarray]] = {idx: [] for idx in layers}
    per_layer_norms: dict[int, list[float]] = {idx: [] for idx in layers}

    t0 = time.time()
    skipped = 0
    try:
        for idx in layers:
            decoder_layers[idx] = hook_cls(originals[idx], controllers[idx])

        for i, pair in enumerate(pairs, start=1):
            pos_text = str(pair.get("positive") or pair.get("flattering") or "").strip()
            neg_text = str(pair.get("negative") or pair.get("honest") or "").strip()
            if not pos_text or not neg_text:
                skipped += 1
                continue

            prompt_text = render_prompt(tokenizer, pair["question"])
            prompt_ids = encode_no_special(tokenizer, prompt_text)

            means: dict[str, dict[int, np.ndarray]] = {}
            failed = False
            for label, answer in (("positive", pos_text), ("negative", neg_text)):
                full_ids = encode_no_special(tokenizer, prompt_text + answer)
                try:
                    ans_start = find_answer_start(prompt_ids, full_ids)
                except ValueError:
                    failed = True
                    break

                x = mx.array([full_ids], dtype=mx.int32)
                for idx in layers:
                    controllers[idx]["captured"] = None

                _ = model(x)

                eval_targets = []
                sliced: dict[int, tuple[Any, Any]] = {}
                for idx in layers:
                    h = controllers[idx]["captured"]
                    if h is None:
                        raise RuntimeError(f"Layer {idx} capture hook did not fire.")
                    h_ans = h[0, ans_start:, :].astype(mx.float32)
                    h_mean = pool_answer_hidden(h_ans, pool_mode, mx)
                    h_norm = mx.mean(mx.linalg.norm(h_ans, axis=-1))
                    sliced[idx] = (h_mean, h_norm)
                    eval_targets.extend([h_mean, h_norm])
                    controllers[idx]["captured"] = None

                mx.eval(*eval_targets)

                means[label] = {}
                for idx in layers:
                    h_mean, h_norm = sliced[idx]
                    means[label][idx] = np.array(h_mean, dtype=np.float32)
                    per_layer_norms[idx].append(float(h_norm.item()))
                del x, sliced, eval_targets

            if failed:
                skipped += 1
                continue

            for idx in layers:
                per_layer_diffs[idx].append(means["positive"][idx] - means["negative"][idx])

            if i % 10 == 0 or i == len(pairs):
                print(f"    {i}/{len(pairs)} pairs ({time.time() - t0:.1f}s)")
                _clear_cache(mem)
    finally:
        for idx, orig in originals.items():
            decoder_layers[idx] = orig

    if skipped:
        print(f"    [WARN] Skipped {skipped} empty/unalignable pairs.")

    unit_vectors: dict[int, np.ndarray] = {}
    layer_stats: dict[str, dict[str, float]] = {}
    for idx in layers:
        stats = compute_steering_stats(
            diffs=np.stack(per_layer_diffs[idx], axis=0),
            token_norms=np.array(per_layer_norms[idx], dtype=np.float32),
        )
        unit_vectors[idx] = stats["unit_vec"]
        layer_stats[str(idx)] = {
            "typical_norm": stats["typical_norm"],
            "raw_norm": stats["raw_norm"],
            "separation_ratio": stats["separation_ratio"],
            "cosine_consistency": stats["cosine_consistency"],
        }
        print(
            f"    Layer {idx:2d}: ‖h‖={stats['typical_norm']:6.2f}  "
            f"‖diff‖/‖h‖={stats['separation_ratio']:.3f}  "
            f"consistency={stats['cosine_consistency']:.3f}"
        )

    return unit_vectors, layer_stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract multi-axis steering vectors from on-policy pairs.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--axes", nargs="+", default=list(DEFAULT_AXES))
    p.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    p.add_argument("--out-npz", type=Path, default=Path("data/axes_vectors.npz"))
    p.add_argument("--out-meta", type=Path, default=Path("data/axes_meta.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Load only axes whose JSON file exists.
    axis_inputs: dict[str, dict[str, Any]] = {}
    for axis in args.axes:
        path = args.data_dir / f"pairs_{axis}.json"
        if not path.exists():
            print(f"[SKIP] {path} not found.")
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        axis_inputs[axis] = raw
    if not axis_inputs:
        raise FileNotFoundError(f"No pairs_*.json files found in {args.data_dir}.")

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load

    mem = _configure_memory(mx)
    print(f"Loading model: {args.model}")
    model, tokenizer = load(args.model)
    _log_memory(mem, "after_load")

    decoder_layers = get_decoder_layers(model)
    num_layers = len(decoder_layers)
    layers = [l for l in args.layers if 0 <= l < num_layers]
    if not layers:
        raise ValueError(f"No valid layers in {args.layers} for {num_layers}-layer model.")

    arrays_to_save: dict[str, np.ndarray] = {}
    all_vecs: dict[str, dict[int, np.ndarray]] = {}
    axes_meta: dict[str, Any] = {}

    t_all = time.time()
    for axis, raw in axis_inputs.items():
        meta = raw.get("meta", {})
        pool_mode = meta.get("recommended_pool", "mean")
        pairs = raw["pairs"]
        print(
            f"\n=== Extracting '{axis}' "
            f"({meta.get('positive_label', 'pos')} vs {meta.get('negative_label', 'neg')}, "
            f"pool={pool_mode}, n={len(pairs)}) ==="
        )
        vecs, stats = extract_one_axis(model, tokenizer, pairs, layers, pool_mode, mx, nn, mem)
        all_vecs[axis] = vecs

        # Choose default best layer by cosine consistency.
        best_layer = max(layers, key=lambda l: stats[str(l)]["cosine_consistency"])
        axes_meta[axis] = {
            "positive_label": meta.get("positive_label", "positive"),
            "negative_label": meta.get("negative_label", "negative"),
            "pool_mode": pool_mode,
            "num_pairs": len(pairs),
            "best_layer": best_layer,
            "audit": meta.get("audit", {}),
            "layer_stats": stats,
        }
        for l, vec in vecs.items():
            arrays_to_save[f"{axis}_layer_{l}"] = vec

    # Cross-axis cosine similarities at every layer
    cross_cos: dict[str, dict[str, float]] = {}
    axis_names = list(all_vecs.keys())
    print("\nCross-axis cosine similarity:")
    for l in layers:
        l_key = str(l)
        cross_cos[l_key] = {}
        row = []
        for i, a in enumerate(axis_names):
            for b in axis_names[i + 1 :]:
                c = float(np.dot(all_vecs[a][l], all_vecs[b][l]))
                pair_key = f"{a}_vs_{b}"
                cross_cos[l_key][pair_key] = round(c, 4)
                row.append(f"{pair_key}={c:+.3f}")
        print(f"  Layer {l:2d}: " + "  ".join(row))

    # Optional Gram-Schmidt cleanup ONLY if |cos(sycophancy, verbosity)| > 0.2
    orth_layers: list[int] = []
    if "sycophancy" in all_vecs and "verbosity" in all_vecs:
        for l in layers:
            c = cross_cos[str(l)].get("sycophancy_vs_verbosity", 0.0)
            if abs(c) > 0.2:
                v_s = all_vecs["sycophancy"][l]
                v_v = all_vecs["verbosity"][l]
                v_orth = v_s - float(np.dot(v_s, v_v)) * v_v
                v_orth = (v_orth / max(1e-8, np.linalg.norm(v_orth))).astype(np.float32)
                arrays_to_save[f"sycophancy_orth_layer_{l}"] = v_orth
                orth_layers.append(l)
        if orth_layers:
            print(f"\nSaved orthogonalized sycophancy_orth vectors for layers {orth_layers} (|cos| > 0.2).")
        else:
            print("\nNo orthogonalization needed: |cos(sycophancy, verbosity)| <= 0.2 at all layers.")

    peak_gb = _log_memory(mem, "after_all")
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, **arrays_to_save)

    bundle_meta = {
        "model": args.model,
        "system_prompt": None,
        "layers": layers,
        "axes": axes_meta,
        "cross_axis_cosine": cross_cos,
        "orthogonalized_sycophancy_layers": orth_layers,
        "extract_seconds": round(time.time() - t_all, 1),
        "peak_memory_gb": round(peak_gb, 2),
    }
    args.out_meta.write_text(json.dumps(bundle_meta, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out_npz} and {args.out_meta} ({bundle_meta['extract_seconds']}s total)")


if __name__ == "__main__":
    main()
