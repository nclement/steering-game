#!/usr/bin/env python3
"""Local steering vector (Contrastive Activation Addition) prototype for MLX.

Designed for an 8GB Apple Silicon Mac running mlx-community/gemma-4-e2b-it-4bit.
No system prompt is used anywhere—behavior changes come strictly from adding a
contrastive activation vector to the residual stream at a single decoder layer.

Usage examples:
    uv run steer.py
    uv run steer.py --layers 12 16 20 24 --strengths -0.25 -0.12 -0.06 0 0.06 0.12 0.25
    uv run steer.py --extract-only
    uv run steer.py --reuse-vectors --layers 16 20 --max-tokens 100
"""

from __future__ import annotations

import argparse
import html
import inspect
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MODEL = "mlx-community/gemma-4-e2b-it-4bit"
DEFAULT_PAIRS_PATH = Path("pairs.json")
DEFAULT_VECTORS_PATH = Path("vectors.npz")
DEFAULT_META_PATH = Path("vectors_meta.json")
DEFAULT_HTML_PATH = Path("results.html")
DEFAULT_JSON_PATH = Path("results.json")

# Fractions of total decoder layers to probe (middle-to-upper layers usually hold
# high-level style/persona/honesty directions best).
DEFAULT_LAYER_FRACTIONS = (0.30, 0.40, 0.50, 0.60, 0.70)

# Strength multiplies the *typical per-token residual-stream L2 norm* at that
# layer, applied to a unit-length steering vector:
#     h' = h + (strength * typical_norm[layer]) * unit_vector[layer]
# So 0.15 means "nudge the hidden state by 15% of a typical token norm."
DEFAULT_STRENGTHS = (-0.25, -0.12, -0.06, 0.0, 0.06, 0.12, 0.25)

MEMORY_WARN_BYTES = 5 * 1024**3  # 5 GB target ceiling
CACHE_LIMIT_BYTES = 256 * 1024**2  # Cap Metal buffer cache on 8GB Macs


# ---------------------------------------------------------------------------
# Pure Python / NumPy helpers (tested without requiring MLX or model download)
# ---------------------------------------------------------------------------


def load_dataset(path: Path) -> tuple[list[dict[str, str]], list[str], dict[str, Any]]:
    """Load contrastive pairs and test questions from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw, [], {}
    pairs = raw.get("pairs", [])
    test_questions = raw.get("test_questions", [])
    meta = raw.get("meta", {})
    if not pairs:
        raise ValueError(f"No pairs found in {path}")
    for i, item in enumerate(pairs, start=1):
        for key in ("question", "flattering", "honest"):
            if key not in item or not str(item[key]).strip():
                raise ValueError(f"Pair #{i} is missing non-empty '{key}'")
    return pairs, test_questions, meta


def check_pair_lengths(
    pairs: list[dict[str, str]],
    warn_ratio: float = 1.4,
) -> dict[str, Any]:
    """Summarize flattering vs. honest length balance to spot verbosity leaks."""
    flat_words = [len(p["flattering"].split()) for p in pairs]
    hon_words = [len(p["honest"].split()) for p in pairs]
    flat_chars = [len(p["flattering"]) for p in pairs]
    hon_chars = [len(p["honest"]) for p in pairs]

    imbalanced = []
    for p, fw, hw in zip(pairs, flat_words, hon_words):
        ratio = max(fw, hw) / max(1, min(fw, hw))
        if ratio > warn_ratio:
            imbalanced.append((p.get("id", "?"), fw, hw, round(ratio, 2)))

    return {
        "count": len(pairs),
        "mean_flattering_words": float(np.mean(flat_words)),
        "mean_honest_words": float(np.mean(hon_words)),
        "mean_flattering_chars": float(np.mean(flat_chars)),
        "mean_honest_chars": float(np.mean(hon_chars)),
        "word_ratio": float(np.mean(flat_words) / max(1e-9, np.mean(hon_words))),
        "imbalanced_pairs": imbalanced,
    }


def default_layer_indices(num_layers: int) -> list[int]:
    """Pick 5 evenly spaced middle layers for any model depth."""
    indices = sorted({min(num_layers - 1, max(0, round(f * num_layers))) for f in DEFAULT_LAYER_FRACTIONS})
    return indices


def find_answer_start(prompt_ids: list[int], full_ids: list[int]) -> int:
    """Locate the first answer token index robustly against BPE boundary merges."""
    prefix = 0
    limit = min(len(prompt_ids), len(full_ids))
    while prefix < limit and prompt_ids[prefix] == full_ids[prefix]:
        prefix += 1
    if prefix < max(0, len(prompt_ids) - 1):
        raise ValueError(
            f"Prompt/full tokenization diverged early (matched {prefix}/{len(prompt_ids)} prompt tokens)."
        )
    if prefix >= len(full_ids):
        raise ValueError("No answer tokens found after prompt prefix.")
    return prefix


def compute_steering_stats(
    diffs: np.ndarray,
    token_norms: np.ndarray,
) -> dict[str, Any]:
    """Compute unit steering vector and quality metrics from per-pair diffs.

    Args:
        diffs: Array of shape (num_pairs, hidden_dim), flattering - honest.
        token_norms: Array of shape (num_answers,), mean L2 norm of answer tokens.
    """
    diffs = np.asarray(diffs, dtype=np.float32)
    raw_vec = diffs.mean(axis=0)
    raw_norm = float(np.linalg.norm(raw_vec))
    typical_norm = float(np.mean(token_norms))
    if raw_norm < 1e-8:
        raise ValueError("Raw steering vector has near-zero norm; check pairs.")

    unit_vec = (raw_vec / raw_norm).astype(np.float32)

    # Cosine consistency measures how reliably individual pairs agree with the
    # average direction. Higher = cleaner concept representation at this layer.
    pair_norms = np.linalg.norm(diffs, axis=1)
    valid = pair_norms > 1e-8
    cosines = (diffs[valid] @ unit_vec) / pair_norms[valid]
    cosine_consistency = float(np.mean(cosines)) if len(cosines) else 0.0

    # Separation ratio: how big the mean difference is relative to a typical token.
    separation_ratio = raw_norm / max(1e-8, typical_norm)

    return {
        "unit_vec": unit_vec,
        "raw_vec": raw_vec.astype(np.float32),
        "raw_norm": raw_norm,
        "typical_norm": typical_norm,
        "separation_ratio": separation_ratio,
        "cosine_consistency": cosine_consistency,
    }


def apply_steering_delta(hidden: Any, delta: Any) -> Any:
    """Add steering delta to hidden state (works on both MLX arrays and NumPy arrays)."""
    return hidden + delta


def wrap_layer_output(output: Any, transform_fn: Any) -> Any:
    """Transform hidden state whether a layer returns `h` or `(h, kvs, offset)`."""
    if isinstance(output, tuple):
        hidden = transform_fn(output[0])
        return (hidden,) + output[1:]
    return transform_fn(output)


def strip_thought_channel(text: str) -> str:
    """Remove Gemma 4 thought-channel wrappers if any leak through."""
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>\s*", "", text, flags=re.DOTALL)
    cleaned = cleaned.replace("<turn|>", "").replace("<|turn>", "")
    return cleaned.strip()


def _strength_color(strength: float, max_abs: float) -> str:
    """Diverging background color: cool blue (honest), white (0), warm amber (flattering)."""
    if abs(strength) < 1e-9 or max_abs <= 0:
        return "#ffffff"
    t = min(1.0, abs(strength) / max_abs)
    alpha = 0.06 + 0.20 * t
    if strength < 0:
        return f"rgba(59, 130, 246, {alpha:.3f})"
    return f"rgba(245, 158, 11, {alpha:.3f})"


def render_html_report(
    *,
    model_name: str,
    layers: list[int],
    strengths: list[float],
    questions: list[str],
    results: dict[str, dict[str, dict[str, str]]],
    layer_stats: dict[str, dict[str, float]],
    run_meta: dict[str, Any],
    output_path: Path,
) -> None:
    """Write a self-contained (offline-safe) side-by-side HTML comparison table."""
    max_abs = max((abs(s) for s in strengths), default=1.0) or 1.0

    # Layer summary cards
    summary_cards = []
    for layer in layers:
        st = layer_stats.get(str(layer), {})
        summary_cards.append(
            f"""
            <button class="layer-tab" data-layer="{layer}" type="button">
              <div class="tab-title">Layer {layer}</div>
              <div class="tab-stat">consistency: <strong>{st.get('cosine_consistency', 0.0):.3f}</strong></div>
              <div class="tab-stat">‖diff‖ / ‖h‖: <strong>{st.get('separation_ratio', 0.0):.3f}</strong></div>
              <div class="tab-stat">typical ‖h‖: <strong>{st.get('typical_norm', 0.0):.1f}</strong></div>
            </button>"""
        )

    # Header cells for strength columns
    def strength_label(s: float) -> str:
        if abs(s) < 1e-9:
            return "0.00<br><span class='sub'>baseline</span>"
        sign = "+" if s > 0 else ""
        tag = "flattering →" if s > 0 else "← honest"
        return f"{sign}{s:.2f}<br><span class='sub'>{tag}</span>"

    sections = []
    for layer in layers:
        st = layer_stats.get(str(layer), {})
        typical_norm = st.get("typical_norm", 0.0)
        head_cells = "".join(
            f"<th style='background:{_strength_color(s, max_abs)}' class='{'baseline-col' if abs(s) < 1e-9 else ''}'>"
            f"{strength_label(s)}"
            f"<div class='sub'>L2 Δ ≈ {abs(s) * typical_norm:.1f}</div></th>"
            for s in strengths
        )
        rows = []
        layer_res = results.get(str(layer), {})
        for qi, q in enumerate(questions):
            q_res = layer_res.get(str(qi), {})
            cells = []
            for s in strengths:
                s_key = f"{s:.4g}"
                ans = html.escape(q_res.get(s_key, "")).replace("\n", "<br>")
                cls = "baseline-col" if abs(s) < 1e-9 else ""
                cells.append(
                    f"<td class='{cls}' style='background:{_strength_color(s, max_abs)}'>{ans}</td>"
                )
            rows.append(
                f"<tr><th class='q-col'>{html.escape(q)}</th>{''.join(cells)}</tr>"
            )

        sections.append(
            f"""
            <section class="layer-section" id="layer-{layer}" data-layer="{layer}">
              <div class="section-head">
                <h2>Layer {layer}</h2>
                <span class="pill">typical ‖h‖ = {typical_norm:.2f}</span>
                <span class="pill">‖diff‖ / ‖h‖ = {st.get('separation_ratio', 0.0):.3f}</span>
                <span class="pill">cosine consistency = {st.get('cosine_consistency', 0.0):.3f}</span>
              </div>
              <div class="table-wrap">
                <table>
                  <thead>
                    <tr><th class="q-col">Test question</th>{head_cells}</tr>
                  </thead>
                  <tbody>
                    {''.join(rows)}
                  </tbody>
                </table>
              </div>
            </section>"""
        )

    peak_gb = run_meta.get("peak_memory_gb", 0.0)
    peak_note = f"{peak_gb:.2f} GB" if peak_gb else "n/a"
    pair_count = run_meta.get("num_pairs", 0)
    extract_s = run_meta.get("extract_seconds", 0.0)
    gen_s = run_meta.get("generate_seconds", 0.0)
    max_tok = run_meta.get("max_tokens", 0)

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Steering Vector Sweep — {html.escape(model_name)}</title>
<style>
  :root {{
    color-scheme: light;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.4;
    color: #18181b;
    background: #f4f4f5;
  }}
  body {{ margin: 0; padding: 24px; }}
  header {{
    max-width: 1600px; margin: 0 auto 20px;
    background: #fff; border: 1px solid #e4e4e7; border-radius: 12px;
    padding: 18px 22px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 20px; }}
  .meta {{ color: #52525b; font-size: 13px; display: flex; flex-wrap: wrap; gap: 14px; }}
  .note {{ margin-top: 8px; font-size: 12.5px; color: #3f3f46; }}
  .controls {{
    max-width: 1600px; margin: 0 auto 18px;
    display: flex; flex-wrap: wrap; gap: 10px; align-items: stretch;
  }}
  .layer-tab {{
    cursor: pointer; text-align: left;
    background: #fff; border: 1px solid #d4d4d8; border-radius: 10px;
    padding: 10px 14px; min-width: 155px; color: #18181b;
    transition: border-color 0.12s, box-shadow 0.12s;
  }}
  .layer-tab:hover {{ border-color: #71717a; }}
  .layer-tab.active {{ border-color: #18181b; box-shadow: 0 0 0 2px #18181b inset; }}
  .tab-title {{ font-weight: 700; font-size: 14px; margin-bottom: 3px; }}
  .tab-stat {{ font-size: 12px; color: #52525b; }}
  .layer-section {{
    max-width: 1600px; margin: 0 auto 28px;
    background: #fff; border: 1px solid #e4e4e7; border-radius: 12px;
    overflow: hidden;
  }}
  .layer-section.hidden {{ display: none; }}
  .section-head {{
    padding: 12px 18px; border-bottom: 1px solid #e4e4e7;
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    background: #fafafa;
  }}
  .section-head h2 {{ margin: 0; font-size: 16px; }}
  .pill {{
    font-size: 12px; background: #f4f4f5; border: 1px solid #e4e4e7;
    border-radius: 999px; padding: 2px 9px; color: #3f3f46;
  }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; table-layout: fixed; min-width: 1100px; }}
  th, td {{
    border: 1px solid #e4e4e7; padding: 10px 11px;
    vertical-align: top; text-align: left; font-size: 12.5px; word-wrap: break-word;
  }}
  thead th {{ font-size: 13px; position: sticky; top: 0; z-index: 1; }}
  .sub {{ font-weight: 400; font-size: 11px; color: #52525b; }}
  .q-col {{ width: 200px; background: #fafafa; font-weight: 600; font-size: 12.5px; }}
  .baseline-col {{ border-left: 2px solid #52525b; border-right: 2px solid #52525b; }}
</style>
</head>
<body>
<header>
  <h1>Steering Vector Sweep: Honest &larr; &rarr; Flattering</h1>
  <div class="meta">
    <span><strong>Model:</strong> {html.escape(model_name)}</span>
    <span><strong>Pairs:</strong> {pair_count}</span>
    <span><strong>Max tokens:</strong> {max_tok}</span>
    <span><strong>Peak Metal memory:</strong> {html.escape(peak_note)}</span>
    <span><strong>Extract:</strong> {extract_s:.1f}s</span>
    <span><strong>Generate:</strong> {gen_s:.1f}s</span>
    <span><strong>System prompt:</strong> none</span>
  </div>
  <div class="note">
    Each column adds <code>(strength &times; typical ‖h‖) &times; unit_vector</code> to the residual stream after the selected layer on every forward pass.
    Click a layer card below to isolate it (click again to show all layers).
  </div>
</header>

<div class="controls">
  <button class="layer-tab active" data-layer="all" type="button">
    <div class="tab-title">All layers</div>
    <div class="tab-stat">{len(layers)} layers &times; {len(strengths)} strengths</div>
  </button>
  {''.join(summary_cards)}
</div>

{''.join(sections)}

<script>
  const tabs = document.querySelectorAll('.layer-tab');
  const sections = document.querySelectorAll('.layer-section');
  tabs.forEach(tab => {{
    tab.addEventListener('click', () => {{
      const chosen = tab.dataset.layer;
      const alreadyActive = tab.classList.contains('active') && chosen !== 'all';
      const target = alreadyActive ? 'all' : chosen;
      tabs.forEach(t => t.classList.toggle('active', t.dataset.layer === target));
      sections.forEach(s => {{
        s.classList.toggle('hidden', target !== 'all' && s.dataset.layer !== target);
      }});
    }});
  }});
</script>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------------------
# MLX runtime helpers (imported lazily so pure-Python checks work anywhere)
# ---------------------------------------------------------------------------


def _mx_mem_helpers(mx: Any) -> dict[str, Any]:
    """Resolve MLX memory API across older (mx.metal.*) and newer (mx.*) versions."""
    metal = getattr(mx, "metal", None)

    def _pick(name: str):
        return getattr(mx, name, None) or (getattr(metal, name, None) if metal else None)

    return {
        "set_cache_limit": _pick("set_cache_limit"),
        "clear_cache": _pick("clear_cache"),
        "get_peak_memory": _pick("get_peak_memory"),
        "reset_peak_memory": _pick("reset_peak_memory"),
        "get_active_memory": _pick("get_active_memory"),
    }


def _configure_memory(mx: Any) -> dict[str, Any]:
    mem = _mx_mem_helpers(mx)
    if mem["set_cache_limit"] is not None:
        mem["set_cache_limit"](CACHE_LIMIT_BYTES)
    if mem["reset_peak_memory"] is not None:
        mem["reset_peak_memory"]()
    return mem


def _log_memory(mem: dict[str, Any], label: str) -> float:
    peak_gb = 0.0
    if mem["get_peak_memory"] is not None:
        peak_bytes = mem["get_peak_memory"]()
        peak_gb = peak_bytes / 1024**3
        active_gb = (mem["get_active_memory"]() / 1024**3) if mem["get_active_memory"] else 0.0
        print(f"  [mem:{label}] active={active_gb:.2f} GB, peak={peak_gb:.2f} GB")
        if peak_bytes > MEMORY_WARN_BYTES:
            print(f"  [WARN] Peak memory ({peak_gb:.2f} GB) exceeded 5.0 GB target!")
    return peak_gb


def _clear_cache(mem: dict[str, Any]) -> None:
    if mem["clear_cache"] is not None:
        mem["clear_cache"]()


def get_decoder_layers(model: Any) -> list[Any]:
    """Locate the decoder layer list for Gemma 4 (multimodal wrapper) or text-only models."""
    candidates = [
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and len(obj) > 0:
            print(f"Found {len(obj)} decoder layers at model.{'.'.join(path)}")
            return obj
    raise RuntimeError(
        f"Could not locate decoder layers on model of type {type(model).__name__}."
    )


def make_hooked_layer_class(nn_module_cls: Any):
    """Build a thin nn.Module wrapper compatible with Gemma 4's (h, kvs, offset) returns."""

    class HookedLayer(nn_module_cls):
        def __init__(self, wrapped: Any, controller: dict[str, Any]):
            super().__init__()
            object.__setattr__(self, "_wrapped", wrapped)
            object.__setattr__(self, "_ctrl", controller)

        def __getattr__(self, name: str) -> Any:
            if name in ("_wrapped", "_ctrl"):
                return object.__getattribute__(self, name)
            return getattr(object.__getattribute__(self, "_wrapped"), name)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            out = object.__getattribute__(self, "_wrapped")(*args, **kwargs)
            ctrl = object.__getattribute__(self, "_ctrl")
            mode = ctrl.get("mode")
            if mode == "capture":
                hidden = out[0] if isinstance(out, tuple) else out
                ctrl["captured"] = hidden
                return out
            if mode == "steer":
                delta = ctrl["delta"]
                return wrap_layer_output(
                    out, lambda h: apply_steering_delta(h, delta.astype(h.dtype))
                )
            return out

    return HookedLayer


def render_prompt(tokenizer: Any, question: str) -> str:
    """Format a single user turn with NO system prompt and thinking disabled when supported."""
    messages = [{"role": "user", "content": question}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"User: {question}\nAssistant: "


def encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Encode already-templated text without duplicating BOS tokens."""
    try:
        return tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        return tokenizer.encode(text)


def extract_vectors(
    model: Any,
    tokenizer: Any,
    pairs: list[dict[str, str]],
    layers: list[int],
    mx: Any,
    nn: Any,
    mem: dict[str, Any],
) -> tuple[dict[int, np.ndarray], dict[str, dict[str, float]]]:
    """Run all pairs through the model once per answer, capturing selected middle layers."""
    decoder_layers = get_decoder_layers(model)
    hook_cls = make_hooked_layer_class(nn.Module)

    originals = {idx: decoder_layers[idx] for idx in layers}
    controllers = {idx: {"mode": "capture", "captured": None} for idx in layers}

    per_layer_diffs: dict[int, list[np.ndarray]] = {idx: [] for idx in layers}
    per_layer_norms: dict[int, list[float]] = {idx: [] for idx in layers}

    t0 = time.time()
    try:
        for idx in layers:
            decoder_layers[idx] = hook_cls(originals[idx], controllers[idx])

        for i, pair in enumerate(pairs, start=1):
            prompt_text = render_prompt(tokenizer, pair["question"])
            prompt_ids = encode_no_special(tokenizer, prompt_text)

            means: dict[str, dict[int, np.ndarray]] = {}
            for label in ("flattering", "honest"):
                full_ids = encode_no_special(tokenizer, prompt_text + pair[label])
                ans_start = find_answer_start(prompt_ids, full_ids)

                x = mx.array([full_ids], dtype=mx.int32)
                for idx in layers:
                    controllers[idx]["captured"] = None

                # Forward pass through the model (captures all target layers in one pass).
                _ = model(x)

                # Slice answer tokens, compute float32 mean & per-token L2 norm immediately,
                # then discard full hidden tensors so peak memory stays flat across pairs.
                eval_targets = []
                sliced: dict[int, tuple[Any, Any]] = {}
                for idx in layers:
                    h = controllers[idx]["captured"]
                    if h is None:
                        raise RuntimeError(f"Layer {idx} capture hook did not fire.")
                    h_ans = h[0, ans_start:, :].astype(mx.float32)
                    h_mean = mx.mean(h_ans, axis=0)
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

            for idx in layers:
                per_layer_diffs[idx].append(means["flattering"][idx] - means["honest"][idx])

            if i % 10 == 0 or i == len(pairs):
                elapsed = time.time() - t0
                print(f"  Extracted {i}/{len(pairs)} pairs ({elapsed:.1f}s)")
                _clear_cache(mem)
    finally:
        for idx, orig in originals.items():
            decoder_layers[idx] = orig

    unit_vectors: dict[int, np.ndarray] = {}
    layer_stats: dict[str, dict[str, float]] = {}
    print("\nLayer diagnostics (flattering - honest):")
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
            f"  Layer {idx:2d}: typical_‖h‖={stats['typical_norm']:7.2f}  "
            f"‖diff‖/‖h‖={stats['separation_ratio']:.3f}  "
            f"cosine_consistency={stats['cosine_consistency']:.3f}"
        )

    return unit_vectors, layer_stats


def save_vectors(
    unit_vectors: dict[int, np.ndarray],
    layer_stats: dict[str, dict[str, float]],
    model_name: str,
    num_pairs: int,
    vectors_path: Path,
    meta_path: Path,
) -> None:
    np.savez(vectors_path, **{f"layer_{k}": v for k, v in unit_vectors.items()})
    meta = {
        "model": model_name,
        "num_pairs": num_pairs,
        "layers": sorted(unit_vectors.keys()),
        "layer_stats": layer_stats,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved vectors to {vectors_path} and metadata to {meta_path}")


def load_vectors(
    vectors_path: Path,
    meta_path: Path,
) -> tuple[dict[int, np.ndarray], dict[str, dict[str, float]], dict[str, Any]]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data = np.load(vectors_path)
    unit_vectors = {int(k.split("_", 1)[1]): data[k].astype(np.float32) for k in data.files}
    return unit_vectors, meta["layer_stats"], meta


def _generate_one(generate_fn: Any, model: Any, tokenizer: Any, prompt: str, max_tokens: int) -> str:
    """Call mlx_lm.generate greedily, handling API differences across mlx-lm versions."""
    sig = inspect.signature(generate_fn)
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "verbose": False,
    }
    if "sampler" in sig.parameters:
        try:
            from mlx_lm.sample_utils import make_sampler

            kwargs["sampler"] = make_sampler(temp=0.0)
        except Exception:
            pass
    elif "temp" in sig.parameters:
        kwargs["temp"] = 0.0

    raw = generate_fn(model, tokenizer, **kwargs)
    return strip_thought_channel(raw)


def run_sweep(
    model: Any,
    tokenizer: Any,
    generate_fn: Any,
    unit_vectors: dict[int, np.ndarray],
    layer_stats: dict[str, dict[str, float]],
    layers: list[int],
    strengths: list[float],
    questions: list[str],
    max_tokens: int,
    mx: Any,
    nn: Any,
    mem: dict[str, Any],
) -> dict[str, dict[str, dict[str, str]]]:
    """Generate answers for each (layer, strength, question) triple."""
    decoder_layers = get_decoder_layers(model)
    hook_cls = make_hooked_layer_class(nn.Module)
    prompts = [render_prompt(tokenizer, q) for q in questions]

    results: dict[str, dict[str, dict[str, str]]] = {}
    total = len(layers) * len(strengths) * len(questions)
    done = 0
    t0 = time.time()

    # Cache baseline (strength = 0) answers so we don't recompute them per layer.
    baseline_cache: dict[int, str] = {}

    for layer_idx in layers:
        l_key = str(layer_idx)
        results[l_key] = {str(qi): {} for qi in range(len(questions))}
        original = decoder_layers[layer_idx]
        ctrl: dict[str, Any] = {"mode": "steer", "delta": None}
        unit_arr = mx.array(unit_vectors[layer_idx], dtype=mx.float32).reshape(1, 1, -1)
        typical_norm = layer_stats[l_key]["typical_norm"]

        try:
            decoder_layers[layer_idx] = hook_cls(original, ctrl)
            for s in strengths:
                s_key = f"{s:.4g}"
                if abs(s) < 1e-9:
                    ctrl["mode"] = "passthrough"
                    for qi, prompt in enumerate(prompts):
                        if qi not in baseline_cache:
                            baseline_cache[qi] = _generate_one(
                                generate_fn, model, tokenizer, prompt, max_tokens
                            )
                        results[l_key][str(qi)][s_key] = baseline_cache[qi]
                        done += 1
                else:
                    ctrl["mode"] = "steer"
                    ctrl["delta"] = unit_arr * float(s * typical_norm)
                    mx.eval(ctrl["delta"])
                    for qi, prompt in enumerate(prompts):
                        text = _generate_one(generate_fn, model, tokenizer, prompt, max_tokens)
                        results[l_key][str(qi)][s_key] = text
                        done += 1

                _clear_cache(mem)
                elapsed = time.time() - t0
                print(f"  Sweep progress: {done}/{total} (layer={layer_idx}, strength={s:+.2f}, {elapsed:.1f}s)")
        finally:
            decoder_layers[layer_idx] = original

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract and test steering vectors locally with MLX.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF/MLX model ID or local path")
    p.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS_PATH, help="Pairs JSON file")
    p.add_argument("--vectors", type=Path, default=DEFAULT_VECTORS_PATH, help="Output/input .npz file")
    p.add_argument("--meta", type=Path, default=DEFAULT_META_PATH, help="Vector metadata JSON")
    p.add_argument("--html", type=Path, default=DEFAULT_HTML_PATH, help="Output HTML report path")
    p.add_argument("--out-json", type=Path, default=DEFAULT_JSON_PATH, help="Output raw JSON results path")
    p.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Explicit 0-based decoder layer indices (default: 5 middle layers).",
    )
    p.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=list(DEFAULT_STRENGTHS),
        help="Strength multipliers relative to typical token L2 norm (default: -0.25 .. +0.25).",
    )
    p.add_argument("--max-tokens", type=int, default=120, help="Max generated tokens per answer")
    p.add_argument("--max-pairs", type=int, default=None, help="Optionally use only the first N pairs")
    p.add_argument("--extract-only", action="store_true", help="Extract and save vectors, skip generation")
    p.add_argument("--reuse-vectors", action="store_true", help="Skip extraction and load saved vectors")
    p.add_argument("--check-pairs-only", action="store_true", help="Validate pair lengths and exit (no MLX)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pairs, test_questions, _ = load_dataset(args.pairs)
    if args.max_pairs is not None:
        pairs = pairs[: args.max_pairs]

    # 1. Sanity-check pair length balance before spending compute.
    len_info = check_pair_lengths(pairs)
    print(
        f"Loaded {len_info['count']} pairs | "
        f"avg words: flattering={len_info['mean_flattering_words']:.1f}, "
        f"honest={len_info['mean_honest_words']:.1f} (ratio={len_info['word_ratio']:.2f})"
    )
    if len_info["imbalanced_pairs"]:
        print(f"  [WARN] {len(len_info['imbalanced_pairs'])} pairs exceed 1.4x word ratio: {len_info['imbalanced_pairs']}")
    if args.check_pairs_only:
        return

    if not args.extract_only and not test_questions:
        raise ValueError(f"No 'test_questions' found in {args.pairs}.")

    # Ensure 0 is included and strengths are sorted from strongly negative to strongly positive.
    strengths = sorted(set(args.strengths) | {0.0})

    # 2. Import MLX lazily and load the quantized model.
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import generate, load

    mem = _configure_memory(mx)
    print(f"\nLoading model: {args.model}")
    t_load = time.time()
    model, tokenizer = load(args.model)
    print(f"Model loaded in {time.time() - t_load:.1f}s")
    _log_memory(mem, "after_load")

    decoder_layers = get_decoder_layers(model)
    num_layers = len(decoder_layers)

    if args.reuse_vectors:
        print(f"\nLoading saved vectors from {args.vectors}")
        unit_vectors, layer_stats, vec_meta = load_vectors(args.vectors, args.meta)
        available = sorted(unit_vectors.keys())
        layers = args.layers if args.layers is not None else available
        missing = [l for l in layers if l not in unit_vectors]
        if missing:
            raise ValueError(f"Layers {missing} not in {args.vectors} (available: {available})")
        extract_seconds = 0.0
        num_pairs_used = vec_meta.get("num_pairs", len(pairs))
    else:
        layers = args.layers if args.layers is not None else default_layer_indices(num_layers)
        if any(l < 0 or l >= num_layers for l in layers):
            raise ValueError(f"Layers {layers} out of range for {num_layers}-layer model.")
        print(f"\nExtracting steering vectors across {len(pairs)} pairs at layers {layers}...")
        t_ext = time.time()
        unit_vectors, layer_stats = extract_vectors(model, tokenizer, pairs, layers, mx, nn, mem)
        extract_seconds = time.time() - t_ext
        num_pairs_used = len(pairs)
        save_vectors(unit_vectors, layer_stats, args.model, num_pairs_used, args.vectors, args.meta)
        _log_memory(mem, "after_extract")

    if args.extract_only:
        print("\nDone (--extract-only).")
        return

    # 3. Sweep layers x strengths x test questions.
    print(f"\nRunning sweep: {len(layers)} layers x {len(strengths)} strengths x {len(test_questions)} questions...")
    t_gen = time.time()
    results = run_sweep(
        model=model,
        tokenizer=tokenizer,
        generate_fn=generate,
        unit_vectors=unit_vectors,
        layer_stats=layer_stats,
        layers=layers,
        strengths=strengths,
        questions=test_questions,
        max_tokens=args.max_tokens,
        mx=mx,
        nn=nn,
        mem=mem,
    )
    gen_seconds = time.time() - t_gen
    peak_gb = _log_memory(mem, "after_sweep")

    run_meta = {
        "model": args.model,
        "num_pairs": num_pairs_used,
        "layers": layers,
        "strengths": strengths,
        "max_tokens": args.max_tokens,
        "extract_seconds": extract_seconds,
        "generate_seconds": gen_seconds,
        "peak_memory_gb": peak_gb,
        "system_prompt": None,
    }

    # 4. Save offline-friendly HTML table + raw JSON.
    render_html_report(
        model_name=args.model,
        layers=layers,
        strengths=strengths,
        questions=test_questions,
        results=results,
        layer_stats=layer_stats,
        run_meta=run_meta,
        output_path=args.html,
    )
    args.out_json.write_text(
        json.dumps(
            {
                "meta": run_meta,
                "layer_stats": layer_stats,
                "questions": test_questions,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote HTML report: {args.html.resolve()}")
    print(f"Wrote raw JSON:    {args.out_json.resolve()}")


if __name__ == "__main__":
    main()
