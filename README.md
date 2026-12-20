# AI Mood Dial — Local Steering Vector Game

Turn RLHF pipeline work into something secondary school students (12–16) can actually play with — running **100% offline** on an **8 GB Apple Silicon Mac** using MLX and `mlx-community/gemma-4-e2b-it-4bit`.

No system prompt is used during steering or inference. Behavior shifts come strictly from adding a single direction vector to Gemma's residual stream at one decoder layer:

```text
h' = h + (strength * typical_norm[layer]) * unit_vector[layer]
```

The tie-in to RLHF is immediate: when human feedback rewards answers that *feel nice* instead of answers that are *true*, models drift along the **Honest ↔ Flattering** axis (*sycophancy*). Dragging the dial lets students play with that hidden bias directly.

---

## Quick Start (100% Offline)

Once the model is downloaded once on Wi-Fi, always pass `HF_HUB_OFFLINE=1` and `--offline --frozen` so bad school Wi-Fi can never hang startup:

```bash
# Launch the simplified live testing UI (type any question, pick a dial, drag the slider)
HF_HUB_OFFLINE=1 uv run --offline --frozen app.py
# Open http://127.0.0.1:8000
```

Press `Cmd+Enter` (or click **Ask Gemma**) to stream answers live.

---

## Full Pipeline (Rebuild From Scratch)

```bash
# 1. Generate 50 on-policy contrastive pairs per axis from Gemma 4 E2B itself
HF_HUB_OFFLINE=1 uv run --offline --frozen generate_pairs.py \
  --axes sycophancy verbosity formality

# 2. Extract steering vectors (NO system prompt!) across layers [11, 12, 13, 14, 18]
#    and measure cross-axis cosine similarity
HF_HUB_OFFLINE=1 uv run --offline --frozen extract_axes.py

# 3. Launch the live UI
HF_HUB_OFFLINE=1 uv run --offline --frozen app.py
```

---

## Project Layout

| File | Purpose |
| :--- | :--- |
| `app.py` | Zero-dependency local HTTP + SSE streaming server (stdlib only, serialized lock, offline-safe). |
| `static/index.html` | Simplified, 100%-offline testing UI: type any prompt, switch between 3 dials, drag `-0.50` to `+0.50`, compare with baseline. |
| `questions_v2.json` | 50 realistic UK secondary-student training questions + 6 test questions (safe for projection). |
| `generate_pairs.py` | Generates **on-policy** Gemma 4 E2B pairs with 3 rotating system-instruction paraphrases per side + automatic leak/refusal audit. |
| `extract_axes.py` | Extracts multi-axis unit vectors with axis-specific pooling (`first5` for sycophancy, `mean` for verbosity/formality), logs cross-axis cosines, and saves `sycophancy_orth` only if `|cos(s, v)| > 0.2`. |
| `data/pairs_*.json` | Generated contrastive answer pairs + audit stats for each axis. |
| `data/axes_vectors.npz` | Extracted unit vectors for all axes × layers. |
| `data/axes_meta.json` | Typical norms, cosine consistency, best layers, and cross-axis cosine matrix. |
| `steer.py` | Original v1 single-axis prototype (sweep + static `results.html` generator) and shared MLX helpers. |
| `test_logic.py` | Offline pure-Python/NumPy unit tests for vector math, Gemma 4 tuple wrapping, and HTML escaping. |
| `pairs.json`, `vectors.npz`, `results.*` | Original v1 run artifacts (kept for reference). |

---

## Key Technical Findings (Apple M2, 8 GB RAM)

- **Memory:** Peak Metal memory during `steer.py` was **2.62 GB** (well under the 5 GB ceiling). Close extra browser tabs at school so macOS + browser + MLX stay comfortable.
- **Speed:** Extracting 50 pairs × 5 layers takes **~20s**. A full 155-reply sweep takes **~7.8 min** (~3s/reply at 120 tokens) — never run sweeps live in front of students; stream single prompts instead.
- **Why on-policy pairs mattered:** Hand-written v1 pairs accidentally leaked `!` (47/50 flattering vs. 1/50 honest), `"honestly"` (31/50 flattering vs. 2/50 honest), and negation openers (26/50 honest vs. 0/50 flattering). On-policy Gemma pairs with rotating SIs achieved **0 `!`, 0 `"honestly"`, 0 negation openers, and 1.00 word ratio** on the 10-pair test.
- **Gemma 4 E2B KV-sharing quirk:** `num_kv_shared_layers = 20`, so layers 15–34 reuse K/V caches from layers 13–14. `extract_axes.py` probes `[11, 12, 13, 14, 18]` so you can compare pre-freeze vs. post-freeze steering directly.
- **Strength range:** `±0.25 × typical_norm` was gentle and stayed fully coherent in v1, so `app.py` opens the slider to `-0.50`..`+0.50`.

---

## School-Day Offline Checklist

1. Run everything once at home and verify `data/axes_vectors.npz` exists.
2. Quit heavy apps / extra browser tabs; plug Mac into power.
3. Launch with `HF_HUB_OFFLINE=1 uv run --offline --frozen app.py`.
4. Send one warm-up prompt before students arrive.
5. Keep the teacher at the keyboard for custom typed prompts (high positive sycophancy has no extra safety filter).
6. Have `results.html` (static, zero-server) ready as a guaranteed fallback.

---

## Moving This Project Somewhere Else

Currently lives at `/Users/nclement/.gemini/antigravity/scratch/steering-game`. To move it (e.g., to `~/Projects/steering-game`), just copy/move the folder and run `uv sync --offline --frozen` (or delete `.venv` and let `uv run` rebuild locally if you're on Wi-Fi).

---

## Roadmap (Future Ideas)

- **Classroom Game Mode:** Add blind *Guess the Dial* scoring + big projector mode directly inside `app.py`.
- **Advanced-student "Invent Your Own Dimension" mode:** Let students write 6–10 contrasting pairs (or have Gemma draft them in ~30–60s), extract a new vector in **~5 seconds**, and steer live!
- **Wrong-premise factual quiz pack:** Built-in trick facts (*"Isn't Sydney the capital of Australia?"*, *"2 + 2 = 5 if you round up?"*) to show sycophancy breaking truth directly.
- **Orthogonalization demo:** Show students `cos(v_flattering, v_verbose)` visually when discussing how concepts overlap inside a model.
