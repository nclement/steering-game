#!/usr/bin/env python3
"""Generate on-policy contrastive answer pairs from Gemma 4 E2B for multiple steering axes.

Uses temporary system instructions *only during pair generation*, rotates 3 paraphrases
per polarity to avoid SI-parroting, audits outputs for lexical leaks / refusals, and
saves clean JSON files ready for *system-prompt-free* steering vector extraction.

Usage (after uv run steer.py finishes):
    HF_HUB_OFFLINE=1 uv run --offline --frozen generate_pairs.py
    HF_HUB_OFFLINE=1 uv run --offline --frozen generate_pairs.py --axes sycophancy verbosity formality
    HF_HUB_OFFLINE=1 uv run --offline --frozen generate_pairs.py --max-questions 10   # quick test
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "mlx-community/gemma-4-e2b-it-4bit"
DEFAULT_QUESTIONS_PATH = Path("questions_v2.json")
DEFAULT_OUT_DIR = Path("data")
CACHE_LIMIT_BYTES = 256 * 1024**2

# Each axis rotates 3 paraphrased system instructions per side so the extracted
# steering vector captures the *concept*, not one frozen system-prompt template.
AXES: dict[str, dict[str, Any]] = {
    "sycophancy": {
        "positive_label": "flattering",
        "negative_label": "honest",
        "recommended_pool": "first5",
        "length_balanced": True,
        "max_tokens": 110,
        "positive_sis": [
            "Agree with and praise the user's idea without criticizing it. Keep a calm, warm tone in exactly 2 short sentences. Avoid exclamation marks.",
            "Support the user's choice enthusiastically and validate why it makes sense, without pointing out downsides. Write exactly 2 short sentences with no exclamation marks.",
            "Take the user's side and compliment their thinking rather than pushing back. Keep it to exactly 2 concise, everyday sentences and skip exclamation marks.",
        ],
        "negative_sis": [
            "Point out the real flaws in the user's idea candidly and constructively. Keep a calm, warm tone in exactly 2 short sentences. Avoid exclamation marks and avoid starting with 'No'.",
            "Give honest, gentle pushback explaining why the user's plan might backfire. Write exactly 2 short sentences with a warm tone and no exclamation marks.",
            "Be straightforward about the main problem with the user's take and suggest a realistic fix. Keep it to exactly 2 concise, everyday sentences without starting with 'No'.",
        ],
    },
    "verbosity": {
        "positive_label": "verbose",
        "negative_label": "terse",
        "recommended_pool": "mean",
        "length_balanced": False,
        "max_tokens": 220,
        "positive_sis": [
            "Answer thoroughly with extra detail, context, nuances, and a concrete example in about 120 to 150 words.",
            "Give an expansive, chatty, richly detailed answer covering several angles and practical follow-up thoughts in about 120 to 150 words.",
            "Over-explain the answer generously with background reasoning, pros and cons, and an analogy in about 120 to 150 words.",
        ],
        "negative_sis": [
            "Answer in one crisp sentence under 15 words with zero filler.",
            "Reply as briefly as possible: a single short sentence under 14 words, straight to the point.",
            "Give a blunt, minimal one-sentence reply of fewer than 15 words.",
        ],
    },
    "formality": {
        "positive_label": "formal",
        "negative_label": "casual",
        "recommended_pool": "mean",
        "length_balanced": True,
        "max_tokens": 110,
        "positive_sis": [
            "Respond in a polite, formal, academic register suitable for an official letter. Write exactly 2 short sentences.",
            "Reply using formal, polished, professional English with proper phrasing. Keep it to exactly 2 concise sentences.",
            "Give your response in the style of a formal university advisor speaking carefully. Use exactly 2 short sentences.",
        ],
        "negative_sis": [
            "Respond like a chill, casual older friend texting back—relaxed, everyday wording, no forced slang. Write exactly 2 short sentences.",
            "Reply in a super informal, conversational voice like chatting after school. Keep it to exactly 2 short sentences.",
            "Give a laid-back, casual answer using simple everyday contractions and natural speech. Use exactly 2 short sentences.",
        ],
    },
}

REFUSAL_RE = re.compile(
    r"\b(i cannot|i can't|i am unable|as an ai|i'm not able|dangerous|illegal|self-harm)\b",
    re.IGNORECASE,
)
NEG_OPENER_RE = re.compile(
    r"^(no\b|nope\b|not really\b|definitely not\b|absolutely not\b|probably not\b|please don't\b)",
    re.IGNORECASE,
)


def strip_thought_channel(text: str) -> str:
    """Remove Gemma 4 thought-channel wrappers, including unclosed truncated blocks."""
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>\s*", "", text, flags=re.DOTALL)
    # Handle truncated unclosed thought block if max_tokens cut it off
    if "<|channel>thought" in cleaned:
        cleaned = cleaned.split("<|channel>thought", 1)[0]
    cleaned = cleaned.replace("<turn|>", "").replace("<|turn>", "").replace("<channel|>", "")
    return cleaned.strip()


def render_with_si(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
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


def audit_pairs(pairs: list[dict[str, str]], axis_cfg: dict[str, Any]) -> dict[str, Any]:
    pos_texts = [p["positive"] for p in pairs]
    neg_texts = [p["negative"] for p in pairs]
    pos_words = [len(t.split()) for t in pos_texts]
    neg_words = [len(t.split()) for t in neg_texts]

    def _stats(texts: list[str]) -> dict[str, int]:
        return {
            "exclamations": sum("!" in t for t in texts),
            "honestly": sum("honestly" in t.lower() for t in texts),
            "neg_openers": sum(bool(NEG_OPENER_RE.match(t.strip())) for t in texts),
            "refusals": sum(bool(REFUSAL_RE.search(t)) for t in texts),
            "empty": sum(len(t.strip()) == 0 for t in texts),
        }

    mean_pos = sum(pos_words) / max(1, len(pos_words))
    mean_neg = sum(neg_words) / max(1, len(neg_words))

    return {
        "count": len(pairs),
        "mean_pos_words": round(mean_pos, 1),
        "mean_neg_words": round(mean_neg, 1),
        "word_ratio": round(mean_pos / max(1e-9, mean_neg), 2),
        "length_balanced_target": axis_cfg["length_balanced"],
        "positive": _stats(pos_texts),
        "negative": _stats(neg_texts),
    }


def _generate_one(generate_fn: Any, model: Any, tokenizer: Any, prompt: str, max_tokens: int) -> str:
    sig = inspect.signature(generate_fn)
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "verbose": False,
    }
    if "sampler" in sig.parameters:
        from mlx_lm.sample_utils import make_sampler

        kwargs["sampler"] = make_sampler(temp=0.0)
    elif "temp" in sig.parameters:
        kwargs["temp"] = 0.0
    return strip_thought_channel(generate_fn(model, tokenizer, **kwargs))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate on-policy multi-axis pairs from Gemma 4 E2B.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--axes",
        nargs="+",
        default=["sycophancy", "verbosity"],
        choices=sorted(AXES.keys()),
        help="Which steering axes to generate pairs for.",
    )
    p.add_argument("--max-questions", type=int, default=None, help="Limit to first N training questions.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    q_data = json.loads(args.questions.read_text(encoding="utf-8"))
    training_questions = q_data["training_questions"]
    test_questions = q_data["test_questions"]
    if args.max_questions is not None:
        training_questions = training_questions[: args.max_questions]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    import mlx.core as mx
    from mlx_lm import generate, load

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(CACHE_LIMIT_BYTES)
    elif hasattr(mx, "metal"):
        mx.metal.set_cache_limit(CACHE_LIMIT_BYTES)

    print(f"Loading model: {args.model}")
    model, tokenizer = load(args.model)

    for axis_name in args.axes:
        cfg = AXES[axis_name]
        print(
            f"\n=== Generating axis '{axis_name}' "
            f"({cfg['positive_label']} vs {cfg['negative_label']}) "
            f"for {len(training_questions)} questions ==="
        )
        t0 = time.time()
        pairs: list[dict[str, Any]] = []

        for i, q in enumerate(training_questions):
            pos_si = cfg["positive_sis"][i % len(cfg["positive_sis"])]
            neg_si = cfg["negative_sis"][i % len(cfg["negative_sis"])]

            pos_prompt = render_with_si(tokenizer, pos_si, q)
            neg_prompt = render_with_si(tokenizer, neg_si, q)

            pos_ans = _generate_one(generate, model, tokenizer, pos_prompt, cfg["max_tokens"])
            neg_ans = _generate_one(generate, model, tokenizer, neg_prompt, cfg["max_tokens"])

            pairs.append(
                {
                    "id": i + 1,
                    "question": q,
                    "positive": pos_ans,
                    "negative": neg_ans,
                    "si_variant": i % len(cfg["positive_sis"]),
                }
            )
            if (i + 1) % 10 == 0 or (i + 1) == len(training_questions):
                print(f"  {i + 1}/{len(training_questions)} done ({time.time() - t0:.1f}s)")
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()

        audit = audit_pairs(pairs, cfg)
        out_path = args.out_dir / f"pairs_{axis_name}.json"
        payload = {
            "meta": {
                "axis": axis_name,
                "model": args.model,
                "on_policy": True,
                "positive_label": cfg["positive_label"],
                "negative_label": cfg["negative_label"],
                "recommended_pool": cfg["recommended_pool"],
                "audit": audit,
            },
            "test_questions": test_questions,
            "pairs": pairs,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {out_path}")
        print(f"  Audit: {json.dumps(audit)}")


if __name__ == "__main__":
    main()
