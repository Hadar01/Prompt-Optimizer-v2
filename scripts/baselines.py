#!/usr/bin/env python3
"""Baseline comparisons for prompt compression.

Compares our fine-tuned adapter against:
  1. No compression (identity baseline)
  2. Heuristic compression (regex-based filler stripping)
  3. Zero-shot compression (base model without adapter)
  4. Ours (fine-tuned LoRA adapter + best-of-N)

Runs all baselines on the same eval prompts and reports a comparison table.

Usage:
    python scripts/baselines.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.evaluation.metrics import compute_semantic_similarity
from src.utils import setup_logging

# ---------------------------------------------------------------------------
# Heuristic baseline – regex-based filler/pleasantry removal
# ---------------------------------------------------------------------------

_FILLER_PATTERNS = [
    # Greetings and closings
    r"(?i)\b(hey|hi|hello|howdy)[,!.\s]*\b",
    r"(?i)(thanks?\s*(so much|a lot|in advance)?[!.\s]*)",
    r"(?i)(thank you\s*(so much|very much)?[!.\s]*)",
    r"(?i)(I('d| would) (really )?appreciate\s*(it\s*)?)",
    r"(?i)(please\s+and\s+thank you[!.\s]*)",
    # Hedging and apologies
    r"(?i)(sorry if[^.]*\.?\s*)",
    r"(?i)(I('m| am) (a beginner|new to this|not sure)[^.]*\.?\s*)",
    r"(?i)(I hope (that |this )?(makes sense|helps|is clear)[^.]*\.?\s*)",
    r"(?i)(I('ve| have) been (struggling|trying|working on this)[^.]*\.?\s*)",
    r"(?i)(any help would be (greatly )?appreciated[!.\s]*)",
    # Filler phrases
    r"(?i)(so basically,?\s*)",
    r"(?i)(long story short,?\s*)",
    r"(?i)(to be (honest|fair),?\s*)",
    r"(?i)(if (that |it )makes sense\s*)",
    r"(?i)(could you (please\s+)?)",
    r"(?i)(would you (mind\s+)?)",
    r"(?i)(I was wondering if\s*)",
    r"(?i)(I really need\s*)",
    r"(?i)(if (you |it('s| is) )possible,?\s*)",
    r"(?i)(even a partial (solution|answer) would (help|be great)[^.]*\.?\s*)",
    # Trailing filler
    r"(?i)(let me know if you need more (details|context|info)[!.\s]*)",
    r"(?i)(I('m| am) on a deadline[^.]*\.?\s*)",
]


def heuristic_compress(text: str) -> str:
    """Strip filler words and pleasantries using regex patterns."""
    result = text
    for pattern in _FILLER_PATTERNS:
        result = re.sub(pattern, " ", result)
    # Clean up whitespace
    result = re.sub(r"\s+", " ", result).strip()
    # Remove leading/trailing punctuation artifacts
    result = re.sub(r"^[,.\s]+", "", result)
    return result


# ---------------------------------------------------------------------------
# Main comparison
# ---------------------------------------------------------------------------

def main() -> None:
    import torch
    from peft import PeftModel

    parser = argparse.ArgumentParser(description="Baseline comparisons")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--adapter", type=str, default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    # Import eval prompts from evaluate script
    from scripts.evaluate import _EVAL_PROMPTS

    # Load model with adapter
    print("Loading model + adapter...")
    from src.inference.engine import PromptOptimizer
    adapter_path = Path(args.adapter) if args.adapter else None
    engine = PromptOptimizer(cfg, adapter_path=adapter_path)
    tokenizer = engine.tokenizer
    model = engine.model

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    # Baseline 1: No compression (identity)
    print("\n[Baseline 1] No compression (identity)...")
    identity_results = []
    for prompt in _EVAL_PROMPTS:
        tokens = count_tokens(prompt)
        identity_results.append({
            "orig_tokens": tokens,
            "comp_tokens": tokens,
            "reduction": 0.0,
            "sim": 1.0,       # identity: perfect similarity
            "output": prompt,
        })

    # Baseline 2: Heuristic (regex filler removal)
    print("[Baseline 2] Heuristic compression (regex)...")
    heuristic_results = []
    for prompt in _EVAL_PROMPTS:
        compressed = heuristic_compress(prompt)
        orig = count_tokens(prompt)
        comp = count_tokens(compressed)
        heuristic_results.append({
            "orig_tokens": orig,
            "comp_tokens": comp,
            "reduction": (1 - comp / orig) * 100 if orig > 0 else 0,
            "sim": compute_semantic_similarity(prompt, compressed),
            "output": compressed,
        })

    # Baseline 3: Zero-shot (base model, no adapter)
    print("[Baseline 3] Zero-shot compression (base model, no adapter)...")
    zeroshot_results = []
    if isinstance(model, PeftModel):
        model.disable_adapter_layers()

    from src.dataset.formatter import SYSTEM_MESSAGE

    for i, prompt in enumerate(_EVAL_PROMPTS):
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ]
        try:
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            input_text = f"### System:\n{SYSTEM_MESSAGE}\n\n### User:\n{prompt}\n\n### Response:\n"

        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=cfg.generation.max_new_tokens,
                temperature=0.0,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        compressed = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        orig = count_tokens(prompt)
        comp = count_tokens(compressed)
        zeroshot_results.append({
            "orig_tokens": orig,
            "comp_tokens": comp,
            "reduction": (1 - comp / orig) * 100 if orig > 0 else 0,
            "sim": compute_semantic_similarity(prompt, compressed),
            "output": compressed,
        })
        print(f"  {i + 1}/{len(_EVAL_PROMPTS)}")

    # Re-enable adapter
    if isinstance(model, PeftModel):
        model.enable_adapter_layers()

    # Baseline 3b: LLMLingua-2 (classical compression – Kill Shot #1 fix)
    print("[Baseline 3b] LLMLingua-2 (classical token pruning)...")
    llmlingua_results: list | None = None
    try:
        from llmlingua import PromptCompressor
        lingua = PromptCompressor(
            model_name=(
                "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
            ),
            use_llmlingua2=True,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )
        llmlingua_results = []
        for prompt in _EVAL_PROMPTS:
            try:
                res = lingua.compress_prompt(prompt, rate=0.5)  # 50% compression target
                compressed = res["compressed_prompt"]
            except Exception:
                compressed = prompt  # fallback
            orig = count_tokens(prompt)
            comp = count_tokens(compressed)
            llmlingua_results.append({
                "orig_tokens": orig,
                "comp_tokens": comp,
                "reduction": (1 - comp / orig) * 100 if orig > 0 else 0,
                "sim": compute_semantic_similarity(prompt, compressed),
                "output": compressed,
            })
        print(f"  LLMLingua-2 done ({len(llmlingua_results)} prompts).")
    except ImportError:
        print("  [SKIP] llmlingua not installed. Install with: pip install llmlingua")

    # Baseline 4: Ours (fine-tuned adapter + best-of-N)
    print("[Baseline 4] Ours (fine-tuned adapter)...")
    ours_results = []
    for i, prompt in enumerate(_EVAL_PROMPTS):
        compressed = engine.optimize(prompt)
        orig = count_tokens(prompt)
        comp = count_tokens(compressed)
        ours_results.append({
            "orig_tokens": orig,
            "comp_tokens": comp,
            "reduction": (1 - comp / orig) * 100 if orig > 0 else 0,
            "sim": compute_semantic_similarity(prompt, compressed),
            "output": compressed,
        })
        print(f"  {i + 1}/{len(_EVAL_PROMPTS)}")

    # Print comparison table
    print("\n" + "=" * 83)
    print("BASELINE COMPARISON (20 eval prompts)")
    print("=" * 83)

    methods = [
        ("No Compression", identity_results),
        ("Heuristic (Regex)", heuristic_results),
        ("Zero-Shot (Base)", zeroshot_results),
    ]
    if llmlingua_results is not None:
        methods.append(("LLMLingua-2 (rate=0.5)", llmlingua_results))
    methods.append(("Ours (CW-SFT+BoN)", ours_results))

    header = (f"{'Method':<26} {'Avg Tokens':>10} {'Avg %Red':>10} "
               f"{'Min %Red':>10} {'Max %Red':>10} {'Avg Sim':>8}")
    print(header)
    print("-" * 83)

    for name, results in methods:
        avg_comp = sum(r["comp_tokens"] for r in results) / len(results)
        avg_red = sum(r["reduction"] for r in results) / len(results)
        min_red = min(r["reduction"] for r in results)
        max_red = max(r["reduction"] for r in results)
        sims = [r["sim"] for r in results if r.get("sim") is not None]
        avg_sim_str = f"{sum(sims)/len(sims):>8.4f}" if sims else f"{'N/A':>8}"
        print(f"{name:<26} {avg_comp:>10.1f} {avg_red:>9.1f}% {min_red:>9.1f}% "
              f"{max_red:>9.1f}% {avg_sim_str}")

    print("=" * 83)

    # Per-prompt comparison (abbreviated)
    print(f"\n{'#':<4} {'Identity':>8} {'Heuristic':>10} {'Zero-Shot':>10} {'Ours':>10}")
    print("-" * 50)
    for i in range(len(_EVAL_PROMPTS)):
        it = identity_results[i]["comp_tokens"]
        ht = heuristic_results[i]["comp_tokens"]
        zt = zeroshot_results[i]["comp_tokens"]
        ot = ours_results[i]["comp_tokens"]
        print(f"{i + 1:<4} {it:>8} {ht:>10} {zt:>10} {ot:>10}")

    print()


if __name__ == "__main__":
    main()
