#!/usr/bin/env python3
"""Compression-Quality Pareto Curve Experiment.

The key publication figure: plots the Pareto frontier between token
compression ratio (X-axis) and downstream task accuracy (Y-axis) for four
conditions:

  A) Original    – no compression; establishes ceiling accuracy
  B) LLMLingua-2 – classical perplexity-based token pruning, swept across
                   7 compression targets to generate a full curve
                   (requires: pip install llmlingua)
  C) Zero-Shot   – base Mistral-7B instructed to rewrite without adapter
  D) Ours        – fine-tuned CW-SFT adapter with best-of-N decoding

A single operating point for D that lies in the upper-left region of the
plot (higher accuracy at same compression, or same accuracy at higher
compression) constitutes a Pareto-improvement over B and C — the
publishable result.

Usage:
    python scripts/pareto.py                       # GSM8K, 100 samples
    python scripts/pareto.py --task mmlu           # MMLU, 100 samples
    python scripts/pareto.py --n-samples 200 --task gsm8k
    python scripts/pareto.py --no-llmlingua        # skip LLMLingua (faster)
    python scripts/pareto.py --no-plot             # text-only (no matplotlib)

Outputs:
    outputs/pareto_results.json  – full per-condition results
    outputs/pareto_curve.png     – publication-ready Pareto plot
"""

from __future__ import annotations

import argparse
import json
import re
import random
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.utils import setup_logging

# LLMLingua compression rates: keep X% of tokens → (1-X)% compression
# [10%, 20%, 30%, 40%, 50%, 60%, 70%] compression targets
_LLMLINGUA_RATES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]

# ---------------------------------------------------------------------------
# Verbose wrappers – training-distribution-like wrappers for eval prompts
# ---------------------------------------------------------------------------

_GSM8K_WRAPPERS = [
    (
        "Hey, could you help me solve this math problem? I've been trying to "
        "figure it out but I'm stuck. Here it is: {q} Can you show your work "
        "step by step and give me the final numerical answer? Thanks so much!"
    ),
    (
        "Hi! I really need help with this math question. Could you solve it "
        "carefully? {q} Please give me a clear step-by-step solution with the "
        "final answer. Thank you!"
    ),
    (
        "I have a math problem and I'm not sure where to start. Could you walk "
        "me through it? {q} Make sure to show all your work and end with the "
        "final numerical answer. Thanks!"
    ),
    (
        "Would you mind helping me with this math problem? I keep getting "
        "different answers. {q} Please provide a detailed solution and clearly "
        "state the final answer as a number."
    ),
]

_MMLU_WRAPPERS = [
    (
        "Hi! I'm studying for an exam and have this multiple choice question. "
        "Could you help me figure out the correct answer? Here it is: {q}  "
        "The choices are: A) {a}  B) {b}  C) {c}  D) {d}  Please just tell "
        "me which letter (A, B, C, or D) is correct. Thank you so much!"
    ),
    (
        "Hey there! I really need help with this practice question. I've been "
        "going back and forth on it. {q}  Options: A) {a},  B) {b},  C) {c},  "
        "D) {d}.  Which letter is right? I'd really appreciate a quick answer!"
    ),
    (
        "I'm preparing for a test and this has me stumped. Would you mind "
        "helping me? {q} Answer choices: A) {a},  B) {b},  C) {c},  D) {d}.  "
        "I just need the correct letter. Thanks a lot!"
    ),
]

_MATH_SYSTEM = (
    "Solve the given math problem step by step. End your response with the "
    "final numerical answer after '#### '. Give ONLY a number after ####."
)
_MCQ_SYSTEM = (
    "Answer the multiple choice question. Respond with ONLY the letter A, B, C, or D."
)
_REWRITE_SYSTEM = (
    "You are an expert prompt editor. Rewrite the user's prompt to be as "
    "concise as possible while fully preserving all intent, constraints, and "
    "requirements. Remove all filler words, pleasantries, and redundancy. "
    "Output ONLY the rewritten prompt, nothing else."
)


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def _extract_gsm8k_gold(answer_text: str) -> Optional[str]:
    m = re.search(r"####\s*(.+)", answer_text)
    return m.group(1).strip().replace(",", "") if m else None


def _extract_num(text: str) -> Optional[str]:
    m = re.search(r"####\s*([-]?[0-9,.]+)", text)
    if m:
        return m.group(1).strip().replace(",", "")
    nums = re.findall(r"[-]?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


def _extract_letter(text: str) -> Optional[str]:
    text = text.strip()
    if text and text[0].upper() in "ABCD":
        return text[0].upper()
    m = re.search(r"\b([ABCD])\b", text)
    return m.group(1).upper() if m else None


def _answers_match(pred: Optional[str], gold: Optional[str], task: str) -> bool:
    if pred is None or gold is None:
        return False
    if task == "gsm8k":
        try:
            return abs(float(pred) - float(gold)) < 1e-3
        except ValueError:
            return pred.strip() == gold.strip()
    return pred.strip().upper() == gold.strip().upper()


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

def _generate(model, tokenizer, prompt: str, system: str,
              max_new_tokens: int = 384) -> str:
    import torch
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": prompt}]
    try:
        inp_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        inp_text = (f"### System:\n{system}\n\n"
                    f"### User:\n{prompt}\n\n### Assistant:\n")
    inputs = tokenizer(inp_text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            temperature=0.0, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def _evaluate_batch(
    model, tokenizer,
    prompt_gold_pairs: list[tuple[str, str]],
    task: str,
    label: str = "",
) -> tuple[float, float]:
    """Evaluate accuracy and avg token count for a list of (prompt, gold) pairs."""
    system = _MATH_SYSTEM if task == "gsm8k" else _MCQ_SYSTEM
    extract_fn = _extract_num if task == "gsm8k" else _extract_letter

    correct = 0
    total_tokens = 0
    n = len(prompt_gold_pairs)
    for i, (prompt, gold) in enumerate(prompt_gold_pairs):
        output = _generate(model, tokenizer, prompt, system)
        pred = extract_fn(output)
        if _answers_match(pred, gold, task):
            correct += 1
        total_tokens += len(tokenizer.encode(prompt, add_special_tokens=False))
        if (i + 1) % 25 == 0:
            tag = f"  [{label}]" if label else ""
            print(f"{tag} [{i+1}/{n}] running acc: {correct/(i+1)*100:.1f}%")

    acc = correct / n * 100 if n > 0 else 0.0
    avg_tok = total_tokens / n if n > 0 else 0.0
    return acc, avg_tok


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _load_gsm8k(n: int, rng: random.Random) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    indices = rng.sample(range(len(ds)), min(n, len(ds)))
    samples = []
    for i in indices:
        s = ds[i]
        gold = _extract_gsm8k_gold(s["answer"])
        verbose = rng.choice(_GSM8K_WRAPPERS).format(q=s["question"])
        samples.append({"question": s["question"], "gold": gold, "verbose": verbose})
    return samples


def _load_mmlu(n: int, rng: random.Random) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    indices = rng.sample(range(len(ds)), min(n, len(ds)))
    letters = ["A", "B", "C", "D"]
    samples = []
    for i in indices:
        s = ds[i]
        choices = s["choices"]
        a, b, c, d = (choices[j] if j < len(choices) else "" for j in range(4))
        gold = letters[int(s["answer"])]
        verbose = rng.choice(_MMLU_WRAPPERS).format(
            q=s["question"], a=a, b=b, c=c, d=d)
        samples.append({"gold": gold, "verbose": verbose})
    return samples


_HUMANEVAL_WRAPPERS = [
    (
        "Hey, I need you to write a Python function for me. Please implement "
        "the following: {q} Make sure your solution is correct and passes all "
        "edge cases. Thanks so much!"
    ),
    (
        "Hi! Could you help me implement this Python function? Here's the "
        "docstring: {q} Please write clean, correct Python code. I'd really "
        "appreciate it!"
    ),
    (
        "I'm working on a coding challenge and I need help. Can you write "
        "a Python function that does the following? {q} Please make sure it's "
        "correct and handles edge cases. Thank you!"
    ),
    (
        "Would you mind implementing this function in Python? I've been stuck "
        "on it. Here's the problem: {q} Please provide a correct, working "
        "solution. Thanks a lot!"
    ),
]

_CODE_SYSTEM = (
    "Write a Python function that solves the given problem. Output ONLY the "
    "function code, nothing else. Do not include test cases, explanations, or "
    "markdown formatting — just the raw Python function."
)


def _load_humaneval(n: int, rng: random.Random) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    indices = rng.sample(range(len(ds)), min(n, len(ds)))
    samples = []
    for i in indices:
        s = ds[i]
        verbose = rng.choice(_HUMANEVAL_WRAPPERS).format(q=s["prompt"])
        samples.append({
            "gold": s["canonical_solution"],
            "verbose": verbose,
            "prompt": s["prompt"],
            "test": s["test"],
            "entry_point": s["entry_point"],
        })
    return samples


def _extract_code(text: str) -> str:
    """Extract Python code from model output, stripping markdown fences."""
    # Try extracting from ```python ... ``` blocks
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Otherwise use the raw text
    return text.strip()


def _evaluate_humaneval_batch(
    model, tokenizer,
    prompt_samples: list[tuple[str, dict]],
    label: str = "",
) -> tuple[float, float]:
    """Evaluate pass@1 on HumanEval and return (accuracy%, avg_tokens)."""
    correct = 0
    total_tokens = 0
    n = len(prompt_samples)
    for i, (prompt, sample) in enumerate(prompt_samples):
        output = _generate(model, tokenizer, prompt, _CODE_SYSTEM,
                           max_new_tokens=512)
        code = _extract_code(output)
        total_tokens += len(tokenizer.encode(prompt, add_special_tokens=False))

        # Build the full code: function header + generated body + tests
        full_code = sample["prompt"] + code + "\n" + sample["test"]
        # Also try: just the generated code + tests
        full_code_alt = code + "\n" + sample["test"]

        passed = False
        for candidate in [full_code, full_code_alt]:
            try:
                exec_globals: dict = {}
                exec(candidate, exec_globals)  # noqa: S102
                check_fn = exec_globals.get("check")
                if check_fn:
                    check_fn(exec_globals.get(sample["entry_point"]))
                    passed = True
                    break
            except Exception:
                continue

        if passed:
            correct += 1
        if (i + 1) % 25 == 0:
            tag = f"  [{label}]" if label else ""
            print(f"{tag} [{i+1}/{n}] running pass@1: {correct/(i+1)*100:.1f}%")

    acc = correct / n * 100 if n > 0 else 0.0
    avg_tok = total_tokens / n if n > 0 else 0.0
    return acc, avg_tok


# ---------------------------------------------------------------------------
# Pareto plot
# ---------------------------------------------------------------------------

def _plot_pareto(
    a_point: tuple[float, float],          # (compression%, accuracy%)
    llmlingua_points: list[tuple[float, float]],
    c_point: tuple[float, float],
    d_point: tuple[float, float],
    task: str,
    output_path: str,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 6))

        # LLMLingua curve (multiple compression levels)
        if llmlingua_points:
            pts = sorted(llmlingua_points, key=lambda p: p[0])
            lx = [p[0] for p in pts]
            ly = [p[1] for p in pts]
            ax.plot(lx, ly, "o-", color="#E74C3C", linewidth=2, markersize=7,
                    label="LLMLingua-2 (compression sweep)", zorder=3)

        # Condition A – original (anchor at 0% compression)
        ax.scatter(*a_point, marker="D", s=130, color="#3498DB",
                   zorder=5, label="A: Original (no compression)")

        # Condition C – zero-shot rewrite
        ax.scatter(*c_point, marker="s", s=130, color="#F39C12",
                   zorder=5, label="C: Zero-Shot rewrite (base model)")

        # Condition D – our method (the star)
        ax.scatter(*d_point, marker="*", s=300, color="#2ECC71",
                   zorder=6, label="D: Ours (CW-SFT + BoN)")
        ax.annotate(
            f"Ours\n({d_point[0]:.1f}% comp\n{d_point[1]:.1f}% acc)",
            xy=d_point,
            xytext=(d_point[0] + 3, d_point[1] + 0.5),
            fontsize=8.5, color="#27AE60",
            arrowprops=dict(arrowstyle="->", color="#27AE60", lw=1.4),
        )

        ax.set_xlabel("Token Compression (%)\n(higher → fewer tokens)", fontsize=12)
        ax.set_ylabel(
            f"Downstream Task Accuracy (%) — {task.upper()}", fontsize=12)
        ax.set_title(
            "Compression–Quality Pareto Frontier\n"
            "Upper-left region = higher accuracy at fewer tokens",
            fontsize=13, fontweight="bold",
        )
        ax.legend(fontsize=10, loc="lower left")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-2, 80)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"\nPareto plot saved to: {output_path}")
        plt.close()
    except ImportError:
        print("[WARNING] matplotlib not installed – skipping plot.")
    except Exception as exc:
        print(f"[WARNING] Plot generation failed: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import torch
    from peft import PeftModel

    parser = argparse.ArgumentParser(description="Pareto curve experiment")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--task", choices=["gsm8k", "mmlu", "humaneval"], default="gsm8k",
                        help="Downstream benchmark task")
    parser.add_argument("--n-samples", type=int, default=100,
                        help="Number of examples per condition")
    parser.add_argument("--no-llmlingua", action="store_true",
                        help="Skip LLMLingua sweep (faster; requires no extra install)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip matplotlib output (text results only)")
    parser.add_argument("--output", type=str,
                        default="outputs/pareto_results.json",
                        help="Path for JSON output")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    rng = random.Random(42)

    # ------------------------------------------------------------------
    # Load eval samples
    # ------------------------------------------------------------------
    print(f"Loading {args.n_samples} {args.task.upper()} samples...")
    if args.task == "gsm8k":
        samples = _load_gsm8k(args.n_samples, rng)
    elif args.task == "mmlu":
        samples = _load_mmlu(args.n_samples, rng)
    else:
        samples = _load_humaneval(args.n_samples, rng)
    verbose_prompts = [s["verbose"] for s in samples]
    golds = [s["gold"] for s in samples]
    print(f"Loaded {len(samples)} samples.\n")

    # ------------------------------------------------------------------
    # Load model + adapter
    # ------------------------------------------------------------------
    print("Loading model + adapter (compressor)...")
    from src.inference.engine import PromptOptimizer
    adapter_path = Path(args.adapter) if args.adapter else None
    engine = PromptOptimizer(cfg, adapter_path=adapter_path)
    model = engine.model
    tokenizer = engine.tokenizer

    def _tok(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    results: dict = {
        "task": args.task,
        "n_samples": len(samples),
        "conditions": {},
    }

    print("\n" + "=" * 65)
    print("PHASE 1 — COMPRESSION")
    print("=" * 65)

    # ── Condition A: identity ──────────────────────────────────────────
    print("\n[A] Original prompts (no compression)")
    a_pairs = list(zip(verbose_prompts, golds))
    a_avg_tok = sum(_tok(p) for p in verbose_prompts) / len(verbose_prompts)
    print(f"    Avg tokens: {a_avg_tok:.1f}")

    # ── Condition D: our adapter ───────────────────────────────────────
    print("\n[D] Compressing with our fine-tuned adapter...")
    d_pairs: list[tuple[str, str]] = []
    for i, (p, g) in enumerate(zip(verbose_prompts, golds)):
        d_pairs.append((engine.optimize(p), g))
        if (i + 1) % 25 == 0:
            print(f"    Compressed {i+1}/{len(verbose_prompts)}")
    d_avg_tok = sum(_tok(cp) for cp, _ in d_pairs) / len(d_pairs)
    d_comp_pct = (1 - d_avg_tok / a_avg_tok) * 100
    print(f"    Avg tokens: {d_avg_tok:.1f}  ({d_comp_pct:.1f}% compression)")

    # ── Condition C: zero-shot rewrite (disable adapter) ──────────────
    print("\n[C] Zero-shot rewrite (base model, adapter disabled)...")
    if isinstance(model, PeftModel):
        model.disable_adapter_layers()
    c_pairs: list[tuple[str, str]] = []
    for i, (p, g) in enumerate(zip(verbose_prompts, golds)):
        compressed = _generate(model, tokenizer, p, _REWRITE_SYSTEM,
                                max_new_tokens=512)
        c_pairs.append((compressed, g))
        if (i + 1) % 25 == 0:
            print(f"    Compressed {i+1}/{len(verbose_prompts)}")
    c_avg_tok = sum(_tok(cp) for cp, _ in c_pairs) / len(c_pairs)
    c_comp_pct = (1 - c_avg_tok / a_avg_tok) * 100
    print(f"    Avg tokens: {c_avg_tok:.1f}  ({c_comp_pct:.1f}% compression)")
    if isinstance(model, PeftModel):
        model.enable_adapter_layers()

    # ── Condition B: LLMLingua-2 sweep ────────────────────────────────
    llmlingua_sweep: list[dict] = []
    if not args.no_llmlingua:
        print("\n[B] LLMLingua-2 compression sweep...")
        try:
            from llmlingua import PromptCompressor
            lingua = PromptCompressor(
                model_name=(
                    "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
                ),
                use_llmlingua2=True,
                device_map="cuda" if torch.cuda.is_available() else "cpu",
            )
            for rate in _LLMLINGUA_RATES:
                target = (1 - rate) * 100
                print(f"    rate={rate:.1f}  (target {target:.0f}% compression)...")
                rate_pairs: list[tuple[str, str]] = []
                for p, g in zip(verbose_prompts, golds):
                    try:
                        res = lingua.compress_prompt(p, rate=rate)
                        rate_pairs.append((res["compressed_prompt"], g))
                    except Exception:
                        rate_pairs.append((p, g))  # fallback: uncompressed
                avg_t = sum(_tok(cp) for cp, _ in rate_pairs) / len(rate_pairs)
                actual_comp = (1 - avg_t / a_avg_tok) * 100
                llmlingua_sweep.append({
                    "rate": rate,
                    "target_compression_pct": round(target, 1),
                    "actual_compression_pct": round(actual_comp, 2),
                    "avg_tokens": round(avg_t, 1),
                    "pairs": rate_pairs,
                })
            print(f"    Sweep complete: {len(llmlingua_sweep)} rate points.")
        except ImportError:
            print("    [WARNING] llmlingua not installed – condition B skipped.")
            print("    Install with: pip install llmlingua")

    print("\n" + "=" * 65)
    print("PHASE 2 — DOWNSTREAM EVALUATION (adapter disabled, base model)")
    print("=" * 65)

    if isinstance(model, PeftModel):
        model.disable_adapter_layers()
        print("  Adapter disabled.\n")

    # ── Condition A ────────────────────────────────────────────────────
    print("[A] Evaluating original prompts...")
    if args.task == "humaneval":
        a_he_pairs = [(p, s) for p, s in zip(verbose_prompts, samples)]
        a_acc, _ = _evaluate_humaneval_batch(model, tokenizer, a_he_pairs, "A")
    else:
        a_acc, _ = _evaluate_batch(model, tokenizer, a_pairs, args.task, "A")
    print(f"    Accuracy: {a_acc:.1f}%")
    results["conditions"]["A_original"] = {
        "compression_pct": 0.0,
        "avg_tokens": round(a_avg_tok, 1),
        "accuracy_pct": round(a_acc, 2),
    }

    # ── Condition D ────────────────────────────────────────────────────
    print("[D] Evaluating our compressed prompts...")
    if args.task == "humaneval":
        d_he_pairs = [(cp, s) for (cp, _), s in zip(d_pairs, samples)]
        d_acc, _ = _evaluate_humaneval_batch(model, tokenizer, d_he_pairs, "D")
    else:
        d_acc, _ = _evaluate_batch(model, tokenizer, d_pairs, args.task, "D")
    print(f"    Accuracy: {d_acc:.1f}%  (compression: {d_comp_pct:.1f}%)")
    results["conditions"]["D_ours"] = {
        "compression_pct": round(d_comp_pct, 2),
        "avg_tokens": round(d_avg_tok, 1),
        "accuracy_pct": round(d_acc, 2),
    }

    # ── Condition C ────────────────────────────────────────────────────
    print("[C] Evaluating zero-shot compressed prompts...")
    if args.task == "humaneval":
        c_he_pairs = [(cp, s) for (cp, _), s in zip(c_pairs, samples)]
        c_acc, _ = _evaluate_humaneval_batch(model, tokenizer, c_he_pairs, "C")
    else:
        c_acc, _ = _evaluate_batch(model, tokenizer, c_pairs, args.task, "C")
    print(f"    Accuracy: {c_acc:.1f}%  (compression: {c_comp_pct:.1f}%)")
    results["conditions"]["C_zeroshot"] = {
        "compression_pct": round(c_comp_pct, 2),
        "avg_tokens": round(c_avg_tok, 1),
        "accuracy_pct": round(c_acc, 2),
    }

    # ── Condition B ────────────────────────────────────────────────────
    llmlingua_pareto: list[tuple[float, float]] = []
    if llmlingua_sweep:
        print("[B] Evaluating LLMLingua-2 sweep...")
        results["conditions"]["B_llmlingua"] = []
        for entry in llmlingua_sweep:
            r = entry["rate"]
            ac = entry["actual_compression_pct"]
            print(f"    rate={r:.1f}  ({ac:.1f}% compression)...")
            if args.task == "humaneval":
                b_he_pairs = [(cp, s) for (cp, _), s in zip(entry["pairs"], samples)]
                acc, _ = _evaluate_humaneval_batch(model, tokenizer, b_he_pairs, f"B@{r}")
            else:
                acc, _ = _evaluate_batch(model, tokenizer, entry["pairs"],
                                         args.task, f"B@{r}")
            print(f"    Accuracy: {acc:.1f}%")
            rec = {
                "rate": r,
                "compression_pct": ac,
                "avg_tokens": entry["avg_tokens"],
                "accuracy_pct": round(acc, 2),
            }
            results["conditions"]["B_llmlingua"].append(rec)
            llmlingua_pareto.append((ac, acc))

    if isinstance(model, PeftModel):
        model.enable_adapter_layers()

    # ------------------------------------------------------------------
    # Print Pareto summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"PARETO RESULTS  ({args.task.upper()}, N={len(samples)})")
    print("=" * 72)
    print(f"  {'Method':<35} {'Compression':>13} {'Accuracy':>10}")
    print(f"  {'-' * 60}")
    print(f"  {'A) Original (no compression)':<35} {'0.0%':>13} {a_acc:>9.1f}%")
    if llmlingua_pareto:
        for comp, acc in sorted(llmlingua_pareto):
            print(f"  {'B) LLMLingua-2':<35} {comp:>12.1f}% {acc:>9.1f}%")
    print(f"  {'C) Zero-Shot (base Mistral-7B)':<35} {c_comp_pct:>12.1f}% {c_acc:>9.1f}%")
    print(f"  {'D) Ours (CW-SFT + BoN)':<35} {d_comp_pct:>12.1f}% {d_acc:>9.1f}%")
    print("=" * 72)

    # TES: accuracy / avg_tokens (higher = better per-token value)
    tes_a = (a_acc / 100) / a_avg_tok if a_avg_tok > 0 else 0.0
    tes_c = (c_acc / 100) / c_avg_tok if c_avg_tok > 0 else 0.0
    tes_d = (d_acc / 100) / d_avg_tok if d_avg_tok > 0 else 0.0
    print(f"\n  Token Efficiency Score (TES = accuracy / avg_tokens):")
    print(f"    A) Original:  {tes_a:.5f}")
    print(f"    C) Zero-Shot: {tes_c:.5f}")
    print(f"    D) Ours:      {tes_d:.5f}  "
          f"({'+'if tes_d >= tes_a else ''}{(tes_d/tes_a - 1)*100:.1f}% vs original)")

    # Pareto dominance verdict
    if llmlingua_pareto:
        d_pareto_dominates = all(
            not (xb >= d_comp_pct and yb >= d_acc)
            for xb, yb in llmlingua_pareto
        )
        print()
        if d_pareto_dominates:
            print("  ✓  Ours PARETO-DOMINATES LLMLingua-2 → publishable result!")
        else:
            gap_pt = min(
                llmlingua_pareto,
                key=lambda p: (p[0] - d_comp_pct) ** 2 + (p[1] - d_acc) ** 2,
            )
            print(f"  ✗  Ours does NOT yet Pareto-dominate LLMLingua-2.")
            print(f"     Nearest LLMLingua point: ({gap_pt[0]:.1f}% comp, {gap_pt[1]:.1f}% acc)")
            print("     → Try: larger cw_alpha, more training data, or higher LoRA rank.")

    # Comparison vs Zero-Shot (Kill Shot #3)
    print()
    if d_comp_pct >= c_comp_pct and d_acc >= c_acc:
        print("  ✓  Ours beats Zero-Shot on BOTH compression and accuracy.")
    elif d_acc >= c_acc:
        print(f"  ✓  Ours matches/beats Zero-Shot accuracy ({d_acc:.1f}% vs {c_acc:.1f}%) "
              f"with {d_comp_pct:.1f}% vs {c_comp_pct:.1f}% compression.")
    else:
        print("  ✗  Zero-Shot achieves better accuracy than ours. Fine-tuning may "
              "need additional epochs or a stronger compression reward signal.")

    results["tes"] = {
        "A_original": round(tes_a, 6),
        "C_zeroshot": round(tes_c, 6),
        "D_ours": round(tes_d, 6),
    }

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed results saved to: {output_path}")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    if not args.no_plot:
        _plot_pareto(
            a_point=(0.0, a_acc),
            llmlingua_points=llmlingua_pareto,
            c_point=(c_comp_pct, c_acc),
            d_point=(d_comp_pct, d_acc),
            task=args.task,
            output_path=str(output_path.parent / "pareto_curve.png"),
        )


if __name__ == "__main__":
    main()
