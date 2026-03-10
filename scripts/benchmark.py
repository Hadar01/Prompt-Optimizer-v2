#!/usr/bin/env python3
"""Downstream Task Benchmark for Prompt Compression.

Proves that compressed prompts preserve task performance by comparing
original vs. compressed prompt accuracy on:
  * GSM8K  – grade school math reasoning
  * MMLU   – broad knowledge multiple-choice (activated with --add-mmlu)

Key paper metrics reported:
  * Token Compression Ratio
  * Accuracy Retention  (compressed / verbose)
  * Token Efficiency Score (TES = accuracy / avg_tokens)
  * Semantic Similarity  (SBERT cosine or character n-gram fallback)

Usage:
    python scripts/benchmark.py [--n-samples 200] [--add-mmlu]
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
from src.evaluation.metrics import compute_semantic_similarity
from src.utils import setup_logging

# ---------------------------------------------------------------------------
# Verbose wrappers – make GSM8K questions match our training distribution
# ---------------------------------------------------------------------------

_VERBOSE_WRAPPERS = [
    (
        "Hey, could you help me solve this math problem? I've been trying to "
        "figure it out but I'm stuck. Here it is: {q} Can you show your work "
        "step by step and give me the final numerical answer? Thanks so much!"
    ),
    (
        "Hi! I really need help with this math question for my homework. I'd "
        "appreciate it if you could solve it carefully. {q} Please give me a "
        "clear step-by-step solution with the final answer. Thank you!"
    ),
    (
        "So I've been struggling with this word problem and I was wondering if "
        "you could help me out. {q} I need the step-by-step solution and the "
        "final numerical answer. I'd really appreciate your help!"
    ),
    (
        "I have a math problem that I need to solve and I'm not sure where to "
        "start. Could you walk me through it? {q} Make sure to show all your "
        "work and end with the final numerical answer. Thanks!"
    ),
    (
        "Would you mind helping me with this math problem? I've been going back "
        "and forth on it and can't get the right answer. {q} Please provide a "
        "detailed solution and clearly state the final answer as a number."
    ),
    (
        "Hello! I'm studying for an exam and I need to practice solving word "
        "problems. Can you solve this one for me? {q} Please explain each step "
        "and give me the final answer. I want to understand the process. Thanks!"
    ),
    (
        "Hey there, I need some help with math. I'm not great at word problems "
        "and this one has me confused. {q} Could you break it down step by step "
        "and tell me the final numerical answer? I'd really appreciate it!"
    ),
    (
        "Can you please help me with this math problem? I've tried solving it "
        "multiple times but keep getting different answers. {q} Show me the "
        "correct approach step by step and the final numerical answer. Thanks!"
    ),
]

_SOLVER_SYSTEM = (
    "Solve the given math problem step by step. End your response with the "
    "final numerical answer after '#### '. Give ONLY a number after ####."
)


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_gsm8k_gold(answer_text: str) -> Optional[str]:
    """Extract the gold numerical answer from GSM8K format (after ####)."""
    match = re.search(r"####\s*(.+)", answer_text)
    if match:
        return match.group(1).strip().replace(",", "")
    return None


def extract_model_answer(text: str) -> Optional[str]:
    """Extract numerical answer from model output."""
    # Try #### format first
    match = re.search(r"####\s*([0-9,.\-]+)", text)
    if match:
        return match.group(1).strip().replace(",", "")

    # Fall back to last number in the text
    numbers = re.findall(r"[-]?\d[\d,]*\.?\d*", text)
    if numbers:
        return numbers[-1].replace(",", "")
    return None


def answers_match(predicted: Optional[str], gold: Optional[str]) -> bool:
    """Check if predicted answer matches gold (numeric comparison)."""
    if predicted is None or gold is None:
        return False
    try:
        return abs(float(predicted) - float(gold)) < 1e-3
    except ValueError:
        return predicted.strip() == gold.strip()


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    """Generate an answer from the model for a given prompt."""
    import torch

    messages = [
        {"role": "system", "content": _SOLVER_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    try:
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        input_text = f"### System:\n{_SOLVER_SYSTEM}\n\n### User:\n{prompt}\n\n### Assistant:\n"

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def main() -> None:
    import torch
    from datasets import load_dataset
    from peft import PeftModel

    parser = argparse.ArgumentParser(description="Downstream benchmark")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--n-samples", type=int, default=200,
                        help="Number of examples to evaluate per task")
    parser.add_argument("--add-mmlu", action="store_true",
                        help="Run MMLU multiple-choice benchmark in addition to GSM8K")
    parser.add_argument("--output", type=str, default="outputs/benchmark_results.json",
                        help="Path to save detailed results")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    # Load GSM8K
    print("Loading GSM8K dataset...")
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(42)
    indices = rng.sample(range(len(dataset)), min(args.n_samples, len(dataset)))
    samples = [dataset[i] for i in indices]
    print(f"Selected {len(samples)} samples for evaluation.\n")

    # Load model with adapter (compressor)
    print("Loading compressor (model + adapter)...")
    from src.inference.engine import PromptOptimizer

    adapter_path = Path(args.adapter) if args.adapter else None
    engine = PromptOptimizer(cfg, adapter_path=adapter_path)
    model = engine.model
    tokenizer = engine.tokenizer

    # Phase 1: Compress all verbose prompts
    print("Phase 1: Compressing verbose prompts...")
    records = []
    for i, sample in enumerate(samples):
        question = sample["question"]
        gold = extract_gsm8k_gold(sample["answer"])

        # Wrap in verbose template
        template = rng.choice(_VERBOSE_WRAPPERS)
        verbose_prompt = template.format(q=question)

        # Compress
        compressed_prompt = engine.optimize(verbose_prompt)

        # Token counts
        orig_tokens = len(tokenizer.encode(verbose_prompt, add_special_tokens=False))
        comp_tokens = len(tokenizer.encode(compressed_prompt, add_special_tokens=False))
        ratio = comp_tokens / orig_tokens if orig_tokens > 0 else 1.0

        sim = compute_semantic_similarity(verbose_prompt, compressed_prompt)
        records.append({
            "idx": i,
            "question": question,
            "gold_answer": gold,
            "verbose_prompt": verbose_prompt,
            "compressed_prompt": compressed_prompt,
            "orig_tokens": orig_tokens,
            "comp_tokens": comp_tokens,
            "compression_ratio": ratio,
            "semantic_similarity": sim,
        })
        if (i + 1) % 20 == 0:
            print(f"  Compressed {i + 1}/{len(samples)}")

    avg_ratio = sum(r["compression_ratio"] for r in records) / len(records)
    avg_reduction = (1 - avg_ratio) * 100
    avg_orig_tokens = sum(r["orig_tokens"] for r in records) / len(records)
    avg_comp_tokens = sum(r["comp_tokens"] for r in records) / len(records)
    sims = [r["semantic_similarity"] for r in records if r["semantic_similarity"] is not None]
    avg_sim = sum(sims) / len(sims) if sims else None
    print(f"  Average compression: {avg_reduction:.1f}% token reduction")
    if avg_sim is not None:
        print(f"  Average semantic similarity: {avg_sim:.4f}")
    print()

    # Phase 2: Disable adapter → base model for downstream eval
    print("Phase 2: Evaluating downstream accuracy (base model)...")
    if isinstance(model, PeftModel):
        model.disable_adapter_layers()
        print("  Adapter disabled → using base model for solving.\n")

    correct_verbose = 0
    correct_compressed = 0
    correct_original = 0  # Original concise GSM8K question (no wrapper)

    for i, rec in enumerate(records):
        # Solve from verbose prompt
        verbose_answer = generate_answer(model, tokenizer, rec["verbose_prompt"])
        pred_verbose = extract_model_answer(verbose_answer)
        is_correct_verbose = answers_match(pred_verbose, rec["gold_answer"])
        correct_verbose += int(is_correct_verbose)

        # Solve from compressed prompt
        compressed_answer = generate_answer(model, tokenizer, rec["compressed_prompt"])
        pred_compressed = extract_model_answer(compressed_answer)
        is_correct_compressed = answers_match(pred_compressed, rec["gold_answer"])
        correct_compressed += int(is_correct_compressed)

        # Solve from original question (no wrapper)
        original_answer = generate_answer(model, tokenizer, rec["question"])
        pred_original = extract_model_answer(original_answer)
        is_correct_original = answers_match(pred_original, rec["gold_answer"])
        correct_original += int(is_correct_original)

        rec["pred_verbose"] = pred_verbose
        rec["pred_compressed"] = pred_compressed
        rec["pred_original"] = pred_original
        rec["correct_verbose"] = is_correct_verbose
        rec["correct_compressed"] = is_correct_compressed
        rec["correct_original"] = is_correct_original

        if (i + 1) % 20 == 0:
            print(f"  Evaluated {i + 1}/{len(samples)}  "
                  f"(orig={correct_original}, verbose={correct_verbose}, "
                  f"compressed={correct_compressed})")

    # Re-enable adapter
    if isinstance(model, PeftModel):
        model.enable_adapter_layers()

    n = len(records)
    acc_original = correct_original / n * 100
    acc_verbose = correct_verbose / n * 100
    acc_compressed = correct_compressed / n * 100

    retention = (acc_compressed / acc_verbose * 100) if acc_verbose > 0 else 0.0

    # Token Efficiency Score: accuracy_fraction / avg_tokens  (higher = better per-token)
    tes_verbose   = (acc_verbose   / 100) / avg_orig_tokens if avg_orig_tokens > 0 else 0.0
    tes_compressed = (acc_compressed / 100) / avg_comp_tokens if avg_comp_tokens > 0 else 0.0

    # Results
    print("\n" + "=" * 75)
    print("DOWNSTREAM BENCHMARK RESULTS (GSM8K)")
    print("=" * 75)
    print(f"  Samples evaluated:            {n}")
    print(f"  Avg token reduction:          {avg_reduction:.1f}%")
    print(f"  Avg compression ratio:        {avg_ratio:.4f}")
    if avg_sim is not None:
        print(f"  Avg semantic similarity:      {avg_sim:.4f}")
    print()
    print(f"  {'Method':<28} {'Accuracy':>10} {'Avg Tokens':>11} {'TES':>8}")
    print(f"  {'-'*60}")
    print(f"  {'Original (no wrapper)':<28} {acc_original:>9.1f}%  ---          ---")
    print(f"  {'Verbose (wrapped)':<28} {acc_verbose:>9.1f}%  {avg_orig_tokens:>10.1f}  {tes_verbose:>8.5f}")
    print(f"  {'Compressed (ours)':<28} {acc_compressed:>9.1f}%  {avg_comp_tokens:>10.1f}  {tes_compressed:>8.5f}")
    print(f"  {'-'*60}")
    print(f"  {'Accuracy retention':>28}  {retention:.1f}%  (compressed / verbose)")
    print(f"  {'TES improvement':>28}  {(tes_compressed/tes_verbose - 1)*100:.1f}%  (compressed vs verbose)")
    print("=" * 75)

    # Save detailed results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "gsm8k": {
            "n_samples": n,
            "avg_compression_reduction_pct": round(avg_reduction, 2),
            "avg_compression_ratio": round(avg_ratio, 4),
            "avg_semantic_similarity": round(avg_sim, 4) if avg_sim is not None else None,
            "avg_orig_tokens": round(avg_orig_tokens, 1),
            "avg_comp_tokens": round(avg_comp_tokens, 1),
            "accuracy_original_pct": round(acc_original, 2),
            "accuracy_verbose_pct": round(acc_verbose, 2),
            "accuracy_compressed_pct": round(acc_compressed, 2),
            "accuracy_retention_pct": round(retention, 2),
            "tes_verbose": round(tes_verbose, 6),
            "tes_compressed": round(tes_compressed, 6),
            "tes_improvement_pct": round((tes_compressed / tes_verbose - 1) * 100, 2)
                                   if tes_verbose > 0 else None,
            "records": records,
        }
    }

    # ------------------------------------------------------------------
    # Optional: MMLU multiple-choice benchmark
    # ------------------------------------------------------------------
    if args.add_mmlu:
        print("\nLoading MMLU dataset...")
        _mmlu_verbose_templates = [
            (
                "Hi! I'm studying for an exam and I have this multiple choice question "
                "I'm not sure about. Could you help me figure out the correct answer? "
                "Here's the question: {q}  The choices are: A) {a}  B) {b}  C) {c}  "
                "D) {d}  Please just tell me which letter (A, B, C, or D) is correct. "
                "Thank you so much!"
            ),
            (
                "Hey there! I really need help with this practice question. I've been "
                "going back and forth on it and I can't decide. {q}  Options are: "
                "A) {a},  B) {b},  C) {c},  D) {d}.  "
                "Which one is right? I'd really appreciate a quick answer!"
            ),
            (
                "I'm preparing for a test and this question has me stumped. Would you "
                "mind helping me out? The question is: {q}  Here are the answer choices "
                "available to me: A) {a},  B) {b},  C) {c},  D) {d}.  "
                "I just need the letter of the correct answer. Thanks a lot!"
            ),
        ]
        _mmlu_solver_system = (
            "Answer the multiple choice question. "
            "Respond with ONLY the letter A, B, C, or D."
        )

        def extract_mcq_answer(text: str) -> Optional[str]:
            text = text.strip()
            if text and text[0].upper() in "ABCD":
                return text[0].upper()
            m = re.search(r"\b(answer|choice|option)[:\s]+([ABCD])\b", text, re.IGNORECASE)
            if m:
                return m.group(2).upper()
            m = re.search(r"\b([ABCD])\b", text)
            return m.group(1).upper() if m else None

        def generate_mcq_answer(
            mdl, tok, prompt: str, sys_prompt: str, max_new_tokens: int = 16
        ) -> str:
            import torch
            msgs = [{"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt}]
            try:
                inp_text = tok.apply_chat_template(msgs, tokenize=False,
                                                   add_generation_prompt=True)
            except Exception:
                inp_text = (f"### System:\n{sys_prompt}\n\n"
                            f"### User:\n{prompt}\n\n### Assistant:\n")
            inps = tok(inp_text, return_tensors="pt").to(mdl.device)
            with torch.inference_mode():
                out = mdl.generate(**inps, max_new_tokens=max_new_tokens,
                                   temperature=0.0, do_sample=False,
                                   pad_token_id=tok.pad_token_id)
            gen_ids = out[0][inps["input_ids"].shape[-1]:]
            return tok.decode(gen_ids, skip_special_tokens=True).strip()

        try:
            from datasets import load_dataset as _ld
            mmlu_ds = _ld("cais/mmlu", "all", split="test")
            mmlu_indices = rng.sample(range(len(mmlu_ds)),
                                      min(args.n_samples, len(mmlu_ds)))
            mmlu_samples = [mmlu_ds[i] for i in mmlu_indices]
            print(f"Selected {len(mmlu_samples)} MMLU samples.\n")

            # Phase A: compress
            print("MMLU Phase A: Compressing prompts...")
            mmlu_records = []
            letters = ["A", "B", "C", "D"]
            for i, s in enumerate(mmlu_samples):
                choices = s["choices"]
                a, b, c, d = (choices[j] if j < len(choices) else "" for j in range(4))
                gold_letter = letters[int(s["answer"])]
                verbose = rng.choice(_mmlu_verbose_templates).format(
                    q=s["question"], a=a, b=b, c=c, d=d)
                compressed = engine.optimize(verbose)
                ot = len(tokenizer.encode(verbose, add_special_tokens=False))
                ct = len(tokenizer.encode(compressed, add_special_tokens=False))
                sim_m = compute_semantic_similarity(verbose, compressed)
                mmlu_records.append({
                    "idx": i, "subject": s.get("subject", ""),
                    "gold": gold_letter,
                    "verbose_prompt": verbose, "compressed_prompt": compressed,
                    "orig_tokens": ot, "comp_tokens": ct,
                    "compression_ratio": ct / ot if ot > 0 else 1.0,
                    "semantic_similarity": sim_m,
                })
                if (i + 1) % 20 == 0:
                    print(f"  Compressed {i + 1}/{len(mmlu_samples)}")

            m_avg_ratio = sum(r["compression_ratio"] for r in mmlu_records) / len(mmlu_records)
            m_avg_red = (1 - m_avg_ratio) * 100
            m_avg_orig = sum(r["orig_tokens"] for r in mmlu_records) / len(mmlu_records)
            m_avg_comp = sum(r["comp_tokens"] for r in mmlu_records) / len(mmlu_records)
            m_sims = [r["semantic_similarity"] for r in mmlu_records
                      if r["semantic_similarity"] is not None]
            m_avg_sim = sum(m_sims) / len(m_sims) if m_sims else None

            # Phase B: evaluate (disable adapter)
            print("\nMMLU Phase B: Evaluating accuracy...")
            if isinstance(model, PeftModel):
                model.disable_adapter_layers()

            m_correct_verbose = m_correct_compressed = 0
            for i, rec in enumerate(mmlu_records):
                pred_v = extract_mcq_answer(
                    generate_mcq_answer(model, tokenizer, rec["verbose_prompt"],
                                        _mmlu_solver_system))
                pred_c = extract_mcq_answer(
                    generate_mcq_answer(model, tokenizer, rec["compressed_prompt"],
                                        _mmlu_solver_system))
                rec["pred_verbose"] = pred_v
                rec["pred_compressed"] = pred_c
                rec["correct_verbose"] = pred_v == rec["gold"]
                rec["correct_compressed"] = pred_c == rec["gold"]
                m_correct_verbose += int(rec["correct_verbose"])
                m_correct_compressed += int(rec["correct_compressed"])
                if (i + 1) % 20 == 0:
                    print(f"  Evaluated {i + 1}/{len(mmlu_samples)}")

            if isinstance(model, PeftModel):
                model.enable_adapter_layers()

            mn = len(mmlu_records)
            m_acc_v = m_correct_verbose / mn * 100
            m_acc_c = m_correct_compressed / mn * 100
            m_ret = (m_acc_c / m_acc_v * 100) if m_acc_v > 0 else 0.0
            m_tes_v = (m_acc_v / 100) / m_avg_orig if m_avg_orig > 0 else 0.0
            m_tes_c = (m_acc_c / 100) / m_avg_comp if m_avg_comp > 0 else 0.0

            print("\n" + "=" * 75)
            print("DOWNSTREAM BENCHMARK RESULTS (MMLU)")
            print("=" * 75)
            print(f"  Samples evaluated:            {mn}")
            print(f"  Avg token reduction:          {m_avg_red:.1f}%")
            if m_avg_sim is not None:
                print(f"  Avg semantic similarity:      {m_avg_sim:.4f}")
            print()
            print(f"  {'Method':<28} {'Accuracy':>10} {'Avg Tokens':>11} {'TES':>8}")
            print(f"  {'-'*60}")
            print(f"  {'Verbose (wrapped)':<28} {m_acc_v:>9.1f}%  {m_avg_orig:>10.1f}  {m_tes_v:>8.5f}")
            print(f"  {'Compressed (ours)':<28} {m_acc_c:>9.1f}%  {m_avg_comp:>10.1f}  {m_tes_c:>8.5f}")
            print(f"  {'-'*60}")
            print(f"  {'Accuracy retention':>28}  {m_ret:.1f}%")
            print("=" * 75)

            summary["mmlu"] = {
                "n_samples": mn,
                "avg_compression_reduction_pct": round(m_avg_red, 2),
                "avg_compression_ratio": round(m_avg_ratio, 4),
                "avg_semantic_similarity": round(m_avg_sim, 4) if m_avg_sim is not None else None,
                "avg_orig_tokens": round(m_avg_orig, 1),
                "avg_comp_tokens": round(m_avg_comp, 1),
                "accuracy_verbose_pct": round(m_acc_v, 2),
                "accuracy_compressed_pct": round(m_acc_c, 2),
                "accuracy_retention_pct": round(m_ret, 2),
                "tes_verbose": round(m_tes_v, 6),
                "tes_compressed": round(m_tes_c, 6),
                "records": mmlu_records,
            }
        except Exception as exc:
            print(f"[WARNING] MMLU benchmark failed: {exc}")
            print("  Install cais/mmlu: pip install datasets and ensure internet access.")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed results saved to {output_path}")


if __name__ == "__main__":
    main()
