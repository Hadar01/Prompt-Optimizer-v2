#!/usr/bin/env python3
"""Evaluate a set of sample prompts and print compression & quality metrics.

Usage:
    python scripts/evaluate.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.utils import setup_logging

_EVAL_PROMPTS = [
    (
        "Hi! I was wondering if you could help me write some SQL queries? I have "
        "a table called 'orders' with columns order_id, customer_id, amount, "
        "order_date. I need: 1) total revenue per month, 2) top 10 customers by "
        "spend, 3) average order value. Thanks so much for your help!"
    ),
    (
        "Can you please help me understand how to implement a binary search tree "
        "in Python? I need insert, delete, search, and in-order traversal. Please "
        "make it a class with clean methods. I'm a beginner so please comment the "
        "code. Thank you!"
    ),
    (
        "I need to write a Terraform configuration that creates an AWS VPC with "
        "two public subnets, two private subnets, an internet gateway, a NAT "
        "gateway, and proper route tables. Could you also add tags for "
        "environment and project name? I want it to be re-usable with variables. "
        "Thanks a lot!"
    ),
    (
        "Hey, I'm building a REST API with FastAPI and I need an endpoint that "
        "accepts a file upload, validates that it's a PDF under 10 MB, saves it "
        "to disk with a unique filename, and returns the file path. Please add "
        "proper error handling and Pydantic response models. Thanks!"
    ),
    (
        "I want to create a Python script that reads a log file, extracts all "
        "lines with ERROR or WARNING level, groups them by date, counts "
        "occurrences, and writes a summary report as a markdown file. The log "
        "format is '2024-01-15 10:30:45 [ERROR] message'. Could you please "
        "write this for me? I want good error handling too."
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prompt optimizer")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--adapter", type=str, default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    from src.evaluation.metrics import evaluate_batch, print_eval_table
    from src.inference.engine import PromptOptimizer

    adapter_path = Path(args.adapter) if args.adapter else None
    engine = PromptOptimizer(cfg, adapter_path=adapter_path)

    print("Generating optimised prompts for evaluation …\n")
    pairs: list[tuple[str, str]] = []
    for raw in _EVAL_PROMPTS:
        optimized = engine.optimize(raw)
        pairs.append((raw, optimized))
        print(f"  ✓ processed {len(pairs)}/{len(_EVAL_PROMPTS)}")

    results = evaluate_batch(
        pairs,
        engine.tokenizer,
        max_token_threshold=cfg.evaluation.max_token_threshold,
    )
    print()
    print_eval_table(results)


if __name__ == "__main__":
    main()
