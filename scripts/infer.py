#!/usr/bin/env python3
"""Run inference with the trained adapter.

Usage:
    python scripts/infer.py "Your verbose prompt here"
    python scripts/infer.py --interactive
    python scripts/infer.py --config configs/default.yaml "prompt text"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.utils import setup_logging

# Quick sample prompts for testing when no input is provided
_TEST_PROMPTS = [
    (
        "Hey, can you please write a Python function that takes a list of "
        "dictionaries and groups them by a specific key? I need it to be "
        "efficient and handle missing keys gracefully. Also please add type "
        "hints. Thanks so much!"
    ),
    (
        "I'm trying to set up CI/CD for my Node.js project using GitHub "
        "Actions. I need it to run tests, lint the code, build the project, "
        "and deploy to AWS S3 if it's the main branch. Could you write the "
        "YAML workflow file? I've never done this before so please make it "
        "complete."
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prompt optimizer – inference")
    parser.add_argument("prompt", nargs="?", default=None, help="Raw prompt to optimize")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--adapter", type=str, default=None, help="Path to adapter dir")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    parser.add_argument("--interactive", action="store_true", help="Enter interactive mode")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    from src.evaluation.metrics import compute_metrics
    from src.inference.engine import PromptOptimizer

    adapter_path = Path(args.adapter) if args.adapter else None
    engine = PromptOptimizer(cfg, adapter_path=adapter_path)

    gen_kwargs = {
        k: v
        for k, v in {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
        }.items()
        if v is not None
    }

    def _run(prompt: str) -> None:
        optimized = engine.optimize(prompt, **gen_kwargs)
        m = compute_metrics(prompt, optimized, engine.tokenizer)
        print("\n─── Original ───")
        print(prompt)
        print("\n─── Optimized ───")
        print(optimized)
        print(f"\nTokens: {m.original_tokens} → {m.optimized_tokens} "
              f"(saved {m.tokens_saved}, {m.percent_reduction:.1f}% reduction)")

    if args.interactive:
        print("Interactive mode – type 'quit' to exit.\n")
        while True:
            try:
                raw = input("Enter prompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if raw.lower() in ("quit", "exit", "q"):
                break
            if raw:
                _run(raw)
    elif args.prompt:
        _run(args.prompt)
    else:
        print("No prompt provided – running test samples.\n")
        for prompt in _TEST_PROMPTS:
            _run(prompt)
            print()


if __name__ == "__main__":
    main()
