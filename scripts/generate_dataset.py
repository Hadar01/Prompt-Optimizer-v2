#!/usr/bin/env python3
"""Generate / prepare the training dataset.

Usage:
    python scripts/generate_dataset.py [--config configs/default.yaml] [--external data/raw/extra.jsonl]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate prompt-optimizer dataset")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--external", type=str, default=None, help="External JSONL/JSON file")
    parser.add_argument("--n-augmented", type=int, default=1200, help="Number of augmented examples")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    from src.dataset.generator import prepare_dataset

    ext_path = Path(args.external) if args.external else None
    ds = prepare_dataset(cfg, external_path=ext_path, n_augmented=args.n_augmented)
    print(f"\nDataset ready: {ds}")


if __name__ == "__main__":
    main()
