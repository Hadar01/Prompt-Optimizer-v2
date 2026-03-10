#!/usr/bin/env python3
"""Train the LoRA / QLoRA adapter.

Usage:
    python scripts/train.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Train prompt-optimizer adapter")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint dir")
    parser.add_argument("--cw-alpha", type=float, default=0.0,
                        help="CW-SFT alpha (0 = standard SFT, >0 = compression-weighted)")
    parser.add_argument("--sem-beta", type=float, default=0.0,
                        help=("Dual-objective semantic-similarity beta. "
                              "Requires --cw-alpha > 0. "
                              "w_i = compression_ratio^alpha x semantic_sim^beta"))
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    # Prepare dataset (reuses saved JSONL if present, otherwise generates)
    from src.config import PROJECT_ROOT
    from src.dataset.generator import prepare_dataset

    processed_dir = PROJECT_ROOT / cfg.dataset.processed_dir
    train_file = processed_dir / cfg.dataset.train_file
    if train_file.exists():
        from datasets import load_dataset
        ds = load_dataset(
            "json",
            data_files={
                "train": str(processed_dir / cfg.dataset.train_file),
                "validation": str(processed_dir / cfg.dataset.val_file),
            },
        )
    else:
        ds = prepare_dataset(cfg)

    from src.training.train import train

    train(cfg, ds, resume_from_checkpoint=args.resume,
          cw_alpha=args.cw_alpha, sem_beta=args.sem_beta)


if __name__ == "__main__":
    main()
