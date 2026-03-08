#!/usr/bin/env python3
"""Launch the Gradio UI.

Usage:
    python scripts/launch_ui.py [--config configs/default.yaml] [--share]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch prompt-optimizer UI")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    if args.share:
        cfg.ui.share = True

    from app.ui import launch

    launch(cfg)


if __name__ == "__main__":
    main()
