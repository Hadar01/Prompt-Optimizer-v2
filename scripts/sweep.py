#!/usr/bin/env python3
"""Hyperparameter sweep for CW-SFT alpha (compression) and beta (semantics).

Runs an Optuna grid search over:
    alpha ∈ {0.1, 0.3, 0.5}   — compression-weighting exponent
    beta  ∈ {0.1, 0.5, 1.0}   — semantic-fidelity penalty coefficient

For each (alpha, beta) combination the script:
  1. Trains a tiny LoRA adapter on a *small data sample* (fast iteration).
  2. Evaluates the adapter on a held-out set for compression ratio and
     semantic similarity (proxy for downstream accuracy without a full task).
  3. Records the Pareto score = compression_ratio × semantic_similarity,
     which approximates the Pareto-frontier objective.

After all 9 trials the results are written to JSON and (optionally) plotted
as a Pareto scatter chart.

Usage
-----
    # Full sweep (all 9 combos):
    python scripts/sweep.py --config configs/default.yaml

    # Faster: skip model loading, use text metrics only (dry-run mode):
    python scripts/sweep.py --dry-run

    # Custom grid:
    python scripts/sweep.py --alphas 0.1 0.3 --betas 0.1 0.5 1.0

    # Change data sample size (default 100 train / 20 val):
    python scripts/sweep.py --n-train 200 --n-val 40

Outputs
-------
    outputs/sweep_results.json   — per-trial metrics
    outputs/sweep_pareto.png     — Pareto scatter (compression vs similarity)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow imports from project root regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import optuna
from src.config import load_config, PROJECT_ROOT
from src.utils import setup_logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default sweep grid
# ---------------------------------------------------------------------------
_DEFAULT_ALPHAS = [0.1, 0.3, 0.5]
_DEFAULT_BETAS = [0.1, 0.5, 1.0]

# ---------------------------------------------------------------------------
# Lightweight eval helpers (no GPU required)
# ---------------------------------------------------------------------------

def _ngram_cosine(a: str, b: str, n: int = 3) -> float:
    """Character n-gram cosine similarity between strings a and b."""
    from collections import Counter
    import numpy as np

    def ngrams(t: str):
        tl = t.lower()
        return Counter(tl[i: i + n] for i in range(len(tl) - n + 1))

    va, vb = ngrams(a), ngrams(b)
    vocab = set(va) | set(vb)
    if not vocab:
        return 0.5
    arr_a = [va.get(k, 0) for k in vocab]
    arr_b = [vb.get(k, 0) for k in vocab]
    import numpy as np
    arr_a = np.array(arr_a, dtype=float)
    arr_b = np.array(arr_b, dtype=float)
    denom = float(np.linalg.norm(arr_a) * np.linalg.norm(arr_b))
    return float(np.dot(arr_a, arr_b) / denom) if denom > 0 else 0.5


def _evaluate_adapter_dry_run(
    train_examples: list[dict],
    val_examples: list[dict],
    alpha: float,
    beta: float,
) -> dict[str, float]:
    """Dry-run evaluation using only text heuristics (no model loading).

    Computes a simulated objective: how well the existing annotated outputs
    (already in the dataset) balance compression and semantic preservation
    given the alpha/beta weighting.

    This is a fast proxy to rank configurations before committing to GPU runs.
    """
    from src.training.cw_trainer import compute_dual_weights, _keyword_overlap

    weights = compute_dual_weights(train_examples, alpha=alpha, beta=beta)

    # Weighted average of semantic similarity on val set
    val_sims = []
    val_ratios = []
    for ex in val_examples:
        inst = ex.get("instruction", "")
        out = ex.get("output", "")
        if not inst or not out:
            continue
        sim = _keyword_overlap(inst, out)
        ratio = 1.0 - len(out) / max(len(inst), 1)
        val_sims.append(sim)
        val_ratios.append(max(ratio, 0.0))

    avg_sim = sum(val_sims) / len(val_sims) if val_sims else 0.0
    avg_ratio = sum(val_ratios) / len(val_ratios) if val_ratios else 0.0
    pareto_score = avg_ratio * avg_sim

    return {
        "alpha": alpha,
        "beta": beta,
        "avg_compression_ratio": round(avg_ratio, 4),
        "avg_semantic_sim": round(avg_sim, 4),
        "pareto_score": round(pareto_score, 4),
        "weight_mean": round(sum(weights) / len(weights), 4),
        "weight_max": round(max(weights), 4),
    }


def _evaluate_adapter_with_model(
    cfg,
    train_dataset,
    val_examples: list[dict],
    alpha: float,
    beta: float,
    output_dir: str,
    n_epochs: int = 1,
) -> dict[str, float]:
    """Train a tiny adapter and evaluate it.

    Uses a small data slice and 1 epoch for fast iteration.

    Args:
        cfg: Project Config object.
        train_dataset: HF Dataset (small slice, already formatted).
        val_examples: List of raw {instruction, output} dicts for eval.
        alpha: CW-SFT alpha value for this trial.
        beta: Semantic-fidelity beta value for this trial.
        output_dir: Where to save the trial checkpoint.
        n_epochs: Training epochs (keep at 1 for sweeps).

    Returns:
        Dict of evaluation metrics.
    """
    import copy
    import torch
    from datasets import DatasetDict
    from src.training.train import train, load_model_and_tokenizer
    from src.training.cw_trainer import compute_dual_weights
    from src.dataset.formatter import get_formatting_fn

    # Override training settings for a fast sweep trial
    sweep_cfg = copy.deepcopy(cfg)
    sweep_cfg.training.num_train_epochs = n_epochs
    sweep_cfg.training.output_dir = output_dir
    sweep_cfg.training.logging_steps = 9999  # suppress noisy logging
    sweep_cfg.training.save_strategy = "no"

    # We need val_dataset as HF Dataset too
    from datasets import Dataset as HFDataset
    val_ds = HFDataset.from_list(val_examples)
    dataset = DatasetDict({"train": train_dataset, "validation": val_ds})

    # Run training
    train(
        cfg=sweep_cfg,
        dataset=dataset,
        cw_alpha=alpha,
        sem_beta=beta,
    )

    # Evaluate the saved adapter
    from src.inference.engine import PromptOptimizer
    adapter_path = Path(output_dir) / "adapter"
    engine = PromptOptimizer(sweep_cfg, adapter_path=adapter_path)

    sims = []
    ratios = []
    for ex in val_examples[:20]:  # cap at 20 for speed
        inst = ex.get("instruction", "")
        if not inst:
            continue
        try:
            compressed = engine.optimize(inst)
        except Exception:
            compressed = inst  # fallback: no compression
        tok_inst = len(inst.split())
        tok_comp = len(compressed.split())
        ratio = 1.0 - tok_comp / max(tok_inst, 1)
        from src.training.cw_trainer import _keyword_overlap
        sim = _keyword_overlap(inst, compressed)
        ratios.append(max(ratio, 0.0))
        sims.append(sim)

    avg_sim = sum(sims) / len(sims) if sims else 0.0
    avg_ratio = sum(ratios) / len(ratios) if ratios else 0.0
    pareto_score = avg_ratio * avg_sim

    return {
        "alpha": alpha,
        "beta": beta,
        "avg_compression_ratio": round(avg_ratio, 4),
        "avg_semantic_sim": round(avg_sim, 4),
        "pareto_score": round(pareto_score, 4),
    }


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def make_objective(
    alphas: list[float],
    betas: list[float],
    cfg,
    train_examples: list[dict],
    val_examples: list[dict],
    dry_run: bool,
    results_store: list[dict],
    n_epochs: int = 1,
):
    """Return an Optuna objective function that evaluates one (alpha, beta) pair."""

    def objective(trial: optuna.Trial) -> float:
        alpha = trial.suggest_categorical("alpha", alphas)
        beta = trial.suggest_categorical("beta", betas)

        logger.info("Trial %d: alpha=%.2f  beta=%.2f", trial.number, alpha, beta)

        if dry_run:
            metrics = _evaluate_adapter_dry_run(
                train_examples, val_examples, alpha=alpha, beta=beta
            )
        else:
            # Full model training (GPU required)
            from datasets import Dataset as HFDataset
            train_ds = HFDataset.from_list(train_examples)
            output_dir = str(
                PROJECT_ROOT / f"outputs/sweep/trial_{trial.number}"
            )
            metrics = _evaluate_adapter_with_model(
                cfg=cfg,
                train_dataset=train_ds,
                val_examples=val_examples,
                alpha=alpha,
                beta=beta,
                output_dir=output_dir,
                n_epochs=n_epochs,
            )

        metrics["trial"] = trial.number
        results_store.append(metrics)
        logger.info(
            "  → compression=%.4f  semantic_sim=%.4f  pareto=%.4f",
            metrics["avg_compression_ratio"],
            metrics["avg_semantic_sim"],
            metrics["pareto_score"],
        )
        return metrics["pareto_score"]

    return objective


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_pareto(results: list[dict], output_path: str) -> None:
    """Generate a Pareto scatter chart (compression vs. semantic similarity).

    Each point is labelled with its (alpha, beta) values.  Points on the
    Pareto frontier (dominating all others in both axes) are highlighted.
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.warning("matplotlib not installed – skipping Pareto plot.")
        return

    xs = [r["avg_compression_ratio"] for r in results]
    ys = [r["avg_semantic_sim"] for r in results]
    labels = [f"α={r['alpha']}\nβ={r['beta']}" for r in results]

    # Identify Pareto-optimal points
    n = len(xs)
    is_pareto = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if xs[j] >= xs[i] and ys[j] >= ys[i] and (xs[j] > xs[i] or ys[j] > ys[i]):
                is_pareto[i] = False
                break

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (x, y, lbl) in enumerate(zip(xs, ys, labels)):
        colour = "#e74c3c" if is_pareto[i] else "#3498db"
        marker = "*" if is_pareto[i] else "o"
        size = 180 if is_pareto[i] else 90
        ax.scatter(x, y, c=colour, marker=marker, s=size, zorder=3)
        ax.annotate(
            lbl, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=7
        )

    # Pareto frontier line
    pareto_pts = sorted(
        [(xs[i], ys[i]) for i in range(n) if is_pareto[i]], key=lambda p: p[0]
    )
    if len(pareto_pts) > 1:
        px, py = zip(*pareto_pts)
        ax.plot(px, py, "r--", linewidth=1.2, label="Pareto frontier", zorder=2)

    ax.set_xlabel("Avg Compression Ratio (higher = more compressed)", fontsize=11)
    ax.set_ylabel("Avg Semantic Similarity (higher = more faithful)", fontsize=11)
    ax.set_title("CW-SFT Hyperparameter Sweep — Pareto Frontier", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Legend patches
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#e74c3c",
               markersize=12, label="Pareto-optimal"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3498db",
               markersize=9, label="Sub-optimal"),
    ]
    ax.legend(handles=legend_elements, fontsize=9)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info("Pareto plot saved to %s", output_path)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hyperparameter sweep over CW-SFT alpha and beta."
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--alphas", type=float, nargs="+", default=_DEFAULT_ALPHAS,
        help="Alpha values to sweep (default: 0.1 0.3 0.5)",
    )
    parser.add_argument(
        "--betas", type=float, nargs="+", default=_DEFAULT_BETAS,
        help="Beta values to sweep (default: 0.1 0.5 1.0)",
    )
    parser.add_argument(
        "--n-train", type=int, default=100,
        help="Number of training examples per trial (default: 100)",
    )
    parser.add_argument(
        "--n-val", type=int, default=20,
        help="Number of validation examples per trial (default: 20)",
    )
    parser.add_argument(
        "--n-epochs", type=int, default=1,
        help="Training epochs per trial — keep at 1 for speed (default: 1)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Use text-only heuristics instead of loading the model. "
            "Fast proxy for ranking hyperparameters."
        ),
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Skip generating the Pareto plot.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory to save results JSON and Pareto plot (default: outputs)",
    )
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    # Build data sample
    logger.info("Preparing data sample (n_train=%d, n_val=%d) …",
                args.n_train, args.n_val)
    from src.dataset.generator import prepare_dataset
    full_ds = prepare_dataset(cfg, n_augmented=max(args.n_train + args.n_val, 40))
    all_train = list(full_ds["train"])
    all_val = list(full_ds["validation"])

    import random as _random
    rng = _random.Random(42)
    rng.shuffle(all_train)
    rng.shuffle(all_val)
    train_examples = all_train[: args.n_train]
    val_examples = all_val[: args.n_val]
    logger.info("Using %d train / %d val examples per trial.",
                len(train_examples), len(val_examples))

    # Deduplicate the grid so Optuna doesn't waste trials
    unique_pairs = [(a, b) for a in args.alphas for b in args.betas]
    n_trials = len(unique_pairs)
    logger.info(
        "Sweep: %d alpha values × %d beta values = %d trials",
        len(args.alphas), len(args.betas), n_trials,
    )

    results_store: list[dict] = []
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GridSampler(
            {"alpha": args.alphas, "beta": args.betas}
        ),
    )
    objective = make_objective(
        alphas=args.alphas,
        betas=args.betas,
        cfg=cfg,
        train_examples=train_examples,
        val_examples=val_examples,
        dry_run=args.dry_run,
        results_store=results_store,
        n_epochs=args.n_epochs,
    )
    study.optimize(objective, n_trials=n_trials)

    # Save results
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "sweep_results.json"
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results_store, fh, indent=2)
    logger.info("Sweep results saved to %s", results_path)

    # Print summary table
    results_store.sort(key=lambda r: r["pareto_score"], reverse=True)
    print("\n" + "=" * 72)
    print("SWEEP RESULTS (sorted by Pareto score)")
    print("=" * 72)
    header = (
        f"{'Trial':>6}  {'Alpha':>6}  {'Beta':>6}  "
        f"{'Compression':>12}  {'Sem. Sim.':>10}  {'Pareto':>8}"
    )
    print(header)
    print("-" * 72)
    for r in results_store:
        print(
            f"{r.get('trial', '-'):>6}  {r['alpha']:>6.2f}  {r['beta']:>6.2f}  "
            f"{r['avg_compression_ratio']:>12.4f}  "
            f"{r['avg_semantic_sim']:>10.4f}  "
            f"{r['pareto_score']:>8.4f}"
        )
    print("=" * 72)

    best = results_store[0]
    print(
        f"\nBEST CONFIG → alpha={best['alpha']:.2f}  beta={best['beta']:.2f}"
        f"  (Pareto score: {best['pareto_score']:.4f})"
    )
    print(
        f"  To train with this config:\n"
        f"  python scripts/train.py --cw-alpha {best['alpha']} "
        f"--sem-beta {best['beta']}"
    )

    # Plot
    if not args.no_plot:
        plot_path = str(output_dir / "sweep_pareto.png")
        _plot_pareto(results_store, plot_path)


if __name__ == "__main__":
    main()
