"""Token-counting, compression metrics, lightweight quality heuristics, and visualization."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Compression metrics
# ---------------------------------------------------------------------------

@dataclass
class CompressionMetrics:
    original_tokens: int
    optimized_tokens: int
    tokens_saved: int
    compression_ratio: float
    percent_reduction: float


def count_tokens(text: str, tokenizer: PreTrainedTokenizerBase) -> int:
    """Return the token count for *text* using the given tokenizer."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def compute_metrics(
    original: str,
    optimized: str,
    tokenizer: PreTrainedTokenizerBase,
) -> CompressionMetrics:
    """Compare token counts and return compression statistics."""
    orig_tok = count_tokens(original, tokenizer)
    opt_tok = count_tokens(optimized, tokenizer)
    saved = orig_tok - opt_tok
    ratio = opt_tok / orig_tok if orig_tok > 0 else 1.0
    pct = (saved / orig_tok * 100) if orig_tok > 0 else 0.0
    return CompressionMetrics(
        original_tokens=orig_tok,
        optimized_tokens=opt_tok,
        tokens_saved=saved,
        compression_ratio=round(ratio, 4),
        percent_reduction=round(pct, 2),
    )


# ---------------------------------------------------------------------------
# Heuristic quality checks
# ---------------------------------------------------------------------------

# Structural markers we expect in a well-compressed prompt
_STRUCTURE_KEYWORDS = [
    "role", "task", "constraints", "output", "format",
    "requirements", "goal", "style", "context",
]


def check_structure_present(optimized: str) -> bool:
    """Return True if at least one structural section marker is found."""
    lower = optimized.lower()
    return any(kw in lower for kw in _STRUCTURE_KEYWORDS)


def check_constraints_preserved(
    original: str,
    optimized: str,
    key_phrases: Optional[list[str]] = None,
) -> dict[str, bool]:
    """Check whether key phrases from the original survive in the output.

    If *key_phrases* is not supplied, a simple heuristic extracts short
    capitalised or technical-looking tokens from the original.
    """
    if key_phrases is None:
        # Heuristic: extract words that look like identifiers or tech terms
        key_phrases = re.findall(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b", original)  # CamelCase
        key_phrases += re.findall(r"\b[a-z_]{2,}\.[a-z_]+\b", original)  # dotted.names
        key_phrases = list(set(key_phrases))[:10]  # cap at 10
    result: dict[str, bool] = {}
    opt_lower = optimized.lower()
    for phrase in key_phrases:
        result[phrase] = phrase.lower() in opt_lower
    return result


def check_length_threshold(
    optimized: str,
    tokenizer: PreTrainedTokenizerBase,
    max_tokens: int = 300,
) -> bool:
    """Return True if the optimised prompt is within the token budget."""
    return count_tokens(optimized, tokenizer) <= max_tokens


# ---------------------------------------------------------------------------
# Semantic similarity
# ---------------------------------------------------------------------------

_sbert_model = None  # module-level singleton


def _get_sbert():
    """Lazily load Sentence-BERT (cached after first call).

    Returns the SentenceTransformer model, or None if the library is absent.
    """
    global _sbert_model
    if _sbert_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("SBERT model loaded (all-MiniLM-L6-v2)")
        except ImportError:
            _sbert_model = False  # sentinel: library unavailable
            logger.warning(
                "sentence-transformers not installed – semantic similarity will "
                "use character trigram cosine fallback. "
                "Install with: pip install sentence-transformers"
            )
    return _sbert_model if _sbert_model is not False else None


def _ngram_cosine(a: str, b: str, n: int = 3) -> Optional[float]:
    """Character n-gram cosine similarity – lightweight fallback."""
    try:
        import numpy as np
        from collections import Counter

        def ngrams(text: str) -> Counter:
            t = text.lower()
            return Counter(t[i: i + n] for i in range(len(t) - n + 1))

        va, vb = ngrams(a), ngrams(b)
        vocab = set(va) | set(vb)
        if not vocab:
            return None
        arr_a = np.array([va.get(k, 0) for k in vocab], dtype=float)
        arr_b = np.array([vb.get(k, 0) for k in vocab], dtype=float)
        denom = np.linalg.norm(arr_a) * np.linalg.norm(arr_b)
        return round(float(np.dot(arr_a, arr_b) / denom), 4) if denom else None
    except Exception:
        return None


def compute_semantic_similarity(original: str, optimized: str) -> Optional[float]:
    """Cosine similarity between *original* and *optimized* prompts.

    Uses Sentence-BERT (all-MiniLM-L6-v2) when the library is available,
    otherwise falls back to character trigram cosine similarity.  Returns a
    value in [0, 1] where 1.0 means identical meaning.
    """
    model = _get_sbert()
    if model is not None:
        try:
            import numpy as np
            embs = model.encode([original, optimized])
            denom = np.linalg.norm(embs[0]) * np.linalg.norm(embs[1]) + 1e-8
            return round(float(np.dot(embs[0], embs[1]) / denom), 4)
        except Exception:
            pass
    return _ngram_cosine(original, optimized)


def compute_prompt_perplexity(
    text: str,
    model,
    tokenizer: PreTrainedTokenizerBase,
) -> Optional[float]:
    """Per-token perplexity of *text* under *model* (lower = more natural/fluent).

    Measures whether the compressed prompt is well-formed and natural to the
    target LLM — a required metric for publication (Kill Shot #2 fix).
    The compressed prompt should have equal or lower perplexity than the
    original: if stripping verbosity produces a more natural instruction,
    the LLM assigns it higher likelihood.

    Returns exp(mean CE loss) or None on error.
    """
    try:
        import torch

        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        input_ids = inputs["input_ids"]
        if input_ids.shape[1] <= 1:
            return None
        with torch.inference_mode():
            outputs = model(input_ids, labels=input_ids)
            loss = outputs.loss  # mean CE loss across tokens
        return round(float(torch.exp(loss).item()), 4)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def evaluate_batch(
    pairs: list[tuple[str, str]],
    tokenizer: PreTrainedTokenizerBase,
    max_token_threshold: int = 300,
) -> list[dict]:
    """Evaluate a list of (original, optimized) pairs and return summary dicts."""
    results: list[dict] = []
    for original, optimized in pairs:
        m = compute_metrics(original, optimized, tokenizer)
        results.append(
            {
                "original_tokens": m.original_tokens,
                "optimized_tokens": m.optimized_tokens,
                "tokens_saved": m.tokens_saved,
                "compression_ratio": m.compression_ratio,
                "percent_reduction": m.percent_reduction,
                "semantic_similarity": compute_semantic_similarity(original, optimized),
                "has_structure": check_structure_present(optimized),
                "within_threshold": check_length_threshold(
                    optimized, tokenizer, max_token_threshold
                ),
            }
        )
    return results


def print_eval_table(results: list[dict]) -> None:
    """Print a formatted summary table to stdout."""
    has_sim = any(r.get("semantic_similarity") is not None for r in results)
    header = (
        f"{'#':>3}  {'Orig':>6}  {'Opt':>6}  {'Saved':>6}  "
        f"{'Ratio':>7}  {'%Red':>6}  {'Struct':>6}  {'InBudget':>8}"
    )
    if has_sim:
        header += f"  {'Sim':>6}"
    print(header)
    print("-" * len(header))
    for i, r in enumerate(results, 1):
        line = (
            f"{i:>3}  {r['original_tokens']:>6}  {r['optimized_tokens']:>6}  "
            f"{r['tokens_saved']:>6}  {r['compression_ratio']:>7.4f}  "
            f"{r['percent_reduction']:>5.1f}%  "
            f"{'  yes' if r['has_structure'] else '   no':>6}  "
            f"{'     yes' if r['within_threshold'] else '      no':>8}"
        )
        if has_sim:
            sim = r.get("semantic_similarity")
            line += f"  {sim:>6.4f}" if sim is not None else f"  {'N/A':>6}"
        print(line)
    # Averages
    n = len(results)
    if n:
        avg_saved = sum(r["tokens_saved"] for r in results) / n
        avg_pct = sum(r["percent_reduction"] for r in results) / n
        avail_sims = [r["semantic_similarity"] for r in results
                      if r.get("semantic_similarity") is not None]
        print("-" * len(header))
        avg_line = (f"{'AVG':>3}  {'':>6}  {'':>6}  {avg_saved:>6.1f}  "
                    f"{'':>7}  {avg_pct:>5.1f}%")
        if has_sim and avail_sims:
            avg_sim = sum(avail_sims) / len(avail_sims)
            avg_line += f"  {'':>6}  {'':>8}  {avg_sim:>6.4f}"
        print(avg_line)


# ---------------------------------------------------------------------------
# Visualization – compression charts
# ---------------------------------------------------------------------------

def generate_compression_chart(
    metrics: CompressionMetrics,
    title: str = "Token Compression Results",
) -> "matplotlib.figure.Figure":
    """Generate a bar chart comparing original vs optimized token counts.

    Returns a matplotlib Figure that can be passed directly to
    ``gr.Plot()`` in a Gradio UI.
    """
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend for server use
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # --- Colour palette ---
    colour_orig = "#5B8DEF"    # soft blue
    colour_opt = "#2ECC71"     # emerald green
    colour_saved = "#E74C3C"   # coral red for annotation

    categories = ["Original", "Optimized"]
    values = [metrics.original_tokens, metrics.optimized_tokens]
    colours = [colour_orig, colour_opt]

    bars = ax.bar(categories, values, color=colours, width=0.55,
                  edgecolor="white", linewidth=1.2, zorder=3)

    # Value labels on top of each bar
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            f"{val:,}",
            ha="center", va="bottom",
            fontsize=14, fontweight="bold", color="#2C3E50",
        )

    # "Saved" annotation with arrow
    ax.annotate(
        f"−{metrics.tokens_saved} tokens\n({metrics.percent_reduction:.1f}% reduction)",
        xy=(1, metrics.optimized_tokens),
        xytext=(1.45, (metrics.original_tokens + metrics.optimized_tokens) / 2),
        fontsize=11, fontweight="bold", color=colour_saved,
        ha="center", va="center",
        arrowprops=dict(
            arrowstyle="->", color=colour_saved, lw=2, connectionstyle="arc3,rad=0.2"
        ),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF5F5", edgecolor=colour_saved,
                  alpha=0.9),
    )

    # Styling
    ax.set_ylabel("Token Count", fontsize=12, fontweight="bold", color="#2C3E50")
    ax.set_title(title, fontsize=14, fontweight="bold", color="#2C3E50", pad=15)
    ax.set_ylim(0, max(values) * 1.25)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BDC3C7")
    ax.spines["bottom"].set_color("#BDC3C7")
    ax.tick_params(axis="both", colors="#7F8C8D", labelsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)

    fig.tight_layout()
    return fig


def generate_batch_compression_chart(
    results: list[dict],
    title: str = "Batch Token Compression Overview",
) -> "matplotlib.figure.Figure":
    """Generate a grouped bar chart for a batch of evaluated (original, optimized) pairs.

    Returns a matplotlib Figure suitable for saving or embedding.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    n = len(results)
    if n == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=14)
        return fig

    fig, ax = plt.subplots(figsize=(max(7, n * 1.4), 5))

    import numpy as np
    x = np.arange(n)
    width = 0.35

    orig_vals = [r["original_tokens"] for r in results]
    opt_vals = [r["optimized_tokens"] for r in results]

    bars_orig = ax.bar(x - width / 2, orig_vals, width, label="Original",
                       color="#5B8DEF", edgecolor="white", zorder=3)
    bars_opt = ax.bar(x + width / 2, opt_vals, width, label="Optimized",
                      color="#2ECC71", edgecolor="white", zorder=3)

    # Labels
    ax.set_xlabel("Sample #", fontsize=12, fontweight="bold")
    ax.set_ylabel("Token Count", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{i+1}" for i in range(n)])
    ax.legend(loc="upper right", fontsize=10)

    # Styling
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.tight_layout()
    return fig
