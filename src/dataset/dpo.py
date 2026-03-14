"""Direct Preference Optimisation (DPO) dataset formatting.

Converts existing (instruction, output) pairs into DPO triplets of the form:

    {
        "prompt":   "<chat-template system+user turn>",
        "chosen":   "<balanced compression — semantically faithful>",
        "rejected": "<over-compressed output — drops critical information>",
    }

Background
----------
CW-SFT teaches the model to mimic one "gold" compressed output.  DPO teaches
the model to *actively prefer* balanced compressions over aggressive ones by
providing contrastive pairs.  The current CW-SFT model achieves ~14% accuracy
at 75% compression; its outputs become the "rejected" side.  A balanced
compression (output cleaned of over-compression artefacts) becomes "chosen".

Dataset construction strategy
------------------------------
1.  **Chosen** — the existing seed/annotated ``output`` column, which was
    written by humans to be semantically faithful.
2.  **Rejected** — an over-compressed variant produced by one of:
    a.  Aggressive character truncation (simulates the 14%-acc model).
    b.  Random keyword deletion (simulates dropping negatives, numbers).
    c.  A stored inference run from the over-trained adapter (best option,
        but requires running inference first).

Usage
-----
    from src.dataset.dpo import build_dpo_dataset
    dpo_ds = build_dpo_dataset(dataset["train"], tokenizer, strategy="truncate")
    # Then fine-tune with trl.DPOTrainer(model, dpo_ds, ...)
"""

from __future__ import annotations

import logging
import random
import re
from typing import Literal

from datasets import Dataset
from transformers import PreTrainedTokenizerBase

from src.dataset.formatter import SYSTEM_MESSAGE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rejected-sample generators
# ---------------------------------------------------------------------------

def _truncate_rejected(text: str, keep_fraction: float = 0.40) -> str:
    """Simulate over-compression by keeping only the first ``keep_fraction``
    of words.  This mirrors the aggressive 75%-compression behaviour seen in
    the failing CW-SFT run (α=2).

    Args:
        text: The "chosen" compressed prompt.
        keep_fraction: Fraction of tokens to retain (default: 40% → 60% cut).

    Returns:
        Aggressively truncated string.
    """
    words = text.split()
    n_keep = max(1, int(len(words) * keep_fraction))
    return " ".join(words[:n_keep])


def _keyword_drop_rejected(
    text: str,
    rng: random.Random,
    drop_rate: float = 0.35,
) -> str:
    """Simulate information-loss by randomly dropping words.

    Specifically targets numbers, negations, and proper nouns — the tokens
    whose loss is responsible for downstream task failures.

    Args:
        text: The "chosen" compressed prompt.
        rng: Seeded random state for reproducibility.
        drop_rate: Fraction of *content* words to drop (default 35%).

    Returns:
        Prompt with critical words randomly removed.
    """
    # Patterns for high-value tokens to preferentially drop
    _HIGH_VALUE = re.compile(
        r"\b(?:not|no|never|without|except|unless)\b"    # negations
        r"|\b\d+(?:[.,]\d+)*(?:\s*%|\s*[A-Za-z]{1,5})?\b"  # numbers+units
        r"|\b[A-Z][a-z]{3,}\b"                           # proper nouns
        r"|\b[A-Z]{2,}\b"                                # acronyms
    )

    words = text.split()
    result = []
    for word in words:
        # High-value tokens are dropped at 2× the base rate
        rate = drop_rate * 2 if _HIGH_VALUE.search(word) else drop_rate
        if rng.random() > rate:
            result.append(word)
    # Return original if we accidentally removed everything
    return " ".join(result) if result else text


def _build_rejected(
    chosen: str,
    strategy: Literal["truncate", "keyword_drop", "both"],
    rng: random.Random,
) -> str:
    """Generate a rejected (over-compressed) variant from *chosen*.

    Args:
        chosen: The high-quality compressed prompt (will be "chosen" in DPO).
        strategy: How to produce the rejected sample.
        rng: Random state.

    Returns:
        A degraded compression to use as the "rejected" sample.
    """
    if strategy == "truncate":
        return _truncate_rejected(chosen, keep_fraction=rng.uniform(0.30, 0.50))
    elif strategy == "keyword_drop":
        return _keyword_drop_rejected(chosen, rng, drop_rate=rng.uniform(0.25, 0.45))
    else:  # "both" — apply both transformations
        truncated = _truncate_rejected(chosen, keep_fraction=rng.uniform(0.40, 0.55))
        return _keyword_drop_rejected(truncated, rng, drop_rate=rng.uniform(0.20, 0.35))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_dpo_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    strategy: Literal["truncate", "keyword_drop", "both"] = "truncate",
    seed: int = 42,
    min_chosen_tokens: int = 10,
    max_chosen_tokens: int = 512,
) -> Dataset:
    """Convert an SFT dataset into DPO-formatted triplets.

    Each example ``{instruction, output}`` is expanded into::

        {
            "prompt":   chat-template formatted system+user turn,
            "chosen":   the existing ``output`` (semantically faithful),
            "rejected": a synthetically over-compressed variant,
        }

    The resulting dataset is ready for ``trl.DPOTrainer``.

    Args:
        dataset: HF Dataset with ``instruction`` and ``output`` columns.
        tokenizer: Tokenizer used to apply the chat template to the prompt.
        strategy: How to produce rejected samples — "truncate" (recommended
            for quick experiments), "keyword_drop", or "both".
        seed: Random seed for reproducibility.
        min_chosen_tokens: Skip examples where the chosen output is shorter
            than this (too little to make a meaningful preference pair).
        max_chosen_tokens: Skip examples longer than this to avoid padding
            issues.

    Returns:
        HF Dataset with columns: prompt, chosen, rejected.
    """
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    skipped = 0

    for example in dataset:
        instruction = example.get("instruction", "").strip()
        chosen = example.get("output", "").strip()
        if not instruction or not chosen:
            skipped += 1
            continue

        # Length gate
        chosen_words = len(chosen.split())
        if chosen_words < min_chosen_tokens:
            skipped += 1
            continue
        chosen_tok = len(tokenizer.encode(chosen, add_special_tokens=False))
        if chosen_tok > max_chosen_tokens:
            skipped += 1
            continue

        # Build the prompt (system + user turn, without assistant response)
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": instruction},
        ]
        try:
            prompt_str: str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            prompt_str = (
                f"### System:\n{SYSTEM_MESSAGE}\n\n"
                f"### Instruction:\n{instruction}\n\n"
                f"### Response:\n"
            )

        rejected = _build_rejected(chosen, strategy=strategy, rng=rng)

        # Sanity check: rejected must be strictly shorter than chosen
        if len(rejected.split()) >= len(chosen.split()):
            # If rejected isn't shorter, forcibly truncate
            rejected = _truncate_rejected(chosen, keep_fraction=0.40)

        rows.append({
            "prompt": prompt_str,
            "chosen": chosen,
            "rejected": rejected,
        })

    logger.info(
        "DPO dataset: %d triplets built, %d skipped (strategy=%s)",
        len(rows), skipped, strategy,
    )
    return Dataset.from_list(rows)


def save_dpo_dataset(dpo_dataset: Dataset, output_path: str) -> None:
    """Save a DPO dataset to a JSONL file.

    Args:
        dpo_dataset: Dataset returned by :func:`build_dpo_dataset`.
        output_path: Destination file path (e.g. ``data/processed/dpo.jsonl``).
    """
    import json
    from pathlib import Path

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for row in dpo_dataset:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("DPO dataset saved to %s (%d rows)", out, len(dpo_dataset))
