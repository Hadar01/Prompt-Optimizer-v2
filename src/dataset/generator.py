"""Dataset generation, validation, and preparation pipeline.

Capabilities:
- Generate a synthetic dataset from built-in seed examples.
- Load external JSONL / JSON files if provided.
- Validate, clean, and split into train / val.
- Format using the model tokenizer's chat template.
- Save training-ready JSONL to the data directory.
"""

from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Optional

from datasets import Dataset, DatasetDict

from src.config import Config, PROJECT_ROOT
from src.dataset.seeds import SEED_EXAMPLES

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Synthetic expansion helpers
# ---------------------------------------------------------------------------

# Filler phrases injected into sloppy prompts during synthesis
_FILLERS = [
    "Could you please help me with ",
    "Hey, I was wondering if you could ",
    "Hi! I really need help. ",
    "Thanks so much in advance! ",
    "I would really appreciate it if you could ",
    "So basically what I need is ",
    "I've been struggling with this – ",
    "Sorry if this is a dumb question, but ",
    "Would you mind helping me with ",
    "This is urgent, please help: ",
    "I've spent hours on this already. ",
    "I know this might be simple but ",
    "Can someone please just help me with ",
    "I'm a beginner so please bear with me. ",
    "Long story short, ",
    "Not sure if I'm explaining this right but ",
    "Thanks in advance for your patience! ",
    "I really hope you can help. ",
    "This has been driving me crazy: ",
    "Any help would be greatly appreciated! ",
]

# Trailing filler that gets appended
_TRAIL_FILLERS = [
    " I hope that makes sense. Let me know if you need more details!",
    " Please and thank you!",
    " Thanks so much, really appreciate it!",
    " I know that was a lot but any guidance would be amazing.",
    " Sorry for the long message, but I wanted to be thorough.",
    " Even a partial solution would help honestly.",
    " Also if there are any best practices I should know about, please share!",
    " I'd really like to understand this properly, not just get a quick fix.",
    " Let me know if I should provide more context!",
    " I'm on a deadline so any quick help would save my life!",
]

# Mid-sentence insertions
_MID_FILLERS = [
    "I'm not really sure about this part but ",
    "I think this is what I need but correct me if I'm wrong – ",
    "from what I've read online ",
    "based on some Stack Overflow answers I found ",
    "my coworker suggested I try this but ",
]

# Heavy padding sentences injected to dramatically inflate input length
_HEAVY_PADDING = [
    "I want to explain my full situation so you have all the context you need. ",
    "I've been working on this project for several weeks now and I've tried many different approaches. ",
    "Let me give you some background first so you understand why I need this. ",
    "I apologize for the long message but I want to make sure I'm being as clear as possible about what I need. ",
    "Before I get into the specifics, let me mention that I've already searched online and couldn't find a good answer. ",
    "I should also mention that I'm relatively new to this technology so please bear with me if some of my terminology is incorrect. ",
    "My team lead asked me to handle this and I want to make sure I do it right the first time. ",
    "I know there are probably multiple ways to do this but I'd like the most maintainable approach. ",
    "Feel free to ask me any clarifying questions if my explanation isn't clear enough. ",
    "I really appreciate you taking the time to read through all of this. ",
]


def _augment_instruction(text: str, rng: random.Random) -> str:
    """Augment an instruction with varied verbosity to create a synthetic variant."""
    strategy = rng.random()
    if strategy < 0.15:
        # Prepend filler
        filler = rng.choice(_FILLERS)
        return filler + text[0].lower() + text[1:]
    elif strategy < 0.30:
        # Append trailing filler
        trail = rng.choice(_TRAIL_FILLERS)
        return text.rstrip(". !") + "." + trail
    elif strategy < 0.45:
        # Both prepend and append
        filler = rng.choice(_FILLERS)
        trail = rng.choice(_TRAIL_FILLERS)
        return filler + text[0].lower() + text[1:].rstrip(". !") + "." + trail
    elif strategy < 0.55:
        # Insert mid-sentence filler after first sentence
        sentences = text.split(". ", 1)
        if len(sentences) > 1:
            mid = rng.choice(_MID_FILLERS)
            return sentences[0] + ". " + mid + sentences[1][0].lower() + sentences[1][1:]
        return rng.choice(_FILLERS) + text[0].lower() + text[1:]
    elif strategy < 0.65:
        # Duplicate a sentence for extra verbosity
        sentences = text.split(". ")
        if len(sentences) >= 2:
            dup_idx = rng.randint(0, len(sentences) - 1)
            paraphrase = "To rephrase that, " + sentences[dup_idx][0].lower() + sentences[dup_idx][1:]
            sentences.insert(dup_idx + 1, paraphrase)
            return ". ".join(sentences)
        return text + " " + rng.choice(_TRAIL_FILLERS).strip()
    elif strategy < 0.80:
        # HEAVY: prepend + 2-3 heavy padding sentences + append
        n_pad = rng.randint(2, 3)
        pads = rng.sample(_HEAVY_PADDING, min(n_pad, len(_HEAVY_PADDING)))
        filler = rng.choice(_FILLERS)
        trail = rng.choice(_TRAIL_FILLERS)
        return filler + "".join(pads) + text[0].lower() + text[1:].rstrip(". !") + "." + trail
    else:
        # EXTREME: wrap with padding + duplicate + mid-insert + trailing
        n_pad = rng.randint(2, 4)
        pads = rng.sample(_HEAVY_PADDING, min(n_pad, len(_HEAVY_PADDING)))
        filler = rng.choice(_FILLERS)
        trail = rng.choice(_TRAIL_FILLERS)
        sentences = text.split(". ")
        if len(sentences) >= 2:
            dup_idx = rng.randint(0, len(sentences) - 1)
            paraphrase = "To clarify, " + sentences[dup_idx][0].lower() + sentences[dup_idx][1:]
            sentences.insert(dup_idx + 1, paraphrase)
        body = ". ".join(sentences)
        return filler + "".join(pads) + body.rstrip(". !") + "." + trail


def generate_synthetic_dataset(
    n_augmented: int = 935,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Return seed examples plus light augmentations to bootstrap training.

    The augmentations only modify the *instruction* side so the compressed
    target stays fixed – this teaches the model to compress varied phrasings.
    Hard constraints (numbers, proper nouns, code identifiers) are wrapped in
    ``<keep>…</keep>`` tags so the model learns to preserve them verbatim.
    """
    rng = random.Random(seed)
    examples = list(SEED_EXAMPLES)  # originals
    for _ in range(n_augmented):
        base = rng.choice(SEED_EXAMPLES)
        examples.append(
            {
                "instruction": _augment_instruction(base["instruction"], rng),
                "output": base["output"],
            }
        )
    rng.shuffle(examples)
    logger.info("Generated %d synthetic examples (%d seeds + %d augmented).",
                len(examples), len(SEED_EXAMPLES), n_augmented)
    return examples


# ---------------------------------------------------------------------------
# Hard-constraint protection
# ---------------------------------------------------------------------------

# Regex patterns for tokens that must never be dropped during compression.
# Each entry is a (pattern, description) tuple.
_CONSTRAINT_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Numbers, decimals, percentages, currency amounts, and code-style values
    (re.compile(
        r"(?<!\w)"                    # not preceded by a word char
        r"(?:"
        r"\d+(?:[.,]\d+)*"           # integer or decimal: 42, 3.14, 1,000
        # Optional unit suffix — limited to common technical abbreviations to
        # avoid false positives on words like "for", "is", "in".
        r"(?:\s*%"                    # percentage
        r"|\s*(?:"
        r"ms|us|ns|s"                # time: milliseconds, microseconds, nanoseconds, seconds
        r"|kb|mb|gb|tb|pb"           # storage
        r"|hz|khz|mhz|ghz"           # frequency
        r"|px|pt|em|rem|vw|vh"       # CSS units
        r"|rpm|rps|req|qps|tps"      # throughput
        r"|fps|bps|kbps|mbps|gbps"   # rate
        r"|m|km|cm|mm|mi|ft|in"      # length
        r"|kg|mg|g|lb|oz"            # mass
        r"|°c|°f|k"                  # temperature
        r")(?!\w)"                   # not followed by word char (avoids "kbytes")
        r")?"
        r"|0x[0-9A-Fa-f]+"           # hex literals
        r"|\d+(?:\.\d+)?[eE][+-]?\d+" # scientific notation
        r")"
        r"(?!\w)"
    ), "number"),
    # Camel-case identifiers and SCREAMING_SNAKE constants (code symbols)
    (re.compile(
        r"\b(?:[A-Z][a-z]+){2,}\b"   # CamelCase (2+ components)
        r"|\b[A-Z]{2,}_[A-Z_]{2,}\b" # SCREAMING_SNAKE
    ), "code_identifier"),
    # dotted names: module.function, package.Class
    (re.compile(r"\b[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*){1,}\b"), "dotted_name"),
    # Proper nouns: Title Case words that appear mid-sentence.
    # Match capitalised words of length ≥ 4 at a word boundary.
    # We include multi-word proper names (e.g. "New York", "Amazon Web Services").
    # Note: this may occasionally tag sentence-opening words, which is acceptable
    # — tagging extra tokens is safer than missing critical named entities.
    (re.compile(
        r"\b[A-Z][a-z]{3,}"            # capital + 3+ lowercase letters
        r"(?:\s+[A-Z][a-z]+)*"         # optional additional name components
    ), "proper_noun"),
]

# Tag name used to mark hard constraints in training data
_KEEP_OPEN = "<keep>"
_KEEP_CLOSE = "</keep>"


def _protect_hard_constraints(text: str) -> str:
    """Wrap hard constraints in ``<keep>…</keep>`` tags.

    Scans *text* for numbers, code identifiers, dotted names, and proper
    nouns.  Each match is wrapped so the compression model learns that
    tagged tokens must be reproduced verbatim in the output.

    Overlapping or adjacent matches are merged to avoid double-tagging.
    Already-tagged spans are left intact.

    Args:
        text: Raw instruction string.

    Returns:
        Instruction string with hard constraints tagged.
    """
    # Collect all match intervals from every pattern
    intervals: list[tuple[int, int]] = []
    for pattern, _ in _CONSTRAINT_PATTERNS:
        for m in pattern.finditer(text):
            intervals.append((m.start(), m.end()))

    if not intervals:
        return text

    # Sort and merge overlapping / adjacent intervals
    intervals.sort()
    merged: list[tuple[int, int]] = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    # Rebuild string with tags inserted
    result: list[str] = []
    prev = 0
    for start, end in merged:
        result.append(text[prev:start])
        raw_span = text[start:end]       # original substring including any whitespace
        stripped = raw_span.strip()
        if stripped:
            # Preserve any leading whitespace before the tagged content
            lead = len(raw_span) - len(raw_span.lstrip())
            tail = len(raw_span) - len(raw_span.rstrip())
            if lead:
                result.append(raw_span[:lead])
            result.append(f"{_KEEP_OPEN}{stripped}{_KEEP_CLOSE}")
            if tail:
                result.append(raw_span[-tail:])
        prev = end
    result.append(text[prev:])
    return "".join(result)


# ---------------------------------------------------------------------------
# Validation & cleaning
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Basic whitespace normalisation."""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def validate_and_clean(
    records: list[dict[str, str]],
    protect_constraints: bool = True,
) -> list[dict[str, str]]:
    """Drop invalid records, normalise whitespace, and tag hard constraints.

    Args:
        records: Raw list of {instruction, output} dicts.
        protect_constraints: If True (default), wrap numbers, proper nouns,
            and code identifiers in ``<keep>`` tags so the model learns to
            preserve critical tokens verbatim.
    """
    valid: list[dict[str, str]] = []
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            logger.warning("Record %d is not a dict – skipping.", i)
            continue
        inst = rec.get("instruction", "").strip()
        out = rec.get("output", "").strip()
        if not inst or not out:
            logger.warning("Record %d has empty instruction or output – skipping.", i)
            continue
        inst = _clean_text(inst)
        out = _clean_text(out)
        if protect_constraints:
            inst = _protect_hard_constraints(inst)
        valid.append({"instruction": inst, "output": out})
    logger.info("Validation: %d / %d records passed.", len(valid), len(records))
    return valid


# ---------------------------------------------------------------------------
# External dataset loading
# ---------------------------------------------------------------------------

def load_external(path: Path) -> list[dict[str, str]]:
    """Load records from a JSONL or JSON file."""
    records: list[dict[str, str]] = []
    suffix = path.suffix.lower()
    with open(path, "r", encoding="utf-8") as fh:
        if suffix == ".jsonl":
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        elif suffix == ".json":
            data = json.load(fh)
            if isinstance(data, list):
                records = data
            else:
                raise ValueError("JSON file must contain a top-level list.")
        else:
            raise ValueError(f"Unsupported file extension: {suffix}")
    logger.info("Loaded %d external records from %s", len(records), path)
    return records


# ---------------------------------------------------------------------------
# Public pipeline entrypoint
# ---------------------------------------------------------------------------

def prepare_dataset(
    cfg: Config,
    external_path: Optional[Path] = None,
    n_augmented: int = 40,
) -> DatasetDict:
    """End-to-end dataset preparation.

    1. Generate synthetic examples (and/or load external data).
    2. Validate & clean.
    3. Split into train / val.
    4. Save JSONL files.
    5. Return a HF DatasetDict.
    """
    # Collect raw records
    records = generate_synthetic_dataset(n_augmented=n_augmented, seed=cfg.dataset.seed)
    if external_path and external_path.exists():
        records.extend(load_external(external_path))

    records = validate_and_clean(records)
    if cfg.dataset.max_samples:
        records = records[: cfg.dataset.max_samples]

    # Split
    rng = random.Random(cfg.dataset.seed)
    rng.shuffle(records)
    split_idx = max(1, int(len(records) * (1 - cfg.dataset.val_split)))
    train_records = records[:split_idx]
    val_records = records[split_idx:]
    logger.info("Split: %d train / %d val", len(train_records), len(val_records))

    # Save to disk
    processed = PROJECT_ROOT / cfg.dataset.processed_dir
    processed.mkdir(parents=True, exist_ok=True)
    for name, recs in [("train.jsonl", train_records), ("val.jsonl", val_records)]:
        out_path = processed / name
        with open(out_path, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info("Saved %s (%d records)", out_path, len(recs))

    # Build HF DatasetDict
    ds = DatasetDict(
        {
            "train": Dataset.from_list(train_records),
            "validation": Dataset.from_list(val_records),
        }
    )
    return ds
