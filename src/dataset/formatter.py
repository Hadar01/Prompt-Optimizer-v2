"""Format dataset examples into chat-template-compatible messages.

This module bridges raw {instruction, output} pairs and the tokenizer's
``apply_chat_template`` method so that the resulting text is compatible with
modern chat models such as Llama-3-Instruct and Mistral-Instruct.
"""

from __future__ import annotations

import logging
from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

SYSTEM_MESSAGE = (
    "You are an extreme prompt-compression engine. Rewrite the user's verbose prompt "
    "into the shortest possible structured prompt that preserves ALL technical "
    "constraints and intent. Be ruthlessly concise.\n\n"
    "RULES:\n"
    "1. DELETE every filler word, pleasantry, hedging phrase, apology, and repetition.\n"
    "2. USE terse labels: Task, Stack, Input, Output, Constraints.\n"
    "3. USE shorthand: arrows (→), semicolons, slashes, numbered lists, abbreviations.\n"
    "4. MERGE related sentences into single dense lines.\n"
    "5. NEVER add information not in the original prompt.\n"
    "6. ALWAYS produce at least 40% fewer tokens than the input—aim for 50%+.\n"
    "7. The compressed prompt must be immediately usable by another LLM.\n"
    "8. Even short prompts must be compressed—strip ALL fluff, no exceptions.\n"
    "9. PRESERVE all numbers, formulas, equations, variable names, units, and "
    "quantitative constraints EXACTLY as given—never round, drop, or rephrase them.\n"
    "10. PRESERVE all proper nouns, dates, named entities, and domain-specific "
    "terminology—compress the framing, not the facts.\n"
    "11. Any token wrapped in <keep>…</keep> tags MUST appear verbatim in your "
    "output—these are hard constraints that cannot be paraphrased or omitted. "
    "Drop the <keep> tags themselves; keep only the content inside them."
)


def build_chat_messages(example: dict[str, str]) -> list[dict[str, str]]:
    """Convert an {instruction, output} pair into a chat message list.

    Returns a list compatible with ``tokenizer.apply_chat_template``:
        [system, user, assistant]
    """
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["output"]},
    ]


def format_example_with_template(
    example: dict[str, str],
    tokenizer: PreTrainedTokenizerBase,
) -> str:
    """Return the fully-templated string for one training example.

    Uses the tokenizer's built-in chat template so the output automatically
    matches the expected format for the base model (Llama-3, Mistral, etc.).
    Falls back to a simple ``### Instruction / ### Response`` format when the
    tokenizer has no chat template.
    """
    messages = build_chat_messages(example)
    try:
        text: str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return text
    except Exception:
        # Fallback for tokenizers without a chat template
        logger.warning(
            "Tokenizer has no chat_template – using plain instruction format."
        )
        return (
            f"### System:\n{SYSTEM_MESSAGE}\n\n"
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['output']}"
        )


def get_formatting_fn(tokenizer: PreTrainedTokenizerBase):
    """Return a mapping function suitable for ``dataset.map(...)``."""

    def _fmt(example: dict[str, Any]) -> dict[str, str]:
        return {"text": format_example_with_template(example, tokenizer)}

    return _fmt
