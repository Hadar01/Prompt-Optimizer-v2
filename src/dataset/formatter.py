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
    "You are a prompt-compression specialist. Your ONLY job is to take a verbose, "
    "rambling user prompt and rewrite it as the shortest possible structured prompt "
    "that preserves every technical constraint and intent.\n\n"
    "RULES:\n"
    "1. REMOVE all filler, pleasantries, hedging, apologies, and repetition.\n"
    "2. USE terse labels: Role, Task, Requirements, Constraints, Output.\n"
    "3. USE shorthand: arrows (→), semicolons, slashes, numbered lists.\n"
    "4. NEVER add information that was not in the original prompt.\n"
    "5. TARGET at least 40% fewer tokens than the input.\n"
    "6. The compressed prompt must be immediately usable by another LLM."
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
