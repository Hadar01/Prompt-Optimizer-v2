"""Inference engine – load base model + LoRA adapter and generate optimised prompts.

Designed so that both the CLI script and the Gradio UI can reuse the same
``PromptOptimizer`` class without duplicating logic.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedTokenizerBase,
)

from src.config import Config, PROJECT_ROOT
from src.dataset.formatter import SYSTEM_MESSAGE

logger = logging.getLogger(__name__)


def _resolve_dtype(name: str) -> torch.dtype:
    """Map a config string to a concrete torch dtype."""
    mapping = {"float16": torch.float16, "bfloat16": torch.bfloat16}
    if name == "auto":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    return mapping.get(name, torch.float16)


class PromptOptimizer:
    """Wraps model loading and generation behind a simple API."""

    def __init__(self, cfg: Config, adapter_path: Optional[Path] = None):
        self.cfg = cfg
        self._adapter_path = adapter_path or cfg.adapter_dir
        self.model, self.tokenizer = self._load()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load(self):
        compute_dtype = _resolve_dtype(self.cfg.quantization.bnb_4bit_compute_dtype)
        model_dtype = _resolve_dtype(self.cfg.model.torch_dtype)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=self.cfg.quantization.load_in_4bit,
            bnb_4bit_quant_type=self.cfg.quantization.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=self.cfg.quantization.bnb_4bit_use_double_quant,
        )

        logger.info("Loading base model: %s", self.cfg.model.name)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.cfg.model.name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=self.cfg.model.trust_remote_code,
            dtype=model_dtype,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.model.name,
            trust_remote_code=self.cfg.model.trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        adapter = Path(self._adapter_path)
        if adapter.exists():
            logger.info("Loading LoRA adapter from %s", adapter)
            model = PeftModel.from_pretrained(base_model, str(adapter))
        else:
            logger.warning(
                "Adapter not found at %s – running base model only.", adapter
            )
            model = base_model

        model.eval()
        return model, tokenizer

    # ------------------------------------------------------------------
    # Prompt construction using chat template
    # ------------------------------------------------------------------
    def _build_input(self, raw_prompt: str) -> str:
        """Format the user prompt using the tokenizer's chat template."""
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": raw_prompt},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return (
                f"### System:\n{SYSTEM_MESSAGE}\n\n"
                f"### Instruction:\n{raw_prompt}\n\n"
                f"### Response:\n"
            )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def _generate_once(
        self,
        inputs: dict,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        do_sample: bool,
    ) -> str:
        """Run a single forward generation pass and return decoded text."""
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def optimize(
        self,
        raw_prompt: str,
        *,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        do_sample: Optional[bool] = None,
        best_of: int = 5,
    ) -> str:
        """Generate an optimised prompt from a raw user prompt.

        Uses best-of-N sampling: generates *best_of* candidates and returns
        the shortest one that achieves at least 10% compression.  Falls back
        to the shortest candidate that is shorter than input, then greedy.

        Generation parameters fall back to ``self.cfg.generation`` defaults
        when not explicitly provided.
        """
        gen = self.cfg.generation
        max_new_tokens = max_new_tokens or gen.max_new_tokens
        temperature = temperature if temperature is not None else gen.temperature
        top_p = top_p if top_p is not None else gen.top_p
        repetition_penalty = repetition_penalty or gen.repetition_penalty
        do_sample = do_sample if do_sample is not None else gen.do_sample

        input_text = self._build_input(raw_prompt)
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)
        input_len = len(self.tokenizer.encode(raw_prompt, add_special_tokens=False))

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
        )

        candidates: list[str] = []
        for _ in range(best_of):
            result = self._generate_once(inputs, **gen_kwargs)
            candidates.append(result)

        # Prefer candidates achieving ≥10% compression
        min_target = int(input_len * 0.9)
        strong = [
            c for c in candidates
            if len(self.tokenizer.encode(c, add_special_tokens=False)) <= min_target
        ]
        if strong:
            return min(strong, key=lambda c: len(self.tokenizer.encode(c, add_special_tokens=False)))

        # Fall back to any candidate shorter than input
        shorter = [
            c for c in candidates
            if len(self.tokenizer.encode(c, add_special_tokens=False)) < input_len
        ]
        if shorter:
            return min(shorter, key=lambda c: len(self.tokenizer.encode(c, add_special_tokens=False)))

        # Greedy fallback – disable sampling for a tighter output
        logger.debug("All %d candidates expanded; trying greedy fallback.", best_of)
        greedy = self._generate_once(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=repetition_penalty,
            do_sample=False,
        )
        greedy_len = len(self.tokenizer.encode(greedy, add_special_tokens=False))
        if greedy_len < input_len:
            return greedy

        # Last resort – return the shortest candidate regardless
        return min(candidates + [greedy], key=lambda c: len(self.tokenizer.encode(c, add_special_tokens=False)))


# ---------------------------------------------------------------------------
# Convenience function for one-off use
# ---------------------------------------------------------------------------

def optimize_prompt(
    raw_prompt: str,
    cfg: Optional[Config] = None,
    adapter_path: Optional[Path] = None,
) -> str:
    """Functional wrapper – loads the model once and returns the optimised prompt."""
    if cfg is None:
        from src.config import load_config
        cfg = load_config()
    engine = PromptOptimizer(cfg, adapter_path=adapter_path)
    return engine.optimize(raw_prompt)
