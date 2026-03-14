"""Fine-tuning script – LoRA / QLoRA with SFTTrainer.

This module encapsulates:
- Model + tokenizer loading with 4-bit quantisation
- LoRA adapter configuration
- Dataset formatting via the tokenizer's chat template
- SFTTrainer initialisation and training loop
- Checkpoint & adapter saving
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
from datasets import DatasetDict
from peft import LoraConfig as PeftLoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTTrainer, SFTConfig

from src.config import Config, PROJECT_ROOT
from src.dataset.formatter import get_formatting_fn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hardware helpers
# ---------------------------------------------------------------------------

def _resolve_dtype(name: str) -> torch.dtype:
    """Map a config string to a concrete torch dtype."""
    mapping = {"float16": torch.float16, "bfloat16": torch.bfloat16}
    if name == "auto":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    return mapping.get(name, torch.float16)


def _detect_fp16_bf16(cfg: Config) -> tuple[bool, bool]:
    """Return (fp16, bf16) booleans depending on hardware + config."""
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return False, True
        return True, False
    # CPU-only – disable both
    return False, False


# ---------------------------------------------------------------------------
# Model / tokenizer loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(cfg: Config):
    """Load quantised base model and tokenizer."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.quantization.load_in_4bit,
        bnb_4bit_quant_type=cfg.quantization.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=_resolve_dtype(cfg.quantization.bnb_4bit_compute_dtype),
        bnb_4bit_use_double_quant=cfg.quantization.bnb_4bit_use_double_quant,
    )

    logger.info("Loading model: %s", cfg.model.name)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=cfg.model.trust_remote_code,
        dtype=_resolve_dtype(cfg.model.torch_dtype),
    )
    model = prepare_model_for_kbit_training(model)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    # Ensure pad token exists (many models lack one)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    return model, tokenizer


# ---------------------------------------------------------------------------
# LoRA setup
# ---------------------------------------------------------------------------

def build_lora_config(cfg: Config) -> PeftLoraConfig:
    return PeftLoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        target_modules=cfg.lora.target_modules,
        bias=cfg.lora.bias,
        task_type=cfg.lora.task_type,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    cfg: Config,
    dataset: DatasetDict,
    resume_from_checkpoint: Optional[str] = None,
    cw_alpha: float = 0.0,
    sem_beta: float = 0.0,
) -> None:
    """Run the full fine-tuning pipeline.

    Args:
        cw_alpha: If > 0, use Compression-Weighted SFT (CW-SFT) where
            training examples are sampled proportionally to their
            compression ratio raised to this exponent.
        sem_beta: If > 0 (requires cw_alpha > 0), additionally weight by
            semantic similarity^sem_beta, implementing the dual-objective
            loss: w_i = compression_ratio^alpha × semantic_sim^beta.
            This is the formal optimization objective that distinguishes
            CW-SFT from simple SFT (reviewer “secret sauce”).
    """

    model, tokenizer = load_model_and_tokenizer(cfg)
    lora_cfg = build_lora_config(cfg)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    fp16, bf16 = _detect_fp16_bf16(cfg)
    output_dir = str(PROJECT_ROOT / cfg.training.output_dir)

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        warmup_steps=50,
        max_grad_norm=1.0,
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        logging_steps=cfg.training.logging_steps,
        save_strategy=cfg.training.save_strategy,
        save_total_limit=cfg.training.save_total_limit,
        eval_strategy="epoch",
        fp16=fp16,
        bf16=bf16,
        gradient_checkpointing=cfg.training.gradient_checkpointing,
        optim=cfg.training.optim,
        report_to=cfg.training.report_to,
        seed=cfg.training.seed,
        remove_unused_columns=False,
        dataset_text_field="text",
        max_length=cfg.training.max_seq_length,
        packing=False,
    )

    # Pre-compute compression weights before formatting removes columns
    compression_weights = None
    if cw_alpha > 0:
        from src.training.cw_trainer import compute_compression_weights, compute_dual_weights
        if sem_beta > 0:
            compression_weights = compute_dual_weights(
                dataset["train"], alpha=cw_alpha, beta=sem_beta
            )
            logger.info(
                "Dual-objective CW-SFT: α=%.2f β=%.2f, %d weights",
                cw_alpha, sem_beta, len(compression_weights),
            )
        else:
            compression_weights = compute_compression_weights(
                dataset["train"], alpha=cw_alpha
            )
            logger.info("CW-SFT enabled: α=%.2f, %d weights computed",
                         cw_alpha, len(compression_weights))

    # Format dataset via chat template
    formatting_fn = get_formatting_fn(tokenizer)
    train_ds = dataset["train"].map(formatting_fn)
    val_ds = dataset["validation"].map(formatting_fn) if "validation" in dataset else None

    # Choose trainer class
    if cw_alpha > 0:
        from src.training.cw_trainer import CompressionWeightedSFTTrainer
        trainer = CompressionWeightedSFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            cw_alpha=cw_alpha,
            sem_beta=sem_beta,
            compression_weights=compression_weights,
        )
    else:
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
        )

    logger.info("Starting training …")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # Save adapter
    adapter_dir = str(cfg.adapter_dir)
    logger.info("Saving LoRA adapter to %s", adapter_dir)
    Path(adapter_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    logger.info("Training complete.")
