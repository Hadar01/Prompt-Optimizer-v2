"""Compression-Weighted SFT Trainer (CW-SFT).

Implements the core algorithmic contribution: training examples are sampled
with probability proportional to their compression ratio, biasing the model
toward learning aggressive compression patterns.

This implicitly optimises the Information Bottleneck objective:

    argmax_{P_c}  E[L_task(M(P_c, x))] - λ ||P_c||

where sampling weight  w_i = (1 - |output_i| / |input_i|)^α  acts as an
implicit λ that gives higher-compression examples more gradient influence.

Hyperparameter α (cw_alpha) controls weighting strength:
  - α = 0  → uniform sampling (equivalent to standard SFT)
  - α = 1  → linear weighting by compression ratio
  - α = 2  → quadratic (default; strongly favours high-compression)
  - α > 3  → very aggressive; may ignore low-compression examples
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from trl import SFTTrainer

logger = logging.getLogger(__name__)


class CompressionWeightedSFTTrainer(SFTTrainer):
    """SFTTrainer with compression-ratio-weighted sampling.

    Higher compression training examples are sampled more frequently,
    teaching the model to favour aggressive compression.
    """

    def __init__(
        self,
        *args,
        cw_alpha: float = 2.0,
        compression_weights: Optional[list[float]] = None,
        **kwargs,
    ):
        """
        Args:
            cw_alpha: Exponent controlling weight sharpness. Higher = more
                aggressive weighting toward high-compression examples.
            compression_weights: Pre-computed per-example compression ratios
                (0 to 1). If None, weights are computed from instruction/output
                character lengths in the training dataset.
        """
        super().__init__(*args, **kwargs)
        self.cw_alpha = cw_alpha
        self._compression_weights = compression_weights
        logger.info("CW-SFT enabled: α=%.2f", cw_alpha)

    def get_train_dataloader(self) -> DataLoader:
        """Override to use WeightedRandomSampler based on compression ratios."""
        if self._compression_weights is not None:
            weights = self._compression_weights
        else:
            weights = self._compute_weights_from_dataset()

        # Apply alpha exponent
        sampling_weights = [max(w, 0.01) ** self.cw_alpha for w in weights]

        sampler = WeightedRandomSampler(
            weights=sampling_weights,
            num_samples=len(sampling_weights),
            replacement=True,
        )

        logger.info(
            "CW-SFT sampler: %d examples, weight range [%.4f, %.4f]",
            len(sampling_weights),
            min(sampling_weights),
            max(sampling_weights),
        )

        # Build dataloader with our sampler (replaces default shuffle)
        return DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=self.args.dataloader_drop_last,
        )

    def _compute_weights_from_dataset(self) -> list[float]:
        """Compute compression-ratio weights from instruction/output lengths."""
        dataset = self.train_dataset
        weights = []
        for i in range(len(dataset)):
            example = dataset[i]
            # Try to get original instruction/output lengths
            inst = example.get("instruction", "")
            out = example.get("output", "")
            if inst and out:
                ratio = 1.0 - (len(out) / len(inst))
                weights.append(max(ratio, 0.01))
            else:
                weights.append(0.5)  # default for formatted examples
        return weights


def compute_compression_weights(
    dataset,
    alpha: float = 2.0,
) -> list[float]:
    """Pre-compute compression weights for a dataset.

    Call this before training and pass the result to the trainer.
    This is preferred because the dataset still has instruction/output
    columns before formatting removes them.

    Args:
        dataset: HF Dataset with 'instruction' and 'output' columns.
        alpha: Weighting exponent.

    Returns:
        List of per-example weights.
    """
    weights = []
    for example in dataset:
        inst_len = len(example.get("instruction", ""))
        out_len = len(example.get("output", ""))
        if inst_len > 0:
            ratio = 1.0 - (out_len / inst_len)
            weights.append(max(ratio, 0.01) ** alpha)
        else:
            weights.append(0.5 ** alpha)
    return weights


def compute_dual_weights(
    dataset,
    alpha: float = 2.0,
    beta: float = 1.0,
    sbert_model_name: str = "all-MiniLM-L6-v2",
) -> list[float]:
    """Compression × Semantic-similarity dual-objective sampling weights.

    Implements the formal dual-objective loss the reviewer requires:

        L_total = α * TokenLength + β * (1 - SemanticSim) + CE

    Approximated via per-example sampling weights:

        w_i = compression_ratio_i^α × semantic_sim_i^β

    This biases the model toward examples that are simultaneously
    highly compressed AND semantically faithful — not just short.
    Setting β=0 reduces to standard CW-SFT (compression-only weighting).

    Args:
        dataset: HF Dataset with ’instruction’ and ‘output’ columns.
        alpha: Compression-ratio exponent (0 = unweighted, 2 = default).
        beta:  Semantic-similarity exponent (0 = ignore similarity).
        sbert_model_name: SBERT model for embedding similarity.

    Returns:
        List of per-example dual-objective weights.
    """
    # Load SBERT (or fall back to character trigram cosine)
    sbert = None
    try:
        from sentence_transformers import SentenceTransformer
        sbert = SentenceTransformer(sbert_model_name)
        logger.info("Dual-weight: SBERT loaded (%s)", sbert_model_name)
    except ImportError:
        logger.warning(
            "sentence-transformers not installed – semantic component of "
            "dual-objective will use character trigram cosine fallback."
        )

    import re
    from collections import Counter
    import numpy as np

    def _ngram_cosine(a: str, b: str, n: int = 3) -> float:
        def ngrams(t: str):
            return Counter(t.lower()[i: i + n] for i in range(len(t.lower()) - n + 1))
        va, vb = ngrams(a), ngrams(b)
        vocab = set(va) | set(vb)
        if not vocab:
            return 0.5
        arr_a = np.array([va.get(k, 0) for k in vocab], dtype=float)
        arr_b = np.array([vb.get(k, 0) for k in vocab], dtype=float)
        denom = np.linalg.norm(arr_a) * np.linalg.norm(arr_b)
        return float(np.dot(arr_a, arr_b) / denom) if denom > 0 else 0.5

    instructions = [ex.get("instruction", "") for ex in dataset]
    outputs = [ex.get("output", "") for ex in dataset]

    # Batch-encode with SBERT if available
    if sbert is not None and beta > 0:
        try:
            embs_i = sbert.encode(instructions, batch_size=64, show_progress_bar=False)
            embs_o = sbert.encode(outputs, batch_size=64, show_progress_bar=False)
            norms_i = np.linalg.norm(embs_i, axis=1, keepdims=True) + 1e-8
            norms_o = np.linalg.norm(embs_o, axis=1, keepdims=True) + 1e-8
            sims = np.sum(
                (embs_i / norms_i) * (embs_o / norms_o), axis=1
            ).tolist()
            logger.info("Dual-weight: SBERT similarity computed for %d examples",
                        len(sims))
        except Exception as exc:
            logger.warning("SBERT encoding failed (%s) – using trigram fallback", exc)
            sims = [_ngram_cosine(a, b) for a, b in zip(instructions, outputs)]
    else:
        if beta > 0:
            sims = [_ngram_cosine(a, b) for a, b in zip(instructions, outputs)]
        else:
            sims = [1.0] * len(instructions)   # ignored when beta=0

    weights = []
    for inst, out, sim in zip(instructions, outputs, sims):
        inst_len = len(inst)
        out_len = len(out)
        cr = max(1.0 - (out_len / inst_len), 0.01) if inst_len > 0 else 0.01
        w = (cr ** alpha) * (max(sim, 0.01) ** beta)
        weights.append(max(w, 1e-6))

    logger.info(
        "Dual-weight: alpha=%.2f beta=%.2f, weight range [%.4f, %.4f]",
        alpha, beta, min(weights), max(weights),
    )
    return weights
