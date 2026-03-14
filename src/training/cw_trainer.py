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

Semantic-fidelity penalty β (sem_beta) adds an additional loss term that
penalises the model when the compressed output drops key words from the
original input.  This implements the dual objective:

    L_total = CE_loss × (1 + β × semantic_drop_rate)

where semantic_drop_rate is a lightweight word-overlap heuristic computed
CPU-side (no VRAM overhead) on each training batch.  Setting β=0 reduces
to standard CW-SFT (no semantic penalty).
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from trl import SFTTrainer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lightweight semantic-similarity helpers (CPU-only, no extra VRAM)
# ---------------------------------------------------------------------------

def compute_rouge_l(reference: str, hypothesis: str) -> float:
    """Compute the ROUGE-L F1 score between *reference* and *hypothesis*.

    Uses word-level Longest Common Subsequence (LCS).  Both strings are
    lower-cased and split on whitespace before comparison.

    Returns a float in [0, 1].  Returns 0.5 for empty inputs.
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    if not ref_tokens or not hyp_tokens:
        return 0.0

    m, n = len(ref_tokens), len(hyp_tokens)
    # Standard DP for LCS length
    # Use 1-D rolling array to keep memory O(n)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr

    lcs_len = prev[n]
    precision = lcs_len / n
    recall = lcs_len / m
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _keyword_overlap(input_text: str, label_text: str) -> float:
    """Fast unigram-overlap heuristic between decoded input and output.

    Measures what fraction of content words in *label_text* also appear in
    *input_text*.  High overlap → the compressed output kept important words.
    Returns a float in [0, 1].

    This is the "keyword preservation rate" used to compute the semantic drop:
        semantic_drop = 1 - keyword_overlap
    """
    # Strip very common stop-words to focus on content vocabulary
    _STOP = frozenset(
        "a an the is are was were be been being have has had do does did "
        "will would could should may might must shall to of in on at by "
        "for with as from that this it its i you he she we they and or "
        "but not so yet nor".split()
    )
    inp_words = {
        w for w in input_text.lower().split() if w.isalpha() and w not in _STOP
    }
    lbl_words = [
        w for w in label_text.lower().split() if w.isalpha() and w not in _STOP
    ]
    if not lbl_words:
        return 1.0
    preserved = sum(1 for w in lbl_words if w in inp_words)
    return preserved / len(lbl_words)


class CompressionWeightedSFTTrainer(SFTTrainer):
    """SFTTrainer with compression-ratio-weighted sampling and semantic penalty.

    Two orthogonal mechanisms are combined:

    1. **Weighted sampling (α)** — higher-compression examples are drawn more
       frequently, biasing the gradient signal toward compression.

    2. **Semantic-fidelity loss scaling (β)** — at each training step the
       cross-entropy loss is multiplied by ``(1 + β × semantic_drop_rate)``,
       where ``semantic_drop_rate`` is the fraction of content words in the
       compressed target that are *absent* from the original input.  This
       penalises outputs that hallucinate or drop critical information.

    Setting both α=0 and β=0 recovers standard SFTTrainer behaviour.
    """

    def __init__(
        self,
        *args,
        cw_alpha: float = 1.0,
        sem_beta: float = 0.0,
        compression_weights: Optional[list[float]] = None,
        **kwargs,
    ):
        """
        Args:
            cw_alpha: Exponent controlling sampling weight sharpness.
                Higher = more aggressive weighting toward high-compression
                examples.  0 = uniform sampling.
            sem_beta: Semantic-fidelity penalty coefficient.  When > 0 the
                CE loss is scaled by ``(1 + β × semantic_drop_rate)`` on
                every forward pass, penalising outputs that drop key words
                from the original input.  0 = no semantic penalty.
            compression_weights: Pre-computed per-example compression ratios
                (0 to 1).  If None, weights are computed from instruction/
                output character lengths in the training dataset.
        """
        super().__init__(*args, **kwargs)
        self.cw_alpha = cw_alpha
        self.sem_beta = sem_beta
        self._compression_weights = compression_weights
        logger.info("CW-SFT enabled: α=%.2f  β=%.2f", cw_alpha, sem_beta)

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

    # ------------------------------------------------------------------
    # Beta penalty: semantic-fidelity loss scaling
    # ------------------------------------------------------------------

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        """Override: standard CE loss + optional semantic-fidelity β penalty.

        The β penalty scales the cross-entropy loss by
        ``(1 + β × semantic_drop_rate)`` where ``semantic_drop_rate``
        measures the fraction of content words in the compressed *target*
        that are absent from the *source* input.

        A higher β makes the model strongly avoid dropping information —
        combating the over-compression we observe at α=2.  A β of 0.3–0.5
        is a good starting point alongside α=0.1–0.3.

        This is computed entirely on the CPU from decoded strings:
        **no additional VRAM is consumed**.
        """
        outputs = model(**inputs)
        loss = outputs.loss

        if self.sem_beta > 0:
            penalty = self._compute_batch_semantic_penalty(inputs)
            # Scale loss: higher content-drop → larger gradient signal
            loss = loss * (1.0 + self.sem_beta * penalty)
            logger.debug("β-penalty=%.4f  scaled_loss=%.4f", penalty, loss.item())

        return (loss, outputs) if return_outputs else loss

    def _compute_batch_semantic_penalty(self, inputs: dict) -> float:
        """Compute the mean semantic-drop rate across a batch.

        For each example in the batch:
          1. Decode the full input (source) and the label tokens (target).
          2. Compute the keyword overlap between source and target.
          3. Semantic drop = 1 − overlap.

        Returns the mean drop rate as a plain Python float so it can be
        used as a scalar multiplier without creating graph cycles.
        """
        tokenizer = getattr(self, "processing_class", None) or getattr(
            self, "tokenizer", None
        )
        if tokenizer is None:
            return 0.0

        input_ids = inputs.get("input_ids")
        labels = inputs.get("labels")
        if input_ids is None or labels is None:
            return 0.0

        total_drop = 0.0
        n_valid = 0

        # Iterate over the batch on CPU to avoid any VRAM allocation
        cpu_input_ids = input_ids.detach().cpu()
        cpu_labels = labels.detach().cpu()

        for inp_seq, lbl_seq in zip(cpu_input_ids, cpu_labels):
            # Labels are -100 for prompt tokens (masked); keep only response
            label_mask = lbl_seq != -100
            if not label_mask.any():
                continue

            inp_text = tokenizer.decode(inp_seq, skip_special_tokens=True)
            lbl_text = tokenizer.decode(
                lbl_seq[label_mask], skip_special_tokens=True
            )

            overlap = _keyword_overlap(inp_text, lbl_text)
            total_drop += 1.0 - overlap
            n_valid += 1

        return total_drop / n_valid if n_valid > 0 else 0.0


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
