# Paper Outline – Token Compression via QLoRA Fine-Tuning

A detailed academic paper template for publishing research on the Token Compression methodology. Tailored for arXiv (cs.CL / cs.AI) submission.

---

## Suggested Title

> **"Teach the Model to Be Concise: Token Compression for LLM Prompts via QLoRA Fine-Tuning on Structured Rewriting"**

Alternative titles:
- "PromptSqueeze: Reducing LLM Input Costs Through Learned Prompt Compression"
- "Structured Prompt Compression via Parameter-Efficient Fine-Tuning"

---

## 1. Abstract

Structure your abstract following this template (~200 words):

```
[PROBLEM] Large Language Models (LLMs) are increasingly used for complex
reasoning tasks, but verbose, unstructured user prompts waste tokens, inflate
API costs, and can exceed context-window limits.

[GAP] Prior work on prompt compression has focused on hard-coded heuristics,
information-theoretic pruning, or retrieval-based summarization, but these
approaches either lose semantic nuance or require auxiliary models.

[METHOD] We present PromptOptimizer, a lightweight approach that fine-tunes
a 7B-parameter instruction-tuned LLM (e.g., Mistral-7B-Instruct) using
QLoRA to transform verbose natural-language prompts into concise, structured,
token-compressed equivalents that preserve all technical constraints and intent.

[RESULTS] Our method achieves an average token reduction of X% while
maintaining Y% intent-preservation accuracy across Z evaluation prompts,
with the compressed prompts fitting within a 300-token budget in W% of cases.

[IMPACT] The resulting adapter is <50 MB, runs on consumer GPUs (16 GB VRAM),
and integrates directly into existing LLM workflows via a Gradio UI or API.
```

---

## 2. Introduction & Motivation

### 2.1 The Cost and Context-Window Problem

Key points to develop:

- **API cost scaling**: GPT-4-class models charge per token. A 500→150 token reduction at \$0.03/1K input tokens saves \$0.0105 per request. At 1M requests/day, this is **\$10,500/day savings**.
- **Context-window pressure**: Despite 128K-token windows, effective performance degrades with longer contexts (cite: "Lost in the Middle", Liu et al. 2023).
- **Inference latency**: Prefill time scales linearly with input tokens. Shorter prompts = faster time-to-first-token.
- **Prompt quality signal**: Well-structured prompts empirically produce better outputs (cite prompt engineering literature).

### 2.2 Limitations of Existing Approaches

| Approach | Limitation |
|----------|-----------|
| Manual prompt engineering | Not scalable; requires human expertise |
| LLMLingua / token pruning | Information-theoretic; can drop critical constraints |
| RAG-based summarization | Requires retrieval infrastructure; adds latency |
| Hard-coded templates | Inflexible; domain-specific |

### 2.3 Our Contribution

1. A **fine-tuning-based** approach that teaches the model *itself* to compress prompts
2. Uses **QLoRA** (4-bit quantisation + LoRA) making it trainable on consumer hardware
3. Outputs are **structured** (Role/Task/Constraints/Output format), not just shortened
4. A complete **open-source pipeline** including dataset generation, training, evaluation, and deployment

---

## 3. Related Work

Organise into subsections:

### 3.1 Prompt Engineering
- Chain-of-Thought (Wei et al., 2022)
- Self-Consistency (Wang et al., 2022)
- Role-based prompting patterns

### 3.2 Prompt Compression
- LLMLingua (Jiang et al., 2023) – iterative token pruning
- Selective Context (Li et al., 2023) – information-theoretic filtering
- RECOMP (Xu et al., 2023) – abstractive and extractive compressors for RAG

### 3.3 Parameter-Efficient Fine-Tuning
- LoRA (Hu et al., 2021)
- QLoRA (Dettmers et al., 2023)
- Adapter methods, prefix tuning

### 3.4 Instruction Tuning
- FLAN (Wei et al., 2021)
- Self-Instruct (Wang et al., 2022)
- Alpaca, Vicuna paradigm

---

## 4. Methodology

### 4.1 Problem Formulation

Formally define:
- Input: `x` = a natural-language prompt (verbose, unstructured)
- Output: `y` = a compressed prompt (concise, structured)
- Objective: Learn `f_θ(x) → y` such that:
  - `|tokens(y)| << |tokens(x)|` (compression)
  - `intent(y) ≈ intent(x)` (preservation)
  - `y` follows a structured format: Role → Task → Constraints → Output

### 4.2 Dataset Construction

```
┌──────────────────────┐
│   10 Seed Examples    │  human-authored (instruction, output) pairs
│   (gold standard)     │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Synthetic Augmentation │  inject fillers, rephrase instructions
│  (n=40+ per seed)       │  target side stays fixed
└──────────┬──────────────┘
           │
           ▼
┌──────────────────────┐
│  Validate & Clean     │  drop empty, normalise whitespace
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│   Train/Val Split     │  90/10 default
│   Save as JSONL       │
└──────────────────────┘
```

- **Seed examples**: 10 high-quality pairs covering coding, data analysis, DevOps, writing, ML, and regex domains.
- **Augmentation**: Only the instruction side is augmented (filler phrase injection), keeping the compressed target fixed. This teaches the model to handle diverse phrasings.
- **Diversity**: Cover at least 6 distinct domains to prevent domain overfitting.

### 4.3 Chat-Template Formatting

- Use the model's native `apply_chat_template()` to format training examples
- Three-turn format: `[system, user, assistant]`
- System message defines the compression task
- Ensures the model learns to generate within its expected chat format

### 4.4 QLoRA Fine-Tuning Configuration

Present a table of hyperparameters:

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Base model | Mistral-7B-Instruct-v0.2 | Strong instruction-following; fits in 16 GB with 4-bit |
| Quantisation | NF4, double quantisation | ~4 GB model footprint; minimal quality loss |
| LoRA rank (r) | 16 | Balanced capacity vs. parameter count |
| LoRA alpha | 32 | α/r = 2; standard scaling |
| LoRA dropout | 0.05 | Mild regularisation |
| Target modules | q_proj, k_proj, v_proj, o_proj | Attention projections; most impactful for generation |
| Epochs | 3 | Sufficient for small dataset; avoids overfitting |
| Batch size | 2 (× 4 gradient accumulation) | Effective batch = 8; fits T4 VRAM |
| Learning rate | 2e-4 | Standard for LoRA; cosine decay |
| Max sequence length | 1024 | Covers prompt + response |
| Precision | fp16 / bf16 (auto-detected) | Matches hardware capability |
| Optimiser | paged_adamw_8bit | Memory-efficient; critical for 16 GB GPUs |

### 4.5 Inference Pipeline

- Load base model in 4-bit + apply saved LoRA adapter
- Construct input using chat template (system + user turns, add generation prompt)
- Decode only newly generated tokens
- Post-process: strip special tokens, trim whitespace

---

## 5. Evaluation Metrics

### 5.1 Token-Level Metrics (Automated)

| Metric | Formula | Target |
|--------|---------|--------|
| **Compression Ratio** | `tokens(optimized) / tokens(original)` | < 0.5 |
| **Token Reduction %** | `(tokens_saved / tokens_original) × 100` | > 50% |
| **Within Budget** | `tokens(optimized) ≤ 300` | > 90% of samples |

### 5.2 Structural Quality (Automated heuristics)

| Check | Method |
|-------|--------|
| **Structure presence** | At least one of: Role, Task, Constraints, Output, Format, Requirements, Goal, Style, Context |
| **Constraint preservation** | Key tech terms (CamelCase identifiers, dotted names) survived in output |
| **Length threshold** | Output stays within configured token budget |

### 5.3 Semantic Fidelity (Manual / LLM-as-judge)

For the paper, evaluate a subset (n=50) with these criteria:

| Criterion | Scale | Description |
|-----------|-------|-------------|
| **Intent preservation** | 1–5 | Does the compressed prompt capture all key requirements? |
| **Constraint completeness** | 1–5 | Are technical constraints (language, framework, format) preserved? |
| **Actionability** | 1–5 | Could an LLM produce an equivalent response from the compressed prompt alone? |
| **Fluency** | 1–5 | Is the compressed prompt well-formed and readable? |

- Inter-annotator agreement: Report Cohen's κ or Krippendorff's α
- Alternative: Use GPT-4 as judge with the above rubric (cite LLM-as-judge methodology: Zheng et al., 2023)

### 5.4 Downstream Task Performance (Recommended)

Feed both original and compressed prompts into a separate LLM (e.g., GPT-4 / Claude) and compare:
- Output quality (human rating or automated metric)
- BLEU/ROUGE/BERTScore between outputs
- This validates that compression doesn't degrade downstream utility

---

## 6. Suggested Experiments & Charts

### 6.1 Core Result Charts

1. **Bar chart: Token count comparison** (per-sample original vs optimized)
   - Already implemented in the codebase via `generate_compression_chart()`
   - Use `generate_batch_compression_chart()` for the batch view

2. **Histogram: Compression ratio distribution**
   - X-axis: compression ratio bins (0.1–1.0)
   - Y-axis: number of samples
   - Show median line

3. **Table: Aggregate metrics**
   - Mean / median / std for: tokens_saved, compression_ratio, percent_reduction
   - Breakdown by domain category

### 6.2 Ablation Studies

| Experiment | Variable | Measure |
|-----------|----------|---------|
| **LoRA rank sweep** | r ∈ {4, 8, 16, 32, 64} | Compression ratio vs. intent preservation |
| **Dataset size** | n ∈ {20, 50, 100, 200, 500} | Effect of training data volume |
| **Augmentation impact** | With vs. without augmentation | Generalisation to unseen phrasing |
| **Base model comparison** | Mistral-7B vs. Llama-3-8B vs. TinyLlama-1.1B | Quality-compute tradeoff |
| **Epoch count** | 1, 2, 3, 5, 10 | Overfitting analysis |

### 6.3 Qualitative Examples

Include a table of 5–8 before/after examples:

| Domain | Original (excerpt, token count) | Compressed (full, token count) | Reduction |
|--------|--------------------------------|-------------------------------|-----------|
| Coding | "Hey, can you please help me write a Python function that..." (85 tokens) | "Role: Python dev\nTask: ..." (32 tokens) | 62% |
| DevOps | "I'm trying to set up Docker Compose for..." (112 tokens) | "Task: Write docker-compose.yml\n..." (45 tokens) | 60% |

### 6.4 Cost Impact Analysis Chart

- Plot estimated API cost per 1M requests at various compression levels
- Use GPT-4 / Claude pricing tiers
- Show break-even point for fine-tuning investment

---

## 7. Results

Structure this section as:

1. **Main results table** – aggregate metrics across all test prompts
2. **Per-domain breakdown** – show that compression works across domains
3. **Ablation results** – from the experiments above
4. **Qualitative analysis** – highlight both successes and failure cases
5. **Cost-benefit analysis** – ROI of the approach

---

## 8. Discussion

### 8.1 Strengths
- Works on consumer hardware (single 16 GB GPU)
- Tiny adapter (<50 MB vs. 14+ GB full model)
- Structured output format improves prompt quality, not just brevity
- Domain-agnostic training data

### 8.2 Limitations
- Small seed dataset may limit generalisation to highly technical domains
- Compression of prompts with embedded code blocks is challenging
- Single-turn compression (doesn't handle multi-turn conversations)
- Evaluation is partially heuristic-based

### 8.3 Future Work
- Scale training data with real user prompts (with consent)
- Multi-turn conversation compression
- Integration with API gateways for automatic prompt compression
- Reinforcement learning from human feedback (RLHF) on compression quality
- Cross-lingual prompt compression

---

## 9. Conclusion

Template:

```
We presented [METHOD NAME], a parameter-efficient approach to automatic 
prompt compression using QLoRA fine-tuning. Our method reduces token count 
by an average of X% while preserving Y% of semantic intent and producing 
structured outputs that improve downstream LLM response quality. The 
approach is practical: it requires only a single consumer GPU for training, 
produces a <50 MB adapter, and integrates into existing workflows via CLI 
or web UI. Our open-source pipeline provides a complete solution from 
dataset generation through deployment, making prompt compression 
accessible to practitioners without ML infrastructure expertise.
```

---

## 10. Ethics Statement

Address:
- Training data is fully synthetic (no PII or copyrighted content)
- Compression must not lose safety-critical constraints
- Model could be misused to condense adversarial prompts (jailbreaks)
- Mitigation: output filtering and monitoring in deployment

---

## 11. Reproducibility

- All code and configs are open-source
- Hyperparameters are fully documented in `configs/default.yaml`
- Random seeds are fixed for deterministic dataset generation
- Hardware requirements are explicitly specified

---

## Appendix

### A. Full Seed Dataset
- Include all 10 seed examples in an appendix table

### B. Augmentation Examples
- Show 3–5 augmented variants of a single seed to illustrate the process

### C. Chat Template Format
- Show the exact formatted training example for Mistral-Instruct and Llama-3-Instruct

### D. Full Evaluation Results
- Complete table of per-sample metrics for all evaluation prompts

---

## LaTeX Template Header

```latex
\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{hyperref}
\usepackage{natbib}
\usepackage{xcolor}
\usepackage{listings}

\title{Teach the Model to Be Concise: Token Compression for LLM Prompts 
       via QLoRA Fine-Tuning on Structured Rewriting}

\author{
  Author Name\textsuperscript{1} \\
  \textsuperscript{1}Affiliation \\
  \texttt{email@institution.edu}
}

\date{}

\begin{document}
\maketitle
\begin{abstract}
% Paste refined abstract here
\end{abstract}

\section{Introduction}
% ...

\bibliographystyle{plainnat}
\bibliography{references}
\end{document}
```

---

## Key References to Cite

1. Hu et al. (2021) – "LoRA: Low-Rank Adaptation of Large Language Models"
2. Dettmers et al. (2023) – "QLoRA: Efficient Finetuning of Quantized Language Models"
3. Jiang et al. (2023) – "LLMLingua: Compressing Prompts for Accelerated Inference"
4. Li et al. (2023) – "Compressing Context to Enhance Inference Efficiency of LLMs"
5. Liu et al. (2023) – "Lost in the Middle: How Language Models Use Long Contexts"
6. Zheng et al. (2023) – "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"
7. Wei et al. (2022) – "Chain-of-Thought Prompting Elicits Reasoning in LLMs"
8. Touvron et al. (2023) – "Llama 2: Open Foundation and Fine-Tuned Chat Models"
9. Jiang et al. (2023) – "Mistral 7B"
10. Xu et al. (2023) – "RECOMP: Improving Retrieval-Augmented LMs with Compression"
