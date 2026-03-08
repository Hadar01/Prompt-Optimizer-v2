"""Gradio UI for the prompt-optimizer.

Reuses the inference engine and evaluation metrics from the ``src`` package
so there is zero logic duplication.
"""

from __future__ import annotations

import logging
from typing import Optional

import gradio as gr

from src.config import Config, load_config
from src.evaluation.metrics import compute_metrics, generate_compression_chart
from src.inference.engine import PromptOptimizer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sample prompts users can click
# ---------------------------------------------------------------------------

SAMPLE_PROMPTS = [
    (
        "Hey, could you please help me write a Python script that connects to "
        "a PostgreSQL database, runs a SELECT query on a table called 'users', "
        "filters by active status, and then exports the results to a CSV file? "
        "I'd appreciate if you use psycopg2 and add error handling. Thanks!"
    ),
    (
        "I need you to explain the difference between multiprocessing and "
        "multithreading in Python. Please give me practical code examples for "
        "each one and explain when I should use one over the other. I'm a bit "
        "confused about the GIL and how it affects things. Thank you so much!"
    ),
    (
        "Can you write me a bash script that monitors disk usage on a Linux "
        "server and sends an email alert when any partition exceeds 90% usage? "
        "Please make it something I can put in a cron job. I'm not great with "
        "bash so please comment it well. Thanks in advance!"
    ),
    (
        "I have a React component that re-renders way too many times when I type "
        "into an input field. I think it's because of some state management "
        "issue. Could you help me figure out common causes of unnecessary "
        "re-renders and show me how to fix them using React.memo, useMemo, and "
        "useCallback? A before-and-after example would be perfect."
    ),
]


# ---------------------------------------------------------------------------
# App builder
# ---------------------------------------------------------------------------

def build_app(cfg: Optional[Config] = None) -> gr.Blocks:
    """Construct and return the Gradio Blocks app (but don't launch it)."""
    if cfg is None:
        cfg = load_config()

    # Lazy-load model on first inference call (avoids long startup if just
    # testing the UI layout).
    engine: Optional[PromptOptimizer] = None

    def _get_engine() -> PromptOptimizer:
        nonlocal engine
        if engine is None:
            engine = PromptOptimizer(cfg)
        return engine

    def run_optimization(raw_prompt: str):
        """Core callback wired to the Gradio UI.

        Returns: (original_echo, optimized_text, tok_orig, tok_opt,
                  tok_saved, pct_reduction, chart_figure)
        """
        if not raw_prompt.strip():
            return ("", "Please enter a prompt.", "", "", "", "", None)
        try:
            eng = _get_engine()
            optimized = eng.optimize(raw_prompt)
            m = compute_metrics(raw_prompt, optimized, eng.tokenizer)
            chart = generate_compression_chart(m)
            return (
                raw_prompt,
                optimized,
                str(m.original_tokens),
                str(m.optimized_tokens),
                str(m.tokens_saved),
                f"{m.percent_reduction:.1f}%",
                chart,
            )
        except Exception as exc:
            logger.exception("Inference error")
            return ("", f"Error: {exc}", "", "", "", "", None)

    def load_sample(idx: int) -> str:
        return SAMPLE_PROMPTS[idx]

    # ---- Layout ---------------------------------------------------------
    with gr.Blocks(title="Prompt Optimizer") as app:
        gr.Markdown(
            "# 🔧 Prompt Optimizer\n"
            "Paste a raw, verbose prompt and get a concise, token-compressed version. "
            "The chart below visually proves the token reduction.",
            elem_classes="main-title",
        )

        with gr.Row():
            # ---- Left column: input + samples ---------------------------
            with gr.Column(scale=1):
                input_box = gr.Textbox(
                    label="Raw Prompt",
                    placeholder="Paste your verbose prompt here …",
                    lines=10,
                )
                optimize_btn = gr.Button("🚀 Optimize", variant="primary", size="lg")

                gr.Markdown("**Sample prompts:**")
                sample_btns = []
                for i, sp in enumerate(SAMPLE_PROMPTS):
                    btn = gr.Button(f"Sample {i + 1}", size="sm")
                    btn.click(fn=lambda _i=i: load_sample(_i), outputs=input_box)
                    sample_btns.append(btn)

            # ---- Right column: output + chart ---------------------------
            with gr.Column(scale=1):
                output_box = gr.Textbox(
                    label="Optimized Prompt", lines=10, interactive=False
                )

                with gr.Row():
                    tok_orig = gr.Textbox(
                        label="Tokens (original)", interactive=False,
                        elem_classes="metric-box",
                    )
                    tok_opt = gr.Textbox(
                        label="Tokens (optimized)", interactive=False,
                        elem_classes="metric-box",
                    )
                with gr.Row():
                    tok_saved = gr.Textbox(
                        label="Tokens saved", interactive=False,
                        elem_classes="metric-box",
                    )
                    pct_red = gr.Textbox(
                        label="Reduction %", interactive=False,
                        elem_classes="metric-box",
                    )

        # ---- Compression chart (full-width row below) -------------------
        gr.Markdown("### 📊 Token Compression Visualization")
        chart_plot = gr.Plot(label="Compression Chart")

        # Invisible display of the echoed original (for completeness)
        original_echo = gr.Textbox(visible=False)

        optimize_btn.click(
            fn=run_optimization,
            inputs=input_box,
            outputs=[
                original_echo, output_box, tok_orig, tok_opt,
                tok_saved, pct_red, chart_plot,
            ],
        )

    return app


# ---------------------------------------------------------------------------
# Direct launch
# ---------------------------------------------------------------------------

def launch(cfg: Optional[Config] = None) -> None:
    if cfg is None:
        cfg = load_config()
    app = build_app(cfg)
    app.launch(
        server_name=cfg.ui.server_name,
        server_port=cfg.ui.server_port,
        share=cfg.ui.share,
        theme=gr.themes.Soft(),
        css="""
            .metric-box { text-align: center; }
            .main-title { text-align: center; margin-bottom: 0.5em; }
        """,
    )


if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()
    launch()
