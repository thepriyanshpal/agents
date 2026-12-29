"""Tests for 1080x1350 PDF carousel and PNG diagram rendering + deterministic QA."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from linkedin_engine.models import DiagramNode, DiagramSpec, SlideSpec
from linkedin_engine.visuals import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    render_carousel_pdf,
    render_diagram_png,
)


def test_render_carousel_pdf_passes_qa(tmp_path: Path):
    slides = [
        SlideSpec(
            slide_number=i,
            kicker="DEEP DIVE" if i == 1 else f"STEP {i - 1}",
            headline=f"Slide {i}: KV Cache & Memory Math",
            bullets=[
                "Key and Value tensors scale linearly with context length.",
                "PagedAttention eliminates contiguous HBM fragmentation.",
            ],
            callout="Measure GPU memory per concurrent batch.",
            code_or_metric="HBM = 2 * L * H * D * seq_len" if i == 2 else "",
        )
        for i in range(1, 7)
    ]
    out_pdf = tmp_path / "carousel.pdf"
    artifact = render_carousel_pdf(slides, out_pdf, document_title="KV Cache Breakdown")

    assert artifact.qa_passed is True, f"QA failed: {artifact.qa_issues}"
    assert artifact.artifact_type == "pdf"
    assert artifact.width == CANVAS_WIDTH
    assert artifact.height == CANVAS_HEIGHT
    assert artifact.page_count == 6
    assert out_pdf.exists() and out_pdf.read_bytes().startswith(b"%PDF")


def test_render_carousel_fails_qa_when_too_few_slides(tmp_path: Path):
    slides = [
        SlideSpec(slide_number=1, headline="Only One Slide", bullets=["Too short."]),
        SlideSpec(slide_number=2, headline="Second Slide", bullets=["Still too short."]),
    ]
    artifact = render_carousel_pdf(slides, tmp_path / "short.pdf")
    assert artifact.qa_passed is False
    assert any("outside optimal range" in issue for issue in artifact.qa_issues)


def test_render_flow_and_comparison_diagrams_pass_qa(tmp_path: Path):
    for layout in ("flow", "comparison"):
        spec = DiagramSpec(
            title="Naive RAG vs. Production Agentic RAG",
            subtitle="Where retrieval silently fails under enterprise queries",
            layout=layout,  # type: ignore[arg-type]
            nodes=[
                DiagramNode(title="User Query", subtitle="Ambiguous phrasing hits vector index directly"),
                DiagramNode(title="Dense Retrieval Only", subtitle="Misses exact IDs, SKUs, and error codes", highlight=True),
                DiagramNode(title="Hybrid Search + Rerank", subtitle="BM25 + embeddings + cross-encoder reranker"),
                DiagramNode(title="Grounded Synthesis", subtitle="Strict citation verification before response"),
            ],
            footer_takeaway="Fix retrieval recall before blaming the generator LLM.",
        )
        out_png = tmp_path / f"diag_{layout}.png"
        artifact = render_diagram_png(spec, out_png)
        assert artifact.qa_passed is True, f"QA failed for {layout}: {artifact.qa_issues}"
        assert out_png.exists() and out_png.read_bytes().startswith(b"\x89PNG")
        with Image.open(out_png) as img:
            assert img.size == (CANVAS_WIDTH, CANVAS_HEIGHT)
