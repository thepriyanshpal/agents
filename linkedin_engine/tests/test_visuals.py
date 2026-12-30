"""Tests for 1080x1350 PDF carousel and PNG diagram rendering + deterministic QA."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from linkedin_engine.models import DiagramNode, DiagramSpec, SlideSpec, WitCardSpec
from linkedin_engine.visuals import (
    BG_COLOR,
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    DASHBOARD_HEIGHT,
    DASHBOARD_WIDTH,
    build_editorial_image_prompt,
    render_ai_editorial_image,
    render_carousel_pdf,
    render_diagram_png,
    render_weekly_analytics_dashboard_png,
    render_wit_card_png,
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
            assert img.getpixel((5, 25)) == BG_COLOR == (255, 255, 255)


def test_render_wit_card_png_light_mode_passes_qa(tmp_path: Path):
    spec = WitCardSpec(
        kicker="EXPECTATION VS REALITY",
        headline="Why Local LLM Concurrency Stalls",
        left_label="EXPECTATION",
        left_body="Throw a 24GB GPU at local inference and handle 10 users out of the box.",
        right_label="REALITY",
        right_body="Default OLLAMA_NUM_PARALLEL queues requests while VRAM sits half-unused.",
        takeaway="Tune OLLAMA_NUM_PARALLEL and verify KV-cache headroom under load.",
    )
    out_png = tmp_path / "wit_card.png"
    artifact = render_wit_card_png(spec, out_png)
    assert artifact.qa_passed is True, f"QA failed: {artifact.qa_issues}"
    assert out_png.exists() and out_png.read_bytes().startswith(b"\x89PNG")
    with Image.open(out_png) as img:
        assert img.size == (CANVAS_WIDTH, CANVAS_HEIGHT)
        assert img.getpixel((5, 25)) == (255, 255, 255)


def test_render_weekly_analytics_dashboard_png_empty_single_and_rich(tmp_path: Path):
    empty_path = render_weekly_analytics_dashboard_png(
        tmp_path / "dash_empty.png",
        report_date="2026-12-29",
    )
    assert isinstance(empty_path, Path)
    assert empty_path.exists() and empty_path.read_bytes().startswith(b"\x89PNG")
    with Image.open(empty_path) as im_empty:
        assert im_empty.size == (DASHBOARD_WIDTH, DASHBOARD_HEIGHT)
        assert (DASHBOARD_WIDTH, DASHBOARD_HEIGHT) == (1200, 1500)
        assert sum(ImageStat.Stat(im_empty).stddev) / 3.0 > 10.0

    single_path = render_weekly_analytics_dashboard_png(
        tmp_path / "dash_single.png",
        report_date="2026-12-29",
        current_followers=11581,
        weekly_follower_delta=0,
        follower_history=[{"date": "2026-12-29", "total_followers": 11581, "net_delta": 0}],
    )
    assert single_path.exists() and single_path.read_bytes().startswith(b"\x89PNG")
    with Image.open(single_path) as im_single:
        assert im_single.size == (1200, 1500)

    rich_path = render_weekly_analytics_dashboard_png(
        tmp_path / "dash_rich.png",
        report_date="2026-12-29",
        current_followers=11740,
        weekly_follower_delta=159,
        followers_target=500000,
        follower_history=[
            {"date": f"2026-12-{19 + i:02d}", "total_followers": 11500 + i * 24, "net_delta": 24}
            for i in range(11)
        ],
        posts_shipped=8,
        total_impressions=42850,
        total_saves=214,
        total_comments=93,
        total_reposts=31,
        weekly_spend_usd=0.0,
        slot_avg_impressions={
            "morning_build": 7400.0,
            "afternoon_wit": 4100.0,
            "evening_curiosity": 5200.0,
        },
        format_avg_impressions={
            "pdf_carousel": 8200.0,
            "diagram_image": 6150.0,
            "text": 3450.0,
        },
        top_posts=[
            {
                "hook": "Your LLM server did not OOM because the model weights grew — KV cache fragmented GPU HBM.",
                "format": "pdf_carousel",
                "slot": "morning_build",
                "impressions": 12400,
                "saves": 84,
                "comments": 31,
            },
            {
                "hook": "Everyone spends three weeks tuning prompts when the retriever returned a footer.",
                "format": "text",
                "slot": "afternoon_wit",
                "impressions": 8900,
                "saves": 41,
                "comments": 24,
            },
            {
                "hook": "How Stripe handles 10,000 retries over flaky mobile networks without double-charging.",
                "format": "diagram_image",
                "slot": "morning_build",
                "impressions": 7650,
                "saves": 52,
                "comments": 19,
            },
        ],
        double_down="Lead morning_build carousels with concrete GPU memory math and real failure modes.",
        stop_doing="Abstract hypothetical agent demos without a production debugging hook.",
        author_name="Priyansh Pal",
        adapter_name="zernio",
    )
    assert rich_path.exists() and rich_path.read_bytes().startswith(b"\x89PNG")
    with Image.open(empty_path) as im_empty, Image.open(rich_path) as im_rich:
        assert im_rich.size == (1200, 1500)
        assert ImageChops.difference(im_empty, im_rich).getbbox() is not None


def test_render_ai_editorial_image_mocked_openai_and_pillow_fallback(tmp_path: Path):
    import base64
    import io
    from types import SimpleNamespace
    from PIL import ImageDraw

    prompt = build_editorial_image_prompt(
        topic_title="Why LLM Inference Stalls Under Concurrency",
        hook="One user feels instant. Ten users hit a wall.",
        visual_suggestion="Isometric GPU lanes contrasting sequential queues against paged continuous batching.",
    )
    assert "STRICT NO-TEXT RULE" in prompt
    assert "Isometric GPU lanes" in prompt

    # Create a rich synthetic 1024x1536 PNG to simulate OpenAI image API b64_json output
    src = Image.new("RGB", (1024, 1536), (248, 250, 252))
    dr = ImageDraw.Draw(src)
    dr.rectangle([(80, 120), (944, 700)], fill=(13, 148, 136))
    dr.rectangle([(80, 780), (944, 1400)], fill=(37, 99, 235))
    buf = io.BytesIO()
    src.save(buf, format="PNG")
    fake_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    seen_calls: list[dict] = []

    class FakeImageClient:
        class images:
            @staticmethod
            def generate(**kwargs):
                seen_calls.append(kwargs)
                return SimpleNamespace(data=[SimpleNamespace(b64_json=fake_b64, url=None)])

    ai_out = tmp_path / "ai_editorial.png"
    ai_art = render_ai_editorial_image(
        output_path=ai_out,
        topic_title="Concurrent LLM Inference",
        hook="One user feels instant. Ten users hit a wall.",
        visual_suggestion="Isometric GPU lanes comparing serial queue vs continuous batching.",
        enable_ai_images=True,
        image_client=FakeImageClient(),
    )
    assert ai_art.qa_passed is True
    assert ai_art.artifact_type == "png"
    assert ai_art.image_model == "gpt-image-2"
    assert ai_art.estimated_cost_usd == 0.032
    assert ai_out.exists()
    assert len(seen_calls) == 1
    with Image.open(ai_out) as im:
        assert im.size == (CANVAS_WIDTH, CANVAS_HEIGHT)

    # Response with OpenAI token usage computes exact token-based image cost
    from linkedin_engine.visuals import estimate_image_generation_cost_usd

    class UsageImageClient:
        class images:
            @staticmethod
            def generate(**kwargs):
                return SimpleNamespace(
                    data=[SimpleNamespace(b64_json=fake_b64, url=None)],
                    usage=SimpleNamespace(input_tokens=400, output_tokens=1600),
                )

    usage_out = tmp_path / "ai_usage.png"
    usage_art = render_ai_editorial_image(
        output_path=usage_out,
        topic_title="Concurrent LLM Inference",
        hook="One user feels instant. Ten users hit a wall.",
        enable_ai_images=True,
        image_client=UsageImageClient(),
    )
    # 400/1e6 * $5 + 1600/1e6 * $20 = $0.002 + $0.032 = $0.034
    assert usage_art.image_model == "gpt-image-2"
    assert usage_art.estimated_cost_usd == 0.034
    assert estimate_image_generation_cost_usd("gpt-image-2") == 0.032
    assert estimate_image_generation_cost_usd("dall-e-3", size="1024x1792") == 0.080

    # Fallback path when AI image generation is disabled incurs $0.00 image cost
    fb_out = tmp_path / "fallback_editorial.png"
    fb_art = render_ai_editorial_image(
        output_path=fb_out,
        topic_title="Concurrent LLM Inference",
        hook="One user feels instant. Ten users hit a wall.",
        visual_suggestion="Isometric GPU lanes comparing serial queue vs continuous batching.",
        enable_ai_images=False,
    )
    assert fb_art.qa_passed is True
    assert fb_art.artifact_type == "png"
    assert fb_art.image_model == ""
    assert fb_art.estimated_cost_usd == 0.0
    with Image.open(fb_out) as im:
        assert im.size == (CANVAS_WIDTH, CANVAS_HEIGHT)
        assert im.getpixel((5, 25)) == BG_COLOR

