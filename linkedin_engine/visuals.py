"""Programmatic 1080x1350 (4:5 portrait) PNG diagram & PDF carousel renderer + deterministic QA."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont, ImageStat

from linkedin_engine.models import DiagramSpec, SlideSpec, VisualArtifact

CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1350

# High-contrast modern engineering dark palette
BG_COLOR = (13, 18, 30)
CARD_COLOR = (22, 30, 48)
CARD_HIGHLIGHT = (30, 46, 78)
BORDER_COLOR = (52, 68, 102)
ACCENT_PRIMARY = (56, 189, 248)  # Sky cyan
ACCENT_WARN = (251, 146, 60)     # Warm amber for failure modes / highlights
TEXT_PRIMARY = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
CODE_BG = (10, 14, 24)


def _load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if mono:
        candidates = [
            r"C:\Windows\Fonts\consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ]
    elif bold:
        candidates = [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
    else:
        candidates = [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]

    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 8,
) -> tuple[list[str], bool]:
    """Wrap text cleanly to fit max_width; returns (lines, truncated)."""
    words = text.replace("\n", " \n ").split(" ")
    lines: list[str] = []
    current = ""
    truncated = False

    for word in words:
        if word == "\n":
            if current:
                lines.append(current.strip())
                current = ""
            continue
        if not word:
            continue
        trial = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = trial
        else:
            if current:
                lines.append(current.strip())
            current = word
        if len(lines) >= max_lines:
            truncated = True
            current = ""
            break

    if current and len(lines) < max_lines:
        lines.append(current.strip())
    elif current:
        truncated = True

    if truncated and lines:
        lines[-1] = lines[-1].rstrip(".,;:")[: max(10, len(lines[-1]) - 3)] + "..."
    return lines, truncated


def _draw_footer(
    draw: ImageDraw.ImageDraw,
    author_name: str,
    page_label: str,
) -> None:
    y = CANVAS_HEIGHT - 86
    draw.line([(72, y - 18), (CANVAS_WIDTH - 72, y - 18)], fill=BORDER_COLOR, width=2)
    font_small = _load_font(24, bold=False)
    font_badge = _load_font(24, bold=True)
    draw.text((72, y), f"{author_name}  |  AI & Backend Systems", fill=TEXT_MUTED, font=font_small)
    bbox = draw.textbbox((0, 0), page_label, font=font_badge)
    draw.text((CANVAS_WIDTH - 72 - (bbox[2] - bbox[0]), y), page_label, fill=ACCENT_PRIMARY, font=font_badge)


def render_carousel_pdf(
    slides: Iterable[SlideSpec],
    output_path: str | Path,
    *,
    author_name: str = "Priyansh Pal",
    document_title: str = "Engineering Breakdown",
    series_badge: str = "",
) -> VisualArtifact:
    """Render a swipeable 1080x1350 PDF carousel using Pillow."""
    slide_list = list(slides)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    qa_issues: list[str] = []

    if len(slide_list) < 5 or len(slide_list) > 12:
        qa_issues.append(f"Slide count {len(slide_list)} outside optimal range 5-12.")

    pages: list[Image.Image] = []
    total = len(slide_list)

    font_kicker = _load_font(24, bold=True)
    font_h1_cover = _load_font(62, bold=True)
    font_h1 = _load_font(48, bold=True)
    font_bullet = _load_font(31, bold=False)
    font_callout = _load_font(28, bold=True)
    font_code = _load_font(24, mono=True)

    for idx, slide in enumerate(slide_list, start=1):
        img = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), BG_COLOR)
        draw = ImageDraw.Draw(img)

        # Top accent stripe
        stripe_color = ACCENT_WARN if idx == total else ACCENT_PRIMARY
        draw.rectangle([(0, 0), (CANVAS_WIDTH, 14)], fill=stripe_color)

        # Kicker pill (top-left)
        kicker_text = (slide.kicker or ("DEEP DIVE" if idx == 1 else f"STEP {idx - 1}")).upper()
        k_bbox = draw.textbbox((0, 0), kicker_text, font=font_kicker)
        pill_w = (k_bbox[2] - k_bbox[0]) + 40
        draw.rounded_rectangle([(72, 68), (72 + pill_w, 118)], radius=24, fill=CARD_HIGHLIGHT, outline=stripe_color, width=2)
        draw.text((92, 80), kicker_text, fill=stripe_color, font=font_kicker)

        # Optional series episode badge (top-right on cover slide)
        badge_text = series_badge.strip().upper()
        if idx == 1 and badge_text:
            b_bbox = draw.textbbox((0, 0), badge_text, font=font_kicker)
            b_w = (b_bbox[2] - b_bbox[0]) + 44
            bx1 = CANVAS_WIDTH - 72
            bx0 = max(72 + pill_w + 18, bx1 - b_w)
            draw.rounded_rectangle(
                [(bx0, 68), (bx1, 118)],
                radius=24,
                fill=CARD_HIGHLIGHT,
                outline=ACCENT_WARN,
                width=2,
            )
            draw.text((bx0 + 22, 80), badge_text, fill=ACCENT_WARN, font=font_kicker)

        # Headline
        headline_font = font_h1_cover if idx == 1 else font_h1
        h_lines, h_trunc = _wrap_text(draw, slide.headline, headline_font, CANVAS_WIDTH - 144, max_lines=4)
        if h_trunc:
            qa_issues.append(f"Slide {idx} headline overflowed and was truncated.")

        cursor_y = 160 if idx > 1 else 210
        line_h = 74 if idx == 1 else 60
        for line in h_lines:
            draw.text((72, cursor_y), line, fill=TEXT_PRIMARY, font=headline_font)
            cursor_y += line_h

        cursor_y += 28

        # Bullet cards
        for bullet in slide.bullets[:4]:
            b_lines, b_trunc = _wrap_text(draw, bullet, font_bullet, CANVAS_WIDTH - 220, max_lines=3)
            if b_trunc:
                qa_issues.append(f"Slide {idx} bullet overflowed.")
            card_h = max(92, len(b_lines) * 42 + 36)
            if cursor_y + card_h > CANVAS_HEIGHT - 280:
                qa_issues.append(f"Slide {idx} vertical layout exceeded safe bottom margin.")
                break
            draw.rounded_rectangle(
                [(72, cursor_y), (CANVAS_WIDTH - 72, cursor_y + card_h)],
                radius=18,
                fill=CARD_COLOR,
                outline=BORDER_COLOR,
                width=2,
            )
            draw.ellipse([(98, cursor_y + 32), (116, cursor_y + 50)], fill=stripe_color)
            ty = cursor_y + 18
            for bl in b_lines:
                draw.text((138, ty), bl, fill=TEXT_PRIMARY, font=font_bullet)
                ty += 42
            cursor_y += card_h + 20

        # Optional code / metric box
        if slide.code_or_metric.strip():
            c_lines, _ = _wrap_text(draw, slide.code_or_metric.strip(), font_code, CANVAS_WIDTH - 190, max_lines=4)
            box_h = len(c_lines) * 34 + 34
            if cursor_y + box_h <= CANVAS_HEIGHT - 220:
                draw.rounded_rectangle(
                    [(72, cursor_y), (CANVAS_WIDTH - 72, cursor_y + box_h)],
                    radius=14,
                    fill=CODE_BG,
                    outline=ACCENT_PRIMARY,
                    width=2,
                )
                ty = cursor_y + 16
                for cl in c_lines:
                    draw.text((98, ty), cl, fill=ACCENT_PRIMARY, font=font_code)
                    ty += 34
                cursor_y += box_h + 20

        # Bottom callout bar
        if slide.callout.strip():
            co_lines, _ = _wrap_text(draw, slide.callout.strip(), font_callout, CANVAS_WIDTH - 196, max_lines=2)
            co_h = len(co_lines) * 38 + 32
            co_y = min(max(cursor_y + 10, CANVAS_HEIGHT - 245), CANVAS_HEIGHT - 120 - co_h)
            draw.rounded_rectangle(
                [(72, co_y), (CANVAS_WIDTH - 72, co_y + co_h)],
                radius=16,
                fill=CARD_HIGHLIGHT,
                outline=ACCENT_WARN,
                width=2,
            )
            ty = co_y + 16
            for col in co_lines:
                draw.text((98, ty), col, fill=ACCENT_WARN, font=font_callout)
                ty += 38

        _draw_footer(draw, author_name, f"{idx:02d} / {total:02d}")
        pages.append(img)

    if pages:
        pages[0].save(
            out_file,
            "PDF",
            save_all=True,
            append_images=pages[1:],
            resolution=150.0,
        )

    # Pixel variance check on first & last slides to guarantee non-blank rendering
    for i, page in enumerate(pages[:2], start=1):
        stddev = sum(ImageStat.Stat(page).stddev) / 3.0
        if stddev < 10.0:
            qa_issues.append(f"Slide {i} appears near-blank (stddev={stddev:.1f}).")

    artifact = VisualArtifact(
        artifact_type="pdf",
        file_path=str(out_file),
        document_title=document_title,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        page_count=len(pages),
        qa_passed=len(qa_issues) == 0,
        qa_issues=qa_issues,
    )
    return verify_visual_artifact(artifact)


def render_diagram_png(
    spec: DiagramSpec,
    output_path: str | Path,
    *,
    author_name: str = "Priyansh Pal",
    series_badge: str = "",
) -> VisualArtifact:
    """Render a crisp 1080x1350 technical architecture/comparison diagram PNG."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    qa_issues: list[str] = []

    img = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(img)

    draw.rectangle([(0, 0), (CANVAS_WIDTH, 14)], fill=ACCENT_PRIMARY)

    font_badge = _load_font(23, bold=True)
    font_title = _load_font(50, bold=True)
    font_sub = _load_font(28, bold=False)
    font_node_title = _load_font(32, bold=True)
    font_node_sub = _load_font(25, bold=False)
    font_takeaway = _load_font(28, bold=True)

    cursor_y = 66
    badge_text = series_badge.strip().upper()
    if badge_text:
        b_bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
        b_w = (b_bbox[2] - b_bbox[0]) + 40
        draw.rounded_rectangle(
            [(72, 50), (72 + b_w, 98)],
            radius=22,
            fill=CARD_HIGHLIGHT,
            outline=ACCENT_WARN,
            width=2,
        )
        draw.text((92, 62), badge_text, fill=ACCENT_WARN, font=font_badge)
        cursor_y = 122

    t_lines, t_trunc = _wrap_text(draw, spec.title, font_title, CANVAS_WIDTH - 144, max_lines=3)
    if t_trunc:
        qa_issues.append("Diagram title truncated.")
    for line in t_lines:
        draw.text((72, cursor_y), line, fill=TEXT_PRIMARY, font=font_title)
        cursor_y += 62

    if spec.subtitle:
        s_lines, _ = _wrap_text(draw, spec.subtitle, font_sub, CANVAS_WIDTH - 144, max_lines=2)
        cursor_y += 6
        for line in s_lines:
            draw.text((72, cursor_y), line, fill=TEXT_MUTED, font=font_sub)
            cursor_y += 38

    cursor_y += 28
    nodes = spec.nodes[:6]
    if len(nodes) < 2:
        qa_issues.append("Diagram requires at least 2 nodes.")

    available_h = (CANVAS_HEIGHT - 260) - cursor_y

    if spec.layout == "comparison" and len(nodes) >= 2:
        col_w = (CANVAS_WIDTH - 144 - 36) // 2
        per_col = (len(nodes) + 1) // 2
        card_h = min(210, max(130, (available_h - (per_col - 1) * 24) // max(per_col, 1)))
        for i, node in enumerate(nodes):
            col = i % 2
            row = i // 2
            x0 = 72 + col * (col_w + 36)
            y0 = cursor_y + row * (card_h + 24)
            outline = ACCENT_WARN if node.highlight else ACCENT_PRIMARY
            fill = CARD_HIGHLIGHT if node.highlight else CARD_COLOR
            draw.rounded_rectangle([(x0, y0), (x0 + col_w, y0 + card_h)], radius=18, fill=fill, outline=outline, width=3)
            nt_lines, _ = _wrap_text(draw, node.title, font_node_title, col_w - 44, max_lines=2)
            ns_lines, _ = _wrap_text(draw, node.subtitle, font_node_sub, col_w - 44, max_lines=3)
            ty = y0 + 20
            for nl in nt_lines:
                draw.text((x0 + 22, ty), nl, fill=outline if node.highlight else TEXT_PRIMARY, font=font_node_title)
                ty += 40
            ty += 6
            for sl in ns_lines:
                draw.text((x0 + 22, ty), sl, fill=TEXT_MUTED, font=font_node_sub)
                ty += 32
    else:
        # Vertical engineering architecture flow with connector arrows
        gap = 38
        card_h = min(168, max(115, (available_h - max(len(nodes) - 1, 0) * gap) // max(len(nodes), 1)))
        for i, node in enumerate(nodes):
            y0 = cursor_y + i * (card_h + gap)
            outline = ACCENT_WARN if node.highlight else BORDER_COLOR
            fill = CARD_HIGHLIGHT if node.highlight else CARD_COLOR
            draw.rounded_rectangle([(84, y0), (CANVAS_WIDTH - 84, y0 + card_h)], radius=18, fill=fill, outline=outline, width=3)
            # Step badge
            draw.rounded_rectangle([(108, y0 + 24), (168, y0 + 78)], radius=12, fill=ACCENT_WARN if node.highlight else ACCENT_PRIMARY)
            draw.text((126, y0 + 34), f"{i + 1}", fill=BG_COLOR, font=font_node_title)

            nt_lines, _ = _wrap_text(draw, node.title, font_node_title, CANVAS_WIDTH - 310, max_lines=2)
            ns_lines, _ = _wrap_text(draw, node.subtitle, font_node_sub, CANVAS_WIDTH - 310, max_lines=2)
            ty = y0 + 18
            for nl in nt_lines:
                draw.text((192, ty), nl, fill=TEXT_PRIMARY, font=font_node_title)
                ty += 38
            for sl in ns_lines:
                draw.text((192, ty + 4), sl, fill=TEXT_MUTED, font=font_node_sub)
                ty += 30

            # Downward arrow connector
            if i < len(nodes) - 1:
                cx = CANVAS_WIDTH // 2
                ay0 = y0 + card_h + 4
                ay1 = y0 + card_h + gap - 6
                draw.line([(cx, ay0), (cx, ay1)], fill=ACCENT_PRIMARY, width=4)
                draw.polygon([(cx - 10, ay1 - 10), (cx + 10, ay1 - 10), (cx, ay1 + 2)], fill=ACCENT_PRIMARY)

    # Takeaway banner
    if spec.footer_takeaway.strip():
        ft_lines, _ = _wrap_text(draw, spec.footer_takeaway.strip(), font_takeaway, CANVAS_WIDTH - 190, max_lines=2)
        box_h = len(ft_lines) * 38 + 30
        y_box = CANVAS_HEIGHT - 125 - box_h
        draw.rounded_rectangle(
            [(72, y_box), (CANVAS_WIDTH - 72, y_box + box_h)],
            radius=16,
            fill=CARD_HIGHLIGHT,
            outline=ACCENT_PRIMARY,
            width=2,
        )
        ty = y_box + 15
        for line in ft_lines:
            draw.text((98, ty), line, fill=ACCENT_PRIMARY, font=font_takeaway)
            ty += 38

    _draw_footer(draw, author_name, "SYSTEM VISUAL")
    img.save(out_file, "PNG", optimize=True)

    stddev = sum(ImageStat.Stat(img).stddev) / 3.0
    if stddev < 10.0:
        qa_issues.append(f"Diagram appears near-blank (stddev={stddev:.1f}).")

    artifact = VisualArtifact(
        artifact_type="png",
        file_path=str(out_file),
        width=img.width,
        height=img.height,
        page_count=1,
        qa_passed=len(qa_issues) == 0,
        qa_issues=qa_issues,
    )
    return verify_visual_artifact(artifact)


def verify_visual_artifact(artifact: VisualArtifact) -> VisualArtifact:
    """Deterministic binary + dimension QA check before publishing."""
    if artifact.artifact_type == "none":
        return artifact

    issues = list(artifact.qa_issues)
    path = Path(artifact.file_path)
    if not path.exists() or path.stat().st_size < 1024:
        issues.append("Rendered visual file is missing or suspiciously small (<1KB).")
    else:
        header = path.read_bytes()[:8]
        if artifact.artifact_type == "png" and not header.startswith(b"\x89PNG"):
            issues.append("PNG file header invalid.")
        if artifact.artifact_type == "pdf" and not header.startswith(b"%PDF"):
            issues.append("PDF file header invalid.")
        if artifact.width != CANVAS_WIDTH or artifact.height != CANVAS_HEIGHT:
            issues.append(f"Unexpected dimensions {artifact.width}x{artifact.height} (expected 1080x1350).")

    artifact.qa_issues = issues
    artifact.qa_passed = len(issues) == 0
    return artifact
