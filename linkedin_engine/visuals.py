"""Programmatic 1080x1350 (4:5 portrait) PNG diagram & PDF carousel renderer + deterministic QA."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import re
from typing import Any, Iterable

import httpx
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from linkedin_engine.models import DiagramSpec, SlideSpec, VisualArtifact, WitCardSpec
from linkedin_engine.ssl_init import init_ssl

OPENAI_DEFAULT_IMAGE_MODEL = "gpt-image-2"
OPENAI_IMAGE_FALLBACK_MODELS: tuple[str, ...] = ("gpt-image-2", "gpt-image-1", "dall-e-3")

OPENAI_IMAGE_COST_PER_IMAGE_USD: dict[str, float] = {
    "gpt-image-2": 0.032,
    "gpt-image-1": 0.063,
    "dall-e-3": 0.080,
}
OPENAI_IMAGE_TOKEN_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-image-2": (5.00, 20.00),
    "gpt-image-1": (5.00, 40.00),
}

CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1350

# Crisp light-mode engineering publication / whiteboard palette (matches Priyansh's real top visuals)
BG_COLOR = (255, 255, 255)        # Pure white #FFFFFF
CARD_COLOR = (248, 250, 252)      # Soft slate #F8FAFC
CARD_HIGHLIGHT = (240, 253, 250)  # Soft teal tint #F0FDFA
CARD_BEFORE_BG = (254, 242, 242)  # Soft coral tint #FEF2F2
CARD_AFTER_BG = (240, 253, 244)   # Soft emerald tint #F0FDF4
BORDER_COLOR = (203, 213, 225)    # Clean slate border #CBD5E1
ACCENT_PRIMARY = (13, 148, 136)   # Crisp teal #0D9488
ACCENT_BLUE = (37, 99, 235)       # Technical blue #2563EB
ACCENT_EMERALD = (22, 163, 74)    # Emerald green #16A34A
ACCENT_WARN = (220, 38, 38)       # Coral red #DC2626 for failure modes / before states
TEXT_PRIMARY = (15, 23, 42)       # Deep navy #0F172A
TEXT_MUTED = (71, 85, 105)        # Slate #475569
CODE_BG = (241, 245, 249)         # Light slate code box #F1F5F9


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
        # Clean Before-vs-After / side-by-side comparison table layout
        col_w = (CANVAS_WIDTH - 144 - 36) // 2
        per_col = (len(nodes) + 1) // 2
        card_h = min(210, max(130, (available_h - (per_col - 1) * 24) // max(per_col, 1)))
        for i, node in enumerate(nodes):
            col = i % 2
            row = i // 2
            x0 = 72 + col * (col_w + 36)
            y0 = cursor_y + row * (card_h + 24)
            is_before = node.highlight or (col == 0 and not any(n.highlight for n in nodes))
            outline = ACCENT_WARN if node.highlight else (ACCENT_BLUE if col == 0 else ACCENT_EMERALD)
            fill = CARD_BEFORE_BG if node.highlight else (CARD_COLOR if col == 0 else CARD_AFTER_BG)
            draw.rounded_rectangle([(x0, y0), (x0 + col_w, y0 + card_h)], radius=18, fill=fill, outline=outline, width=3)
            # Numbered step circle top-right
            cx, cy = x0 + col_w - 34, y0 + 34
            draw.ellipse([(cx - 18, cy - 18), (cx + 18, cy + 18)], fill=outline)
            nb = draw.textbbox((0, 0), str(i + 1), font=_load_font(22, bold=True))
            draw.text((cx - (nb[2] - nb[0]) // 2, cy - (nb[3] - nb[1]) // 2 - 2), str(i + 1), fill=BG_COLOR, font=_load_font(22, bold=True))
            nt_lines, _ = _wrap_text(draw, node.title, font_node_title, col_w - 80, max_lines=2)
            ns_lines, _ = _wrap_text(draw, node.subtitle, font_node_sub, col_w - 44, max_lines=3)
            ty = y0 + 20
            for nl in nt_lines:
                draw.text((x0 + 22, ty), nl, fill=outline if is_before else TEXT_PRIMARY, font=font_node_title)
                ty += 40
            ty += 6
            for sl in ns_lines:
                draw.text((x0 + 22, ty), sl, fill=TEXT_MUTED, font=font_node_sub)
                ty += 32
    else:
        # Clean light-mode engineering whiteboard flow with numbered step circles & directional arrows
        gap = 40
        card_h = min(168, max(115, (available_h - max(len(nodes) - 1, 0) * gap) // max(len(nodes), 1)))
        for i, node in enumerate(nodes):
            y0 = cursor_y + i * (card_h + gap)
            outline = ACCENT_WARN if node.highlight else (ACCENT_PRIMARY if i % 2 == 0 else ACCENT_BLUE)
            fill = CARD_BEFORE_BG if node.highlight else (CARD_HIGHLIGHT if i % 2 == 0 else CARD_COLOR)
            draw.rounded_rectangle([(84, y0), (CANVAS_WIDTH - 84, y0 + card_h)], radius=18, fill=fill, outline=outline, width=3)
            # Numbered step circle
            cx, cy = 138, y0 + card_h // 2
            draw.ellipse([(cx - 28, cy - 28), (cx + 28, cy + 28)], fill=outline)
            step_lbl = str(i + 1)
            sb = draw.textbbox((0, 0), step_lbl, font=font_node_title)
            draw.text((cx - (sb[2] - sb[0]) // 2, cy - (sb[3] - sb[1]) // 2 - 3), step_lbl, fill=BG_COLOR, font=font_node_title)

            nt_lines, _ = _wrap_text(draw, node.title, font_node_title, CANVAS_WIDTH - 310, max_lines=2)
            ns_lines, _ = _wrap_text(draw, node.subtitle, font_node_sub, CANVAS_WIDTH - 310, max_lines=2)
            ty = y0 + 20
            for nl in nt_lines:
                draw.text((190, ty), nl, fill=TEXT_PRIMARY, font=font_node_title)
                ty += 38
            for sl in ns_lines:
                draw.text((190, ty + 4), sl, fill=TEXT_MUTED, font=font_node_sub)
                ty += 30

            # Downward directional arrow connector
            if i < len(nodes) - 1:
                ax = CANVAS_WIDTH // 2
                ay0 = y0 + card_h + 4
                ay1 = y0 + card_h + gap - 6
                draw.line([(ax, ay0), (ax, ay1)], fill=ACCENT_BLUE, width=4)
                draw.polygon([(ax - 11, ay1 - 11), (ax + 11, ay1 - 11), (ax, ay1 + 2)], fill=ACCENT_BLUE)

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


def render_wit_card_png(
    spec: WitCardSpec,
    output_path: str | Path,
    *,
    author_name: str = "Priyansh Pal",
    author_handle: str = "priyansh-pal-3529412a4",
) -> VisualArtifact:
    """Render a crisp 1080x1350 light-mode 2-panel 'Expectation vs. Reality' / insight visual card PNG."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    qa_issues: list[str] = []

    img = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(img)

    # Dual-tone top bar (teal -> blue publication header)
    draw.rectangle([(0, 0), (CANVAS_WIDTH // 2, 14)], fill=ACCENT_PRIMARY)
    draw.rectangle([(CANVAS_WIDTH // 2, 0), (CANVAS_WIDTH, 14)], fill=ACCENT_BLUE)

    font_kicker = _load_font(23, bold=True)
    font_headline = _load_font(52, bold=True)
    font_panel_label = _load_font(24, bold=True)
    font_panel_body = _load_font(35, bold=False)
    font_vs = _load_font(26, bold=True)
    font_takeaway = _load_font(28, bold=True)
    font_footer = _load_font(22, bold=False)
    font_handle = _load_font(22, bold=True)

    # Kicker pill
    kicker = (spec.kicker or "EXPECTATION VS REALITY").strip().upper()
    k_bbox = draw.textbbox((0, 0), kicker, font=font_kicker)
    k_w = (k_bbox[2] - k_bbox[0]) + 44
    draw.rounded_rectangle([(72, 58), (72 + k_w, 108)], radius=24, fill=CARD_HIGHLIGHT, outline=ACCENT_PRIMARY, width=2)
    draw.text((94, 70), kicker, fill=ACCENT_PRIMARY, font=font_kicker)

    # Headline
    h_lines, h_trunc = _wrap_text(draw, spec.headline.strip(), font_headline, CANVAS_WIDTH - 144, max_lines=3)
    if h_trunc:
        qa_issues.append("Wit card headline truncated.")
    cursor_y = 142
    for line in h_lines:
        draw.text((72, cursor_y), line, fill=TEXT_PRIMARY, font=font_headline)
        cursor_y += 64

    # Two stacked high-contrast panels
    panel_top = max(cursor_y + 28, 300)
    takeaway_reserve = 180 if spec.takeaway.strip() else 36
    footer_top = CANVAS_HEIGHT - 106
    usable_h = (footer_top - takeaway_reserve) - panel_top
    vs_gap = 46
    panel_h = max(220, (usable_h - vs_gap) // 2)

    if not spec.left_body.strip() or not spec.right_body.strip():
        qa_issues.append("Wit card requires both left_body and right_body.")

    def _draw_panel(
        y0: int,
        height: int,
        label: str,
        body: str,
        *,
        fill: tuple[int, int, int],
        outline: tuple[int, int, int],
        accent: tuple[int, int, int],
    ) -> None:
        draw.rounded_rectangle([(72, y0), (CANVAS_WIDTH - 72, y0 + height)], radius=24, fill=fill, outline=outline, width=3)
        # Left vertical accent bar inside panel
        draw.rounded_rectangle([(72, y0 + 22), (82, y0 + height - 22)], radius=4, fill=accent)
        # Label pill
        lbl = label.strip().upper()
        lb = draw.textbbox((0, 0), lbl, font=font_panel_label)
        lw = (lb[2] - lb[0]) + 32
        draw.rounded_rectangle([(110, y0 + 26), (110 + lw, y0 + 66)], radius=14, fill=BG_COLOR, outline=accent, width=2)
        draw.text((126, y0 + 34), lbl, fill=accent, font=font_panel_label)
        # Body text
        b_lines, _ = _wrap_text(draw, body.strip(), font_panel_body, CANVAS_WIDTH - 224, max_lines=5)
        ty = y0 + 92
        for bl in b_lines:
            draw.text((110, ty), bl, fill=TEXT_PRIMARY, font=font_panel_body)
            ty += 48

    _draw_panel(
        panel_top,
        panel_h,
        spec.left_label or "BEFORE / EXPECTATION",
        spec.left_body,
        fill=CARD_BEFORE_BG,
        outline=ACCENT_WARN,
        accent=ACCENT_WARN,
    )

    # Center directional arrow / VS badge between Before and After panels
    vs_cy = panel_top + panel_h + vs_gap // 2
    vs_cx = CANVAS_WIDTH // 2
    draw.line([(120, vs_cy), (CANVAS_WIDTH - 120, vs_cy)], fill=BORDER_COLOR, width=2)
    draw.ellipse([(vs_cx - 34, vs_cy - 34), (vs_cx + 34, vs_cy + 34)], fill=BG_COLOR, outline=ACCENT_BLUE, width=3)
    vs_b = draw.textbbox((0, 0), "VS", font=font_vs)
    draw.text((vs_cx - (vs_b[2] - vs_b[0]) // 2, vs_cy - (vs_b[3] - vs_b[1]) // 2 - 3), "VS", fill=ACCENT_BLUE, font=font_vs)

    _draw_panel(
        panel_top + panel_h + vs_gap,
        panel_h,
        spec.right_label or "AFTER / REALITY",
        spec.right_body,
        fill=CARD_AFTER_BG,
        outline=ACCENT_EMERALD,
        accent=ACCENT_EMERALD,
    )

    # Bottom takeaway strip
    if spec.takeaway.strip():
        tk_lines, _ = _wrap_text(draw, spec.takeaway.strip(), font_takeaway, CANVAS_WIDTH - 196, max_lines=2)
        tk_h = len(tk_lines) * 38 + 32
        tk_y = footer_top - 22 - tk_h
        draw.rounded_rectangle([(72, tk_y), (CANVAS_WIDTH - 72, tk_y + tk_h)], radius=18, fill=CARD_COLOR, outline=ACCENT_PRIMARY, width=2)
        ty = tk_y + 16
        for tl in tk_lines:
            draw.text((98, ty), tl, fill=ACCENT_PRIMARY, font=font_takeaway)
            ty += 38

    # Subtle handle footer
    fy = CANVAS_HEIGHT - 84
    draw.line([(72, fy - 18), (CANVAS_WIDTH - 72, fy - 18)], fill=BORDER_COLOR, width=2)
    draw.text((72, fy), f"{author_name}  |  AI & Backend Systems", fill=TEXT_MUTED, font=font_footer)
    handle_lbl = f"in/{author_handle}" if author_handle else "FIELD NOTE"
    hb = draw.textbbox((0, 0), handle_lbl, font=font_handle)
    draw.text((CANVAS_WIDTH - 72 - (hb[2] - hb[0]), fy), handle_lbl, fill=ACCENT_PRIMARY, font=font_handle)

    img.save(out_file, "PNG", optimize=True)
    stddev = sum(ImageStat.Stat(img).stddev) / 3.0
    if stddev < 10.0:
        qa_issues.append(f"Wit card appears near-blank (stddev={stddev:.1f}).")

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


def build_editorial_image_prompt(
    *,
    topic_title: str,
    hook: str,
    visual_suggestion: str = "",
    caption_excerpt: str = "",
    narrative_perspective: str = "",
) -> str:
    """Build a focused art-direction prompt for a clean, post-matched editorial illustration/photo."""
    concept = (visual_suggestion or "").strip() or (
        f"Clean conceptual engineering visual illustrating: {topic_title}. {hook}"
    )
    excerpt = " ".join((caption_excerpt or "").split())[:260]
    return (
        "Create a sharp, modern editorial technical illustration on a clean off-white/light-studio "
        "background (4:5 portrait composition) tailored specifically to this LinkedIn engineering post.\n"
        f"POST TOPIC: {topic_title}\n"
        f"OPENING HOOK: {hook}\n"
        f"SPECIFIC VISUAL CONCEPT: {concept}\n"
        f"POST CONTEXT: {excerpt}\n"
        f"PERSPECTIVE: {narrative_perspective or 'technical_storytelling'}\n"
        "ART DIRECTION REQUIREMENTS:\n"
        "- Clean, minimalist high-craft editorial illustration (like Stripe Press, The Economist, "
        "or Linear engineering blog artwork) with deep navy, crisp teal (#0D9488), technical blue "
        "(#2563EB), warm coral accent (#DC2626), and generous pure-white breathing room. Keep EVERY "
        "icon, card, node, and graphic strictly inside the central 80% safe frame with generous "
        "outer white margins so nothing touches or clips near any edge.\n"
        "- Express the exact technical contrast or systems mechanism VISUALLY through clean isometric "
        "architecture blocks, structured lanes, memory grid tiles, queues, flow arrows, or minimal "
        "geometric metaphors.\n"
        "- STRICT NO-TEXT RULE: Do NOT render any words, letters, sentences, titles, watermarks, "
        "axis labels, or gibberish typography anywhere in the image. Purely visual storytelling with "
        "zero text so there is never garbled AI text."
    )


def _render_editorial_fallback_png(
    output_path: Path,
    *,
    topic_title: str,
    hook: str,
    visual_suggestion: str = "",
    author_name: str = "Priyansh Pal",
    author_handle: str = "priyansh-pal-3529412a4",
) -> VisualArtifact:
    """Deterministic light-mode 1080x1350 editorial visual card fallback when AI image API is disabled/unavailable."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    qa_issues: list[str] = []

    img = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(img)

    # Top dual-tone publication bar
    draw.rectangle([(0, 0), (CANVAS_WIDTH // 2, 14)], fill=ACCENT_PRIMARY)
    draw.rectangle([(CANVAS_WIDTH // 2, 0), (CANVAS_WIDTH, 14)], fill=ACCENT_BLUE)

    font_kicker = _load_font(23, bold=True)
    font_title = _load_font(48, bold=True)
    font_hook = _load_font(34, bold=False)
    font_section = _load_font(24, bold=True)
    font_body = _load_font(30, bold=False)
    font_footer = _load_font(22, bold=False)
    font_handle = _load_font(22, bold=True)

    # Kicker badge
    kicker = "SYSTEMS & AI FIELD NOTE"
    kb = draw.textbbox((0, 0), kicker, font=font_kicker)
    kw = (kb[2] - kb[0]) + 44
    draw.rounded_rectangle([(72, 58), (72 + kw, 108)], radius=24, fill=CARD_HIGHLIGHT, outline=ACCENT_PRIMARY, width=2)
    draw.text((94, 70), kicker, fill=ACCENT_PRIMARY, font=font_kicker)

    # Topic title
    t_lines, _ = _wrap_text(draw, topic_title.strip() or "Engineering Systems Insight", font_title, CANVAS_WIDTH - 144, max_lines=3)
    cursor_y = 144
    for line in t_lines:
        draw.text((72, cursor_y), line, fill=TEXT_PRIMARY, font=font_title)
        cursor_y += 60

    cursor_y += 26

    # Main hook card
    h_lines, _ = _wrap_text(draw, hook.strip() or topic_title.strip(), font_hook, CANVAS_WIDTH - 204, max_lines=5)
    hook_card_h = max(210, len(h_lines) * 48 + 76)
    draw.rounded_rectangle(
        [(72, cursor_y), (CANVAS_WIDTH - 72, cursor_y + hook_card_h)],
        radius=22,
        fill=CARD_COLOR,
        outline=ACCENT_BLUE,
        width=3,
    )
    draw.rounded_rectangle([(72, cursor_y + 22), (82, cursor_y + hook_card_h - 22)], radius=4, fill=ACCENT_BLUE)
    ty = cursor_y + 34
    for hl in h_lines:
        draw.text((112, ty), hl, fill=TEXT_PRIMARY, font=font_hook)
        ty += 48

    cursor_y += hook_card_h + 36

    # Visual concept card
    concept_text = (visual_suggestion or "").strip() or "Compare default assumptions against real workload behavior under concurrency."
    v_lines, _ = _wrap_text(draw, concept_text, font_body, CANVAS_WIDTH - 204, max_lines=6)
    footer_top = CANVAS_HEIGHT - 110
    concept_h = min(footer_top - cursor_y - 24, max(210, len(v_lines) * 42 + 96))
    if concept_h >= 150:
        draw.rounded_rectangle(
            [(72, cursor_y), (CANVAS_WIDTH - 72, cursor_y + concept_h)],
            radius=22,
            fill=CARD_HIGHLIGHT,
            outline=ACCENT_PRIMARY,
            width=2,
        )
        draw.text((110, cursor_y + 26), "ARCHITECTURAL MENTAL MODEL", fill=ACCENT_PRIMARY, font=font_section)
        ty = cursor_y + 70
        for vl in v_lines:
            if ty + 40 > cursor_y + concept_h - 14:
                break
            draw.text((110, ty), vl, fill=TEXT_PRIMARY, font=font_body)
            ty += 42

    # Footer
    fy = CANVAS_HEIGHT - 84
    draw.line([(72, fy - 18), (CANVAS_WIDTH - 72, fy - 18)], fill=BORDER_COLOR, width=2)
    draw.text((72, fy), f"{author_name}  |  AI & Backend Systems", fill=TEXT_MUTED, font=font_footer)
    handle_lbl = f"in/{author_handle}" if author_handle else "FIELD NOTE"
    hb = draw.textbbox((0, 0), handle_lbl, font=font_handle)
    draw.text((CANVAS_WIDTH - 72 - (hb[2] - hb[0]), fy), handle_lbl, fill=ACCENT_PRIMARY, font=font_handle)

    img.save(output_path, "PNG", optimize=True)
    stddev = sum(ImageStat.Stat(img).stddev) / 3.0
    if stddev < 10.0:
        qa_issues.append(f"Editorial fallback card appears near-blank (stddev={stddev:.1f}).")

    artifact = VisualArtifact(
        artifact_type="png",
        file_path=str(output_path),
        width=img.width,
        height=img.height,
        page_count=1,
        qa_passed=len(qa_issues) == 0,
        qa_issues=qa_issues,
    )
    return verify_visual_artifact(artifact)


def estimate_image_generation_cost_usd(
    model: str,
    *,
    size: str = "1024x1536",
    usage: Any | None = None,
) -> float:
    """Estimate USD cost for one OpenAI image generation call using response usage or calibrated flat rates."""
    lowered = (model or "").strip().lower()
    if usage is not None:
        explicit_cost = (
            usage.get("cost_usd") or usage.get("estimated_cost_usd")
            if isinstance(usage, dict)
            else (getattr(usage, "cost_usd", None) or getattr(usage, "estimated_cost_usd", None))
        )
        if explicit_cost is not None:
            try:
                val = float(explicit_cost)
                if val > 0.0:
                    return round(val, 6)
            except (TypeError, ValueError):
                pass

        in_tokens = (
            int(usage.get("input_tokens", 0) or 0)
            if isinstance(usage, dict)
            else int(getattr(usage, "input_tokens", 0) or 0)
        )
        out_tokens = (
            int(usage.get("output_tokens", 0) or 0)
            if isinstance(usage, dict)
            else int(getattr(usage, "output_tokens", 0) or 0)
        )
        if out_tokens > 0:
            for prefix, (in_rate, out_rate) in OPENAI_IMAGE_TOKEN_RATES_PER_1M.items():
                if lowered.startswith(prefix):
                    cost = (in_tokens / 1_000_000.0) * in_rate + (out_tokens / 1_000_000.0) * out_rate
                    return round(cost, 6)

    if lowered.startswith("dall-e-3"):
        return 0.040 if size == "1024x1024" else 0.080
    for prefix, flat_cost in OPENAI_IMAGE_COST_PER_IMAGE_USD.items():
        if lowered.startswith(prefix):
            return round(flat_cost, 6)
    return round(OPENAI_IMAGE_COST_PER_IMAGE_USD[OPENAI_DEFAULT_IMAGE_MODEL], 6)


def render_ai_editorial_image(
    *,
    output_path: str | Path,
    topic_title: str,
    hook: str,
    visual_suggestion: str = "",
    caption_excerpt: str = "",
    narrative_perspective: str = "",
    author_name: str = "Priyansh Pal",
    author_handle: str = "priyansh-pal-3529412a4",
    enable_ai_images: bool | None = None,
    image_model: str | None = None,
    image_client: Any | None = None,
) -> VisualArtifact:
    """Generate a post-matched 1080x1350 editorial illustration via OpenAI Images API with crisp Pillow fallback."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Determine whether live OpenAI image generation should run
    if enable_ai_images is None:
        env_flag = os.getenv("ENABLE_AI_IMAGES", "true").strip().lower()
        in_pytest = bool(os.getenv("PYTEST_CURRENT_TEST"))
        should_use_ai = (env_flag not in ("0", "false", "no")) and (
            image_client is not None or (not in_pytest and bool(os.getenv("OPENAI_API_KEY", "").strip()))
        )
    else:
        should_use_ai = bool(enable_ai_images) and (
            image_client is not None or bool(os.getenv("OPENAI_API_KEY", "").strip())
        )

    if not should_use_ai:
        return _render_editorial_fallback_png(
            out_file,
            topic_title=topic_title,
            hook=hook,
            visual_suggestion=visual_suggestion,
            author_name=author_name,
            author_handle=author_handle,
        )

    init_ssl()
    prompt = build_editorial_image_prompt(
        topic_title=topic_title,
        hook=hook,
        visual_suggestion=visual_suggestion,
        caption_excerpt=caption_excerpt,
        narrative_perspective=narrative_perspective,
    )

    preferred = (image_model or os.getenv("OPENAI_IMAGE_MODEL", "")).strip() or OPENAI_DEFAULT_IMAGE_MODEL
    model_candidates: list[str] = [preferred]
    for fb in OPENAI_IMAGE_FALLBACK_MODELS:
        if fb not in model_candidates:
            model_candidates.append(fb)

    client = image_client
    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "").strip(), timeout=120.0)

    raw_bytes: bytes | None = None
    used_model = ""
    used_size = "1024x1536"
    resp_usage: Any = None
    for cand_model in model_candidates:
        size = "1024x1792" if cand_model == "dall-e-3" else "1024x1536"
        kwargs: dict[str, Any] = {
            "model": cand_model,
            "prompt": prompt,
            "size": size,
            "n": 1,
        }
        if cand_model == "dall-e-3":
            kwargs["response_format"] = "b64_json"
        try:
            resp = client.images.generate(**kwargs)
            data_items = getattr(resp, "data", None) or []
            if not data_items:
                continue
            item = data_items[0]
            b64_str = getattr(item, "b64_json", None)
            img_url = getattr(item, "url", None)
            if b64_str:
                raw_bytes = base64.b64decode(b64_str)
                used_model = cand_model
                used_size = size
                resp_usage = getattr(resp, "usage", None)
                break
            if img_url:
                with httpx.Client(timeout=30.0, follow_redirects=True) as http:
                    dl = http.get(img_url)
                    dl.raise_for_status()
                    raw_bytes = dl.content
                used_model = cand_model
                used_size = size
                resp_usage = getattr(resp, "usage", None)
                break
        except Exception:
            continue

    if not raw_bytes:
        return _render_editorial_fallback_png(
            out_file,
            topic_title=topic_title,
            hook=hook,
            visual_suggestion=visual_suggestion,
            author_name=author_name,
            author_handle=author_handle,
        )

    img_cost = estimate_image_generation_cost_usd(used_model, size=used_size, usage=resp_usage)
    qa_issues: list[str] = []
    try:
        with Image.open(io.BytesIO(raw_bytes)) as src:
            rgb = src.convert("RGB")
            edge_rgb = rgb.getpixel((4, 4))
            fitted = ImageOps.pad(
                rgb,
                (CANVAS_WIDTH, CANVAS_HEIGHT),
                method=Image.Resampling.LANCZOS,
                color=edge_rgb,
                centering=(0.5, 0.5),
            )
            fitted.save(out_file, "PNG", optimize=True)
            stddev = sum(ImageStat.Stat(fitted).stddev) / 3.0
            if stddev < 10.0:
                qa_issues.append(f"AI editorial image appears near-blank (stddev={stddev:.1f}).")
            artifact = VisualArtifact(
                artifact_type="png",
                file_path=str(out_file),
                width=fitted.width,
                height=fitted.height,
                page_count=1,
                qa_passed=len(qa_issues) == 0,
                qa_issues=qa_issues,
                image_model=used_model,
                estimated_cost_usd=img_cost,
            )
            return verify_visual_artifact(artifact)
    except Exception:
        fb = _render_editorial_fallback_png(
            out_file,
            topic_title=topic_title,
            hook=hook,
            visual_suggestion=visual_suggestion,
            author_name=author_name,
            author_handle=author_handle,
        )
        fb.image_model = used_model
        fb.estimated_cost_usd = img_cost
        return fb


def load_prebuilt_pdf_artifact(
    pdf_path: str | Path,
    *,
    document_title: str = "After the Tap",
    expected_pages: int = 6,
) -> VisualArtifact:
    """Validate and wrap a pre-designed LinkedIn PDF document (e.g. After_the_Tap_01.pdf)."""
    path = Path(pdf_path)
    issues: list[str] = []
    page_count = 0
    if not path.exists() or not path.is_file():
        issues.append(f"Prebuilt PDF not found: {path}")
    else:
        raw = path.read_bytes()
        if len(raw) < 1024:
            issues.append("Prebuilt PDF is suspiciously small (<1KB).")
        if not raw.startswith(b"%PDF"):
            issues.append("Prebuilt PDF file header invalid.")
        detected_pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))
        page_count = detected_pages if detected_pages > 0 else max(1, int(expected_pages))

    return VisualArtifact(
        artifact_type="pdf",
        file_path=str(path),
        document_title=document_title[:70],
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        page_count=page_count,
        qa_passed=len(issues) == 0,
        qa_issues=issues,
    )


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


DASHBOARD_WIDTH = 1200
DASHBOARD_HEIGHT = 1500

# Modern slate/navy executive dashboard palette
DASH_BG = (11, 15, 25)
DASH_CARD = (18, 25, 40)
DASH_CARD_ALT = (23, 33, 54)
DASH_BORDER = (41, 56, 86)
DASH_GRID = (31, 43, 68)
DASH_TRACK = (28, 39, 62)
DASH_CYAN = (56, 189, 248)
DASH_INDIGO = (129, 140, 248)
DASH_EMERALD = (52, 211, 153)
DASH_EMERALD_BG = (16, 48, 42)
DASH_AMBER = (251, 146, 60)
DASH_AMBER_BG = (54, 34, 22)
DASH_ROSE = (251, 113, 133)
DASH_ROSE_BG = (56, 22, 34)
DASH_TEXT = (241, 245, 249)
DASH_SUB = (148, 163, 184)
DASH_DIM = (100, 116, 139)


def _format_compact_number(value: float | int) -> str:
    num = float(value)
    if abs(num) >= 1_000_000:
        return f"{num / 1_000_000:.1f}M"
    if abs(num) >= 10_000:
        return f"{num / 1_000:.1f}k"
    if abs(num) >= 1_000:
        return f"{num / 1_000:.2f}k" if num % 1000 != 0 else f"{int(num // 1000)}k"
    return f"{int(round(num)):,}"


def _truncate_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    bbox = draw.textbbox((0, 0), cleaned, font=font)
    if bbox[2] - bbox[0] <= max_width:
        return cleaned
    ellipsis = "..."
    lo, hi = 0, len(cleaned)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        trial = cleaned[:mid].rstrip(" .,;:-") + ellipsis
        tb = draw.textbbox((0, 0), trial, font=font)
        if tb[2] - tb[0] <= max_width:
            best = trial
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _fit_single_line_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    max_width: int,
    start_size: int,
    min_size: int = 20,
    bold: bool = True,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = start_size
    while size >= min_size:
        font = _load_font(size, bold=bold)
        bbox = draw.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= max_width:
            return font
        size -= 2
    return _load_font(min_size, bold=bold)


def render_weekly_analytics_dashboard_png(
    output_path: str | Path,
    *,
    report_date: str | None = None,
    current_followers: int = 0,
    weekly_follower_delta: int = 0,
    followers_target: int = 500000,
    follower_history: list[dict[str, Any]] | None = None,
    posts_shipped: int = 0,
    total_impressions: int = 0,
    total_saves: int = 0,
    total_comments: int = 0,
    total_reposts: int = 0,
    weekly_spend_usd: float = 0.0,
    slot_avg_impressions: dict[str, float] | None = None,
    format_avg_impressions: dict[str, float] | None = None,
    top_posts: list[dict[str, Any]] | None = None,
    double_down: str = "",
    stop_doing: str = "",
    author_name: str = "Priyansh Pal",
    adapter_name: str = "zernio",
) -> Path:
    """Render a modern 1200x1500 dark-mode weekly analytics executive dashboard PNG."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    date_label = report_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    base = Image.new("RGBA", (DASHBOARD_WIDTH, DASHBOARD_HEIGHT), (*DASH_BG, 255))
    overlay = Image.new("RGBA", (DASHBOARD_WIDTH, DASHBOARD_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(base)
    ov_draw = ImageDraw.Draw(overlay)

    # Top accent bar
    draw.rectangle([(0, 0), (740, 8)], fill=DASH_CYAN)
    draw.rectangle([(740, 0), (DASHBOARD_WIDTH, 8)], fill=DASH_INDIGO)

    # Fonts
    f_eyebrow = _load_font(15, bold=True)
    f_title = _load_font(36, bold=True)
    f_pill = _load_font(16, bold=True)
    f_kpi_label = _load_font(14, bold=True)
    f_kpi_sub = _load_font(15, bold=False)
    f_kpi_badge = _load_font(14, bold=True)
    f_sec_title = _load_font(18, bold=True)
    f_sec_sub = _load_font(15, bold=False)
    f_axis = _load_font(14, bold=False)
    f_bar_label = _load_font(16, bold=True)
    f_bar_val = _load_font(16, bold=True)
    f_row_hook = _load_font(16, bold=False)
    f_row_badge = _load_font(13, bold=True)
    f_row_stat = _load_font(15, bold=True)
    f_row_sub = _load_font(14, bold=False)
    f_strat_body = _load_font(16, bold=False)
    f_footer = _load_font(15, bold=False)

    # --- Header ---
    draw.text((48, 28), "LINKEDIN GROWTH ENGINE  |  WEEKLY EXECUTIVE SNAPSHOT", fill=DASH_CYAN, font=f_eyebrow)
    draw.text((48, 52), "Weekly Analytics Dashboard", fill=DASH_TEXT, font=f_title)

    header_pill = f"{date_label}  |  {author_name}"
    hp_bbox = draw.textbbox((0, 0), header_pill, font=f_pill)
    hp_w = (hp_bbox[2] - hp_bbox[0]) + 36
    draw.rounded_rectangle(
        [(DASHBOARD_WIDTH - 48 - hp_w, 42), (DASHBOARD_WIDTH - 48, 86)],
        radius=20,
        fill=DASH_CARD,
        outline=DASH_BORDER,
        width=2,
    )
    draw.text((DASHBOARD_WIDTH - 48 - hp_w + 18, 54), header_pill, fill=DASH_TEXT, font=f_pill)

    # --- KPI Hero Row (4 cards) ---
    kpi_y0, kpi_y1 = 122, 282
    kpi_w = 262
    kpi_gap = 18
    kpi_start_x = 49

    def _draw_kpi_card(idx: int) -> tuple[int, int]:
        x0 = kpi_start_x + idx * (kpi_w + kpi_gap)
        x1 = x0 + kpi_w
        draw.rounded_rectangle(
            [(x0, kpi_y0), (x1, kpi_y1)],
            radius=16,
            fill=DASH_CARD,
            outline=DASH_BORDER,
            width=2,
        )
        return x0, x1

    # Card 1: Followers + weekly delta badge + 500k goal progress bar
    x0, x1 = _draw_kpi_card(0)
    draw.text((x0 + 18, kpi_y0 + 16), "FOLLOWERS", fill=DASH_SUB, font=f_kpi_label)
    flw_str = f"{current_followers:,}"
    f_flw = _fit_single_line_font(draw, flw_str, max_width=kpi_w - 36, start_size=34)
    draw.text((x0 + 18, kpi_y0 + 40), flw_str, fill=DASH_TEXT, font=f_flw)

    delta_txt = f"{weekly_follower_delta:+,} (7D)"
    if weekly_follower_delta > 0:
        d_fg, d_bg = DASH_EMERALD, DASH_EMERALD_BG
    elif weekly_follower_delta < 0:
        d_fg, d_bg = DASH_ROSE, DASH_ROSE_BG
    else:
        d_fg, d_bg = DASH_SUB, DASH_TRACK
    db_box = draw.textbbox((0, 0), delta_txt, font=f_kpi_badge)
    db_w = (db_box[2] - db_box[0]) + 18
    draw.rounded_rectangle(
        [(x0 + 18, kpi_y0 + 84), (x0 + 18 + db_w, kpi_y0 + 108)],
        radius=10,
        fill=d_bg,
        outline=d_fg,
        width=1,
    )
    draw.text((x0 + 27, kpi_y0 + 88), delta_txt, fill=d_fg, font=f_kpi_badge)

    pct_goal = (current_followers / max(1, followers_target)) * 100.0
    track_x0, track_x1 = x0 + 18, x1 - 18
    track_y0, track_y1 = kpi_y0 + 120, kpi_y0 + 130
    draw.rounded_rectangle([(track_x0, track_y0), (track_x1, track_y1)], radius=5, fill=DASH_TRACK)
    if current_followers > 0:
        fill_w = max(8, int((track_x1 - track_x0) * min(1.0, current_followers / max(1, followers_target))))
        draw.rounded_rectangle([(track_x0, track_y0), (track_x0 + fill_w, track_y1)], radius=5, fill=DASH_CYAN)
    target_lbl = "500k" if followers_target == 500000 else _format_compact_number(followers_target)
    draw.text(
        (x0 + 18, kpi_y0 + 134),
        f"{pct_goal:.1f}% of {target_lbl} goal",
        fill=DASH_SUB,
        font=_load_font(13, bold=False),
    )

    # Card 2: 7D Impressions
    x0, x1 = _draw_kpi_card(1)
    draw.text((x0 + 18, kpi_y0 + 16), "7D IMPRESSIONS", fill=DASH_SUB, font=f_kpi_label)
    imp_str = f"{total_impressions:,}"
    f_imp = _fit_single_line_font(draw, imp_str, max_width=kpi_w - 36, start_size=34)
    draw.text((x0 + 18, kpi_y0 + 44), imp_str, fill=DASH_TEXT, font=f_imp)
    avg_imp_sub = (
        f"Avg {round(total_impressions / posts_shipped):,} / post"
        if posts_shipped > 0
        else "Awaiting 7D post metrics"
    )
    draw.text((x0 + 18, kpi_y0 + 102), avg_imp_sub, fill=DASH_SUB, font=f_kpi_sub)
    draw.rounded_rectangle([(x0 + 18, kpi_y1 - 16), (x1 - 18, kpi_y1 - 11)], radius=3, fill=DASH_CYAN)

    # Card 3: Saves + Comments
    x0, x1 = _draw_kpi_card(2)
    draw.text((x0 + 18, kpi_y0 + 16), "SAVES + COMMENTS", fill=DASH_SUB, font=f_kpi_label)
    eng_str = f"{total_saves + total_comments:,}"
    f_eng = _fit_single_line_font(draw, eng_str, max_width=kpi_w - 36, start_size=34)
    draw.text((x0 + 18, kpi_y0 + 44), eng_str, fill=DASH_TEXT, font=f_eng)
    draw.text(
        (x0 + 18, kpi_y0 + 102),
        f"{total_saves:,} saves  |  {total_comments:,} comments",
        fill=DASH_SUB,
        font=f_kpi_sub,
    )
    draw.rounded_rectangle([(x0 + 18, kpi_y1 - 16), (x1 - 18, kpi_y1 - 11)], radius=3, fill=DASH_INDIGO)

    # Card 4: Posts Shipped + Spend
    x0, x1 = _draw_kpi_card(3)
    draw.text((x0 + 18, kpi_y0 + 16), "POSTS SHIPPED (7D)", fill=DASH_SUB, font=f_kpi_label)
    posts_str = f"{posts_shipped}"
    f_posts = _fit_single_line_font(draw, posts_str, max_width=kpi_w - 36, start_size=34)
    draw.text((x0 + 18, kpi_y0 + 44), posts_str, fill=DASH_TEXT, font=f_posts)

    spend_txt = f"Spend: ${weekly_spend_usd:.2f}"
    sp_fg, sp_bg = (DASH_EMERALD, DASH_EMERALD_BG) if weekly_spend_usd <= 0.005 else (DASH_AMBER, DASH_AMBER_BG)
    sp_box = draw.textbbox((0, 0), spend_txt, font=f_kpi_badge)
    sp_w = (sp_box[2] - sp_box[0]) + 18
    draw.rounded_rectangle(
        [(x0 + 18, kpi_y0 + 96), (x0 + 18 + sp_w, kpi_y0 + 122)],
        radius=10,
        fill=sp_bg,
        outline=sp_fg,
        width=1,
    )
    draw.text((x0 + 27, kpi_y0 + 101), spend_txt, fill=sp_fg, font=f_kpi_badge)
    rep_txt = f"{total_reposts:,} reposts"
    rb = draw.textbbox((0, 0), rep_txt, font=f_kpi_sub)
    if x0 + 18 + sp_w + 10 + (rb[2] - rb[0]) <= x1 - 14:
        draw.text((x1 - 18 - (rb[2] - rb[0]), kpi_y0 + 101), rep_txt, fill=DASH_SUB, font=f_kpi_sub)
    draw.rounded_rectangle([(x0 + 18, kpi_y1 - 16), (x1 - 18, kpi_y1 - 11)], radius=3, fill=DASH_EMERALD)

    # --- Chart 1: Follower Growth Curve ---
    c1_x0, c1_y0, c1_x1, c1_y1 = 48, 302, 1152, 592
    draw.rounded_rectangle(
        [(c1_x0, c1_y0), (c1_x1, c1_y1)],
        radius=16,
        fill=DASH_CARD,
        outline=DASH_BORDER,
        width=2,
    )
    history = list(follower_history or [])
    draw.text((c1_x0 + 24, c1_y0 + 18), "FOLLOWER GROWTH CURVE", fill=DASH_TEXT, font=f_sec_title)
    hist_sub = f"{len(history)} daily snapshots" if history else "Awaiting daily snapshots"
    draw.text((c1_x0 + 276, c1_y0 + 21), f"|  {hist_sub}", fill=DASH_SUB, font=f_sec_sub)

    if len(history) >= 2:
        span_delta = int(history[-1]["total_followers"]) - int(history[0]["total_followers"])
        span_lbl = f"Window net: {span_delta:+,}"
    elif len(history) == 1:
        span_lbl = f"Latest: {int(history[0]['total_followers']):,}"
    else:
        span_lbl = f"Current: {current_followers:,}"
    sl_box = draw.textbbox((0, 0), span_lbl, font=f_kpi_badge)
    sl_w = (sl_box[2] - sl_box[0]) + 22
    draw.rounded_rectangle(
        [(c1_x1 - 24 - sl_w, c1_y0 + 16), (c1_x1 - 24, c1_y0 + 42)],
        radius=12,
        fill=DASH_CARD_ALT,
        outline=DASH_CYAN,
        width=1,
    )
    draw.text((c1_x1 - 24 - sl_w + 11, c1_y0 + 21), span_lbl, fill=DASH_CYAN, font=f_kpi_badge)

    px0, px1 = c1_x0 + 82, c1_x1 - 36
    py0, py1 = c1_y0 + 68, c1_y1 - 48

    if not history:
        # Clean empty state
        for frac in (0.0, 0.5, 1.0):
            gy = int(py0 + frac * (py1 - py0))
            draw.line([(px0, gy), (px1, gy)], fill=DASH_GRID, width=1)
        empty_msg = "No follower history captured yet — run sync-analytics daily to populate this chart."
        eb = draw.textbbox((0, 0), empty_msg, font=f_sec_sub)
        draw.text(
            ((px0 + px1 - (eb[2] - eb[0])) // 2, (py0 + py1) // 2 - 10),
            empty_msg,
            fill=DASH_SUB,
            font=f_sec_sub,
        )
    elif len(history) == 1:
        pt = history[0]
        val = int(pt["total_followers"])
        pt_date = str(pt["date"])
        mid_y = (py0 + py1) // 2
        for frac, lbl_val in ((0.0, val + 50), (0.5, val), (1.0, max(0, val - 50))):
            gy = int(py0 + frac * (py1 - py0))
            draw.line([(px0, gy), (px1, gy)], fill=DASH_GRID, width=1)
            yl = f"{int(lbl_val):,}"
            yb = draw.textbbox((0, 0), yl, font=f_axis)
            draw.text((px0 - 12 - (yb[2] - yb[0]), gy - 8), yl, fill=DASH_DIM, font=f_axis)

        cx = (px0 + px1) // 2
        draw.line([(px0, mid_y), (px1, mid_y)], fill=(42, 74, 108), width=2)
        ov_draw.ellipse([(cx - 18, mid_y - 18), (cx + 18, mid_y + 18)], fill=(*DASH_CYAN, 65))
        draw.ellipse([(cx - 8, mid_y - 8), (cx + 8, mid_y + 8)], fill=DASH_CYAN, outline=DASH_TEXT, width=2)
        callout = f"{pt_date}: {val:,} followers"
        cb = draw.textbbox((0, 0), callout, font=f_kpi_badge)
        cw = (cb[2] - cb[0]) + 22
        draw.rounded_rectangle(
            [(cx - cw // 2, mid_y - 46), (cx + cw // 2, mid_y - 18)],
            radius=10,
            fill=DASH_CARD_ALT,
            outline=DASH_CYAN,
            width=1,
        )
        draw.text((cx - (cb[2] - cb[0]) // 2, mid_y - 41), callout, fill=DASH_TEXT, font=f_kpi_badge)
        short_d = pt_date[-5:] if len(pt_date) >= 5 else pt_date
        db_x = draw.textbbox((0, 0), short_d, font=f_axis)
        draw.text((cx - (db_x[2] - db_x[0]) // 2, py1 + 10), short_d, fill=DASH_SUB, font=f_axis)
    else:
        vals = [int(item["total_followers"]) for item in history]
        vmin, vmax = min(vals), max(vals)
        if vmin == vmax:
            pad = max(10, int(vmax * 0.02))
            y_lo = max(0.0, float(vmin - pad))
            y_hi = float(vmax + pad)
        else:
            span = float(vmax - vmin)
            y_lo = max(0.0, float(vmin) - span * 0.18)
            y_hi = float(vmax) + span * 0.18
        if y_hi <= y_lo:
            y_hi = y_lo + 10.0

        # Gridlines & Y-axis labels
        grid_steps = 3
        small_span = (y_hi - y_lo) < 1000.0
        for g in range(grid_steps + 1):
            frac = g / grid_steps
            gy = int(py0 + frac * (py1 - py0))
            draw.line([(px0, gy), (px1, gy)], fill=DASH_GRID, width=1)
            tick_v = y_hi - frac * (y_hi - y_lo)
            yl = f"{int(round(tick_v)):,}" if small_span else _format_compact_number(tick_v)
            yb = draw.textbbox((0, 0), yl, font=f_axis)
            draw.text((px0 - 12 - (yb[2] - yb[0]), gy - 8), yl, fill=DASH_DIM, font=f_axis)

        n = len(history)
        coords: list[tuple[int, int]] = []
        for idx, item in enumerate(history):
            x = int(px0 + (idx / (n - 1)) * (px1 - px0))
            norm = (float(item["total_followers"]) - y_lo) / (y_hi - y_lo)
            y = int(py1 - norm * (py1 - py0))
            coords.append((x, y))

        # Filled area under curve on translucent overlay
        area_poly = list(coords) + [(coords[-1][0], py1), (coords[0][0], py1)]
        ov_draw.polygon(area_poly, fill=(*DASH_CYAN, 42))

        # Line curve
        draw.line(coords, fill=DASH_CYAN, width=4, joint="curve")

        # Point markers
        step_dot = 1 if n <= 16 else max(1, n // 12)
        for idx, (cx, cy) in enumerate(coords):
            if idx == n - 1:
                ov_draw.ellipse([(cx - 14, cy - 14), (cx + 14, cy + 14)], fill=(*DASH_CYAN, 70))
                draw.ellipse([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=DASH_TEXT, outline=DASH_CYAN, width=3)
            elif idx == 0 or idx % step_dot == 0:
                draw.ellipse([(cx - 4, cy - 4), (cx + 4, cy + 4)], fill=DASH_CYAN)

        # Latest point callout pill
        lx, ly = coords[-1]
        last_lbl = f"{vals[-1]:,}"
        lb = draw.textbbox((0, 0), last_lbl, font=f_kpi_badge)
        lw = (lb[2] - lb[0]) + 18
        pill_x1 = min(px1, lx + lw // 2)
        pill_x0 = pill_x1 - lw
        pill_y0 = max(py0 - 12, ly - 42)
        draw.rounded_rectangle(
            [(pill_x0, pill_y0), (pill_x1, pill_y0 + 24)],
            radius=8,
            fill=DASH_CARD_ALT,
            outline=DASH_CYAN,
            width=1,
        )
        draw.text((pill_x0 + 9, pill_y0 + 4), last_lbl, fill=DASH_TEXT, font=f_kpi_badge)

        # X-axis labels (up to 6 evenly spaced)
        max_ticks = min(6, n)
        if max_ticks == n:
            tick_indices = list(range(n))
        else:
            tick_indices = sorted({round(i * (n - 1) / (max_ticks - 1)) for i in range(max_ticks)})
        for ti in tick_indices:
            d_raw = str(history[ti]["date"])
            short_d = d_raw[-5:] if len(d_raw) >= 5 else d_raw
            tb = draw.textbbox((0, 0), short_d, font=f_axis)
            tw = tb[2] - tb[0]
            tx = max(px0, min(px1 - tw, coords[ti][0] - tw // 2))
            draw.text((tx, py1 + 10), short_d, fill=DASH_SUB, font=f_axis)

    # --- Chart 2: Performance by Slot & Format (2 side-by-side cards) ---
    c2_y0, c2_y1 = 612, 912
    left_card = (48, c2_y0, 590, c2_y1)
    right_card = (610, c2_y0, 1152, c2_y1)

    def _draw_horizontal_bar_card(
        bounds: tuple[int, int, int, int],
        title: str,
        subtitle: str,
        rows: list[tuple[str, float, tuple[int, int, int]]],
    ) -> None:
        bx0, by0, bx1, by1 = bounds
        draw.rounded_rectangle([(bx0, by0), (bx1, by1)], radius=16, fill=DASH_CARD, outline=DASH_BORDER, width=2)
        draw.text((bx0 + 24, by0 + 18), title, fill=DASH_TEXT, font=f_sec_title)
        sb = draw.textbbox((0, 0), subtitle, font=f_sec_sub)
        draw.text((bx1 - 24 - (sb[2] - sb[0]), by0 + 20), subtitle, fill=DASH_SUB, font=f_sec_sub)

        max_val = max((v for _, v, _ in rows), default=0.0)
        bar_x0 = bx0 + 24
        bar_x1 = bx1 - 24
        bar_w = bar_x1 - bar_x0
        row_y = by0 + 62
        row_stride = 56 if len(rows) >= 4 else 74
        bar_h = 18 if len(rows) >= 4 else 22
        for label, val, color in rows:
            draw.text((bar_x0, row_y), label, fill=DASH_TEXT, font=f_bar_label)
            val_str = f"{int(round(val)):,} imp" if val > 0 else "—"
            vb = draw.textbbox((0, 0), val_str, font=f_bar_val)
            draw.text((bar_x1 - (vb[2] - vb[0]), row_y), val_str, fill=color if val > 0 else DASH_DIM, font=f_bar_val)

            ty0, ty1 = row_y + 26, row_y + 26 + bar_h
            draw.rounded_rectangle([(bar_x0, ty0), (bar_x1, ty1)], radius=8, fill=DASH_TRACK)
            if val > 0 and max_val > 0:
                fw = max(14, int(bar_w * (val / max_val)))
                draw.rounded_rectangle([(bar_x0, ty0), (bar_x0 + fw, ty1)], radius=8, fill=color)
            row_y += row_stride

    slot_map = slot_avg_impressions or {}
    fmt_map = format_avg_impressions or {}

    _draw_horizontal_bar_card(
        left_card,
        "PERFORMANCE BY SLOT",
        "Avg Impressions",
        [
            ("09:00 Personal", float(slot_map.get("morning_build", 0.0)), DASH_CYAN),
            ("13:00 Engineering", float(slot_map.get("afternoon_wit", 0.0)), DASH_INDIGO),
            ("20:00 Business", float(slot_map.get("evening_curiosity", 0.0)), DASH_EMERALD),
            ("17:00 Sun Tap", float(slot_map.get("sunday_after_the_tap", 0.0)), DASH_AMBER),
        ],
    )
    _draw_horizontal_bar_card(
        right_card,
        "PERFORMANCE BY FORMAT",
        "Avg Impressions",
        [
            ("PDF Carousel", float(fmt_map.get("pdf_carousel", 0.0)), DASH_INDIGO),
            ("Diagram Image", float(fmt_map.get("diagram_image", 0.0)), DASH_CYAN),
            ("Text Post", float(fmt_map.get("text", 0.0)), DASH_AMBER),
        ],
    )

    # --- Chart 3: Top Posts (7D) ---
    c3_x0, c3_y0, c3_x1, c3_y1 = 48, 932, 1152, 1262
    draw.rounded_rectangle(
        [(c3_x0, c3_y0), (c3_x1, c3_y1)],
        radius=16,
        fill=DASH_CARD,
        outline=DASH_BORDER,
        width=2,
    )
    draw.text((c3_x0 + 24, c3_y0 + 18), "TOP POSTS (LAST 7 DAYS)", fill=DASH_TEXT, font=f_sec_title)
    r_sub = "Ranked by conversion & reach"
    rsb = draw.textbbox((0, 0), r_sub, font=f_sec_sub)
    draw.text((c3_x1 - 24 - (rsb[2] - rsb[0]), c3_y0 + 20), r_sub, fill=DASH_SUB, font=f_sec_sub)

    posts_list = list(top_posts or [])[:5]
    if not posts_list:
        empty_posts = "No posts with 7D analytics yet — metrics populate after sync-analytics."
        epb = draw.textbbox((0, 0), empty_posts, font=f_sec_sub)
        draw.text(
            ((c3_x0 + c3_x1 - (epb[2] - epb[0])) // 2, (c3_y0 + c3_y1) // 2 + 4),
            empty_posts,
            fill=DASH_SUB,
            font=f_sec_sub,
        )
    else:
        max_post_imp = max((int(p.get("impressions", 0)) for p in posts_list), default=0)
        fmt_tag_map = {
            "pdf_carousel": ("PDF", DASH_INDIGO),
            "diagram_image": ("IMG", DASH_CYAN),
            "text": ("TXT", DASH_AMBER),
        }
        row_start_y = c3_y0 + 62
        row_stride = 50
        for idx, item in enumerate(posts_list):
            ry = row_start_y + idx * row_stride
            if idx % 2 == 0:
                draw.rounded_rectangle(
                    [(c3_x0 + 16, ry - 4), (c3_x1 - 16, ry + 38)],
                    radius=10,
                    fill=DASH_CARD_ALT,
                )

            # Rank pill
            rank_color = DASH_CYAN if idx == 0 else DASH_SUB
            draw.rounded_rectangle(
                [(c3_x0 + 24, ry + 4), (c3_x0 + 64, ry + 30)],
                radius=8,
                fill=DASH_TRACK,
                outline=rank_color,
                width=1,
            )
            rk_txt = f"#{idx + 1}"
            rkb = draw.textbbox((0, 0), rk_txt, font=f_row_badge)
            draw.text(
                (c3_x0 + 44 - (rkb[2] - rkb[0]) // 2, ry + 9),
                rk_txt,
                fill=rank_color,
                font=f_row_badge,
            )

            # Format tag pill
            fmt_tag, fmt_col = fmt_tag_map.get(str(item.get("format", "")), ("POST", DASH_SUB))
            draw.rounded_rectangle(
                [(c3_x0 + 74, ry + 4), (c3_x0 + 122, ry + 30)],
                radius=8,
                fill=DASH_BG,
                outline=fmt_col,
                width=1,
            )
            ftb = draw.textbbox((0, 0), fmt_tag, font=f_row_badge)
            draw.text(
                (c3_x0 + 98 - (ftb[2] - ftb[0]) // 2, ry + 9),
                fmt_tag,
                fill=fmt_col,
                font=f_row_badge,
            )

            # Truncated hook
            hook_raw = str(item.get("hook") or item.get("caption_preview") or "Untitled post")
            hook_txt = _truncate_to_width(draw, hook_raw, f_row_hook, max_width=430)
            draw.text((c3_x0 + 136, ry + 7), hook_txt, fill=DASH_TEXT, font=f_row_hook)

            # Horizontal bar
            imp = int(item.get("impressions", 0))
            saves = int(item.get("saves", 0))
            comments = int(item.get("comments", 0))
            bx0, bx1 = c3_x0 + 580, c3_x0 + 850
            by0, by1 = ry + 9, ry + 25
            draw.rounded_rectangle([(bx0, by0), (bx1, by1)], radius=7, fill=DASH_TRACK)
            if imp > 0 and max_post_imp > 0:
                fw = max(10, int((bx1 - bx0) * (imp / max_post_imp)))
                bar_col = DASH_CYAN if idx == 0 else DASH_INDIGO
                draw.rounded_rectangle([(bx0, by0), (bx0 + fw, by1)], radius=7, fill=bar_col)

            # Right metrics
            imp_lbl = f"{imp:,} imp"
            draw.text((bx1 + 16, ry + 8), imp_lbl, fill=DASH_TEXT, font=f_row_stat)
            eng_lbl = f"{saves}s / {comments}c"
            elb = draw.textbbox((0, 0), eng_lbl, font=f_row_sub)
            draw.text((c3_x1 - 26 - (elb[2] - elb[0]), ry + 9), eng_lbl, fill=DASH_CYAN, font=f_row_sub)

    # --- Bottom Strategist Strip (Double Down & Stop Doing) ---
    st_y0, st_y1 = 1282, 1432

    def _draw_strategist_card(
        bounds: tuple[int, int, int, int],
        badge: str,
        accent: tuple[int, int, int],
        badge_bg: tuple[int, int, int],
        body_text: str,
        placeholder: str,
    ) -> None:
        sx0, sy0, sx1, sy1 = bounds
        draw.rounded_rectangle([(sx0, sy0), (sx1, sy1)], radius=16, fill=DASH_CARD, outline=DASH_BORDER, width=2)
        draw.rounded_rectangle([(sx0, sy0 + 14), (sx0 + 6, sy1 - 14)], radius=3, fill=accent)

        bb = draw.textbbox((0, 0), badge, font=f_kpi_badge)
        bw = (bb[2] - bb[0]) + 20
        draw.rounded_rectangle(
            [(sx0 + 22, sy0 + 16), (sx0 + 22 + bw, sy0 + 40)],
            radius=10,
            fill=badge_bg,
            outline=accent,
            width=1,
        )
        draw.text((sx0 + 32, sy0 + 20), badge, fill=accent, font=f_kpi_badge)

        text_to_render = body_text.strip() or placeholder
        text_color = DASH_TEXT if body_text.strip() else DASH_SUB
        wrapped, _ = _wrap_text(draw, text_to_render, f_strat_body, (sx1 - sx0) - 46, max_lines=3)
        ty = sy0 + 52
        for line in wrapped:
            draw.text((sx0 + 22, ty), line, fill=text_color, font=f_strat_body)
            ty += 28

    _draw_strategist_card(
        (48, st_y0, 590, st_y1),
        "DOUBLE DOWN",
        DASH_EMERALD,
        DASH_EMERALD_BG,
        double_down,
        "Awaiting first full week of post performance & reader comments.",
    )
    _draw_strategist_card(
        (610, st_y0, 1152, st_y1),
        "STOP DOING",
        DASH_AMBER,
        DASH_AMBER_BG,
        stop_doing,
        "Weekly strategist will flag low-performing patterns after Sunday review.",
    )

    # --- Footer ---
    draw.line([(48, 1450), (DASHBOARD_WIDTH - 48, 1450)], fill=DASH_BORDER, width=1)
    draw.text(
        (48, 1462),
        f"{author_name}  |  Autonomous LinkedIn Growth Engine  |  Adapter: {adapter_name}",
        fill=DASH_SUB,
        font=f_footer,
    )
    goal_foot = f"Target: {followers_target:,} Followers"
    gfb = draw.textbbox((0, 0), goal_foot, font=f_footer)
    draw.text((DASHBOARD_WIDTH - 48 - (gfb[2] - gfb[0]), 1462), goal_foot, fill=DASH_CYAN, font=f_footer)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    composed.save(out_file, "PNG", optimize=True)
    return out_file
