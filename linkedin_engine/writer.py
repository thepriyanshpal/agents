"""Multi-format LinkedIn drafter grounded in Priyansh's voice, sources, and strategy weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from linkedin_engine.llm import LLMClientProtocol
from linkedin_engine.models import (
    ContentTag,
    DailySlot,
    DiagramNode,
    DiagramSpec,
    DraftContent,
    PostFormat,
    Series,
    SlideSpec,
    StrategyState,
    TopicCandidate,
    WeeklyRetrospective,
    WitCardSpec,
)
from linkedin_engine.visuals import render_carousel_pdf, render_diagram_png, render_wit_card_png

WRITER_SYSTEM_PROMPT = """You are ghostwriting an authentic technical LinkedIn post for Priyansh Pal.

CRITICAL RULES:
1. Return ONLY a single valid JSON object. No markdown fences, no commentary.
2. Employer-Safe First-Person Storytelling (ENCOURAGED): Realistic, gripping first-person engineering stories and dramatized debugging scenarios (e.g., a RAG service, an eval pipeline, a local inference test, a Kafka consumer, an internal automation) ARE encouraged so every post pulls readers in with lived tension. STRICT GUARDRAILS:
   - NEVER fabricate real employer/client secrets, real company names, private customer names, private personal details, or senior titles Priyansh does not hold.
   - For real named external companies, papers, or benchmarks (e.g., Discord, Stripe, Cloudflare, or a cited arXiv paper), stay strictly faithful to the cited SOURCE MATERIAL and NEVER pretend Priyansh built or operated that external company's system.
3. Staff/Principal-Engineer Technical Precision (NON-NEGOTIABLE): Every single technical mechanism, investigation step, root cause, config flag, code snippet, and before/after latency/throughput number MUST be 100% technically accurate, internally consistent, and plausible under Staff/Principal engineer scrutiny. NEVER make sloppy blanket claims (e.g., claiming Ollama has zero parallelism when OLLAMA_NUM_PARALLEL exists, or mixing staging/prod without explaining the exact architectural difference).
4. Core Positioning: Write for Engineering Managers, Staff/Principal engineers, AI founders, and serious builders. Embody Priyansh's honest arc — a curious early-career engineer (~1.5 YoE, Amdocs/Cognizant/IIT Mandi, Python/K8s/Docker/Kafka/Linux + deep applied AI/RAG/MCP engineering) who started out struggling and is visibly compounding into an exceptional systems engineer through first-principles depth, concrete debugging friction, and production rigor.
5. Priyansh's Bang-On Discovery Arc & Staccato 1-Line Rhythm (REQUIRED — NEVER spoil the answer in line 2):
   - Beat 1 (Bang-On Hook): 1-2 punchy lines (<=210 chars before 'see more') creating immediate tension/disbelief WITHOUT spoiling the root cause or answer in line 2 (100% original; NEVER recycle old hooks or benchmark phrasing).
   - Beat 2 (Wrong Assumptions ❌ + Investigation / Escalation): Short staccato 1-line beats showing what you tried first, what broke, and how the mystery escalated (❌ ... / ❌ ...) so the reader experiences the investigation step-by-step instead of getting a lecture.
   - Beat 3 (💡 Mental-Model Flip): One crisp conceptual inversion exposing the real layer or mechanism behind the failure.
   - Beat 4 (Concrete Technical Fix / Code / Config / ✅ Bullets): Exact mechanism, config flag, code snippet, or architecture change + plausible, technically coherent before/after outcome that passes Staff-engineer review.
   - Beat 5 (Hard-Hitting Emotional Punchline Takeaway): A sharp, memorable engineering/career punchline + one specific peer question leaving the reader feeling "I've felt that, I learned a real mental model, and I can do this too."
   - ZERO "AI trying-too-hard wit": NEVER write cutesy manufactured lines ("delightfully humbling", "decides to take a nap", coffee-shop/barista analogies replacing technical substance) or robotic "Mistake -> Spoiler -> Buzzwords -> Joke -> Engagement question" templates.
   - Formatting: Short 1-2 line staccato beats with blank-line breathing room (NEVER dense 3-4 line walls of text), 3-6 natural functional emojis (🚨, ❌, 💡, ✅, 📌, 😅 — hard cap <=8, plain text only, NEVER Unicode fake-bold), and 3-4 focused hashtags."""


class ContentWriter:
    """Generates and revises multi-format LinkedIn drafts + visual artifacts."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        profile: dict[str, Any],
        artifacts_dir: str | Path,
    ) -> None:
        self.llm = llm
        self.profile = profile
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def _voice_block(self) -> str:
        author = self.profile.get("author", {})
        positioning = self.profile.get("positioning", {})
        audience = self.profile.get("audience", {})
        style_anchors = self.profile.get("style_anchors", {})
        observations = self.profile.get("post_observations", {})
        voice = self.profile.get("voice", {})
        banned = ", ".join(self.profile.get("anti_slop", {}).get("banned_phrases", []))
        principles = "\n".join(f"- {p}" for p in voice.get("principles", []))
        proof = "\n".join(f"- {p}" for p in author.get("real_proof_points", []))
        readers = ", ".join(audience.get("primary_readers", []))
        signals = "\n".join(f"- {s}" for s in positioning.get("signals_to_demonstrate", []))
        pos_block = ""
        if positioning or audience:
            pos_block = (
                f"READER PROMISE: {positioning.get('reader_promise', 'I can do it too.')}\n"
                f"CAREER POSITIONING: {positioning.get('career_objective', '')}\n"
                f"NARRATIVE ARC: {positioning.get('narrative_arc', '')}\n"
                f"PRIMARY READERS (write to earn their respect): {readers}\n"
                f"SIGNALS TO DEMONSTRATE:\n{signals}\n"
            )
        anchors_block = ""
        if style_anchors:
            stories = "\n".join(
                f"- [{s.get('id', '')}] {s.get('anchor', '')} (Angle: {s.get('angle', '')})"
                for s in (style_anchors.get("public_story_bank") or [])
            )
            exclusions = "\n".join(
                f"- {ex}" for ex in (style_anchors.get("strict_exclusions") or [])
            )
            sig_hooks = style_anchors.get("signature_hooks") or []
            hooks_block = ""
            if sig_hooks:
                rendered_hooks = "\n".join(
                    f"  * ({h.get('pattern', 'signature')}): {repr(str(h.get('hook', '')).strip())}"
                    for h in sig_hooks
                    if str(h.get("hook", "")).strip()
                )
                hooks_block = (
                    "PRIYANSH'S SIGNATURE HOOK BAR (REQUIRED FOR EVERY SINGLE POST — ALL SLOTS, SERIES, DISSECTIONS & AI TAKES):\n"
                    "These are Priyansh's REAL high-performing opening hooks — STRUCTURAL ENERGY ONLY:\n"
                    "HARD ANTI-RECYCLING RULE: NEVER reuse their exact words, phrasing, premises, or 'blaming OpenAI / real culprit / "
                    "400+ incidents / Chocolate Officer / KPI smile' templates. Reusing >=4 consecutive words or >45% token overlap "
                    "with ANY benchmark hook or previously published post is an automatic deterministic HARD FAIL.\n"
                    f"{rendered_hooks}\n"
                    "HOOK CRAFT MANDATE:\n"
                    "- Internally brainstorm 3 distinct, 100% original candidate opening hooks (<=210 chars before 'see more'), then "
                    "select ONLY the single sharpest, most concrete, curiosity-gap hook.\n"
                    "- Every opening 1-3 lines MUST create immediate pull via original tension: concrete frustration, expectation "
                    "subversion, staccato constraint stack, misdiagnosis twist, minimalist reveal, or vivid human contrast.\n"
                    "- NEVER open with generic topic labels ('Today let's talk about...', 'In this post...', 'Here is how...', "
                    "'Let's break down...', 'As AI evolves...') or flat textbook summaries. Plain text only — zero Unicode fake-bold.\n"
                )
            anchors_block = (
                f"EDITORIAL SPECIFICITY RULE: {style_anchors.get('editorial_rule', '')}\n"
                f"PUBLIC-SAFE STORY ANCHORS (reference ONLY when naturally relevant; never embellish beyond facts):\n{stories}\n"
                f"HARD PRIVACY & INTEGRITY EXCLUSIONS:\n{exclusions}\n"
                f"{hooks_block}"
            )
        obs_block = ""
        if observations:
            wins = "\n".join(f"- {w}" for w in (observations.get("winning_patterns") or []))
            flops = "\n".join(f"- {f}" for f in (observations.get("underperforming_patterns") or []))
            obs_block = (
                f"HISTORICAL POST OBSERVATIONS (PRIYANSH'S REAL LINKEDIN DATA):\n"
                f"What worked:\n{wins}\n"
                f"What flopped (avoid):\n{flops}\n"
                f"Synthesis: {observations.get('editorial_synthesis', '')}\n"
            )
        return (
            f"AUTHOR: {author.get('name', 'Priyansh Pal')} ({author.get('role', 'Software Engineer')})\n"
            f"BACKGROUND: {author.get('background_summary', '')}\n"
            f"{pos_block}"
            f"{anchors_block}"
            f"{obs_block}"
            f"VERIFIED PROOF POINTS (only reference these if directly relevant):\n{proof}\n"
            f"VOICE PERSONA: {voice.get('persona', '')}\n"
            f"PRINCIPLES:\n{principles}\n"
            f"HARD-BANNED PHRASES: {banned}\n"
        )

    def _slot_block(self, slot: DailySlot) -> str:
        slots_cfg = self.profile.get("daily_slots") or {}
        cfg = slots_cfg.get(slot) or {}
        label = str(cfg.get("label") or slot)
        min_c = int(cfg.get("caption_min_chars", 350))
        max_c = int(cfg.get("caption_max_chars", 1900))
        tone = str(cfg.get("tone") or "").strip()
        guidance = str(cfg.get("guidance") or "").strip()

        if slot == "afternoon_wit":
            extra = (
                "- HUMAN RULE: NOT every post is an accomplishment. Realistic, employer-safe dramatized first-person debugging "
                "micro-stories (e.g., a RAG service, an eval pipeline, a local inference test, an internal automation) ARE encouraged! "
                "Zero employer/client secrets, zero bragging, zero 'AI trying-too-hard wit' ('delightfully humbling', "
                "'decides to take a nap', coffee-shop/barista analogies), zero 'Mistake -> Spoiler -> Buzzwords -> Joke -> Question' templates.\n"
                "- STRUCTURE (Discovery-Driven Staccato Rhythm): 1-2 line staccato beats + 3-5 natural emojis (300-850 chars): "
                "Bang-on Hook (NO line-2 spoiler) -> Wrong Assumptions (❌) -> Investigation / Escalation -> 💡 Mental-Model Flip -> "
                "Concrete Technical Fix / Config / ✅ Bullets (100% Staff-engineer accurate) -> Hard-Hitting Punchline Takeaway + peer question, "
                "paired with a crisp light-mode 1080x1350 2-panel Expectation vs. Reality visual card."
            )
        elif slot == "evening_curiosity":
            extra = (
                "- HUMAN RULE: NOT every post is an accomplishment. Realistic employer-safe first-person debugging stories OR "
                "honest 'I dug into...' / 'When you look at how X handles...' curiosity are BOTH great! "
                "Zero employer/client secrets, zero 'AI trying-too-hard wit' or coffee-shop analogies.\n"
                "- STRUCTURE (Discovery-Driven Staccato Rhythm): 1-2 line staccato beats + 3-5 natural emojis (350-1200 chars): "
                "Bang-on Hook (NO line-2 spoiler) -> Wrong Assumptions (❌) -> Investigation / Escalation -> 💡 Mental-Model Flip -> "
                "Concrete Technical Fix / Mechanism / ✅ Bullets (100% Staff-engineer accurate) -> Hard-Hitting Punchline Takeaway + authentic open question "
                "+ crisp light-mode 1080x1350 2-panel insight visual card."
            )
        else:
            extra = (
                "- HUMAN RULE: Realistic employer-safe first-person engineering stories (RAG service, eval pipeline, inference test, "
                "internal automation) and deep system breakdowns are BOTH great — zero employer/client secrets and zero fake guru authority. "
                "Use the staccato 1-line discovery rhythm (Hook without line-2 spoiler -> Wrong Assumptions ❌ -> Investigation -> "
                "💡 Mental-Model Flip -> Concrete Fix/Code/✅ Bullets -> Hard-Hitting Punchline) with 100% Staff-engineer precision."
            )

        return (
            f"DAILY SLOT FLAVOR (REQUIRED — match this energy):\n"
            f"- Slot: {slot} ({label})\n"
            f"- Length Budget: {min_c}-{max_c} characters\n"
            f"- Tone: {tone}\n"
            f"- Guidance: {guidance}\n"
            f"{extra}\n"
        )

    def _format_schema_hint(self, post_format: PostFormat, slot: DailySlot = "morning_build") -> str:
        if post_format == "pdf_carousel":
            return """{
  "hook": "First 2 lines (<=210 chars) creating genuine technical curiosity",
  "caption": "Full LinkedIn post text (500-1400 chars) starting with the exact hook, summarizing the insight, teasing the swipeable slides, ending with a sharp engineering question",
  "hashtags": ["#AIEngineering", "#LLMs", "#SoftwareEngineering"],
  "document_title": "Concise swipeable carousel title (<=70 chars)",
  "slides": [
    {"slide_number": 1, "kicker": "DEEP DIVE", "headline": "Cover headline", "bullets": ["1-line promise"], "callout": "Swipe to see exact failure modes ->", "code_or_metric": ""},
    {"slide_number": 2, "kicker": "THE MECHANISM", "headline": "...", "bullets": ["...", "..."], "callout": "...", "code_or_metric": "..."}
  ],
  "sources_used": ["Exact source title or URL used"]
}
Provide 6 to 8 high-density slides (Slide 1 = cover, middle slides = mechanism + failure modes + fix, final slide = crisp takeaway checklist)."""

        if post_format == "diagram_image":
            slot_cfg = (self.profile.get("daily_slots") or {}).get(slot) or {}
            if slot_cfg.get("visual_style") == "wit_card" or slot in ("afternoon_wit", "evening_curiosity"):
                char_hint = "300-850 chars" if slot == "afternoon_wit" else "350-1200 chars"
                left_default = "EXPECTATION" if slot == "afternoon_wit" else "WHAT I THOUGHT"
                right_default = "REALITY" if slot == "afternoon_wit" else "WHAT ACTUALLY HAPPENED"
                return f"""{{
  "hook": "100% original scroll-stopping opening 1-2 lines (<=210 chars; NEVER reuse any benchmark hook wording/premise)",
  "caption": "Full LinkedIn post text ({char_hint}) starting with the exact hook, written in scannable 1-2 line punchy blocks with 2-4 natural emojis, real relatability/struggle, ONE sharp concrete engineering takeaway, and an authentic closing question",
  "hashtags": ["#AIEngineering", "#SoftwareEngineering", "#LLMs"],
  "wit_card": {{
    "kicker": "EXPECTATION VS REALITY",
    "headline": "Punchy 1-line visual card title (<=55 chars)",
    "left_label": "{left_default}",
    "left_body": "Crisp 1-2 sentence setup or common engineering assumption (<=130 chars)",
    "right_label": "{right_default}",
    "right_body": "Sharp, relatable engineering reality or ironic punchline grounded in source (<=130 chars)",
    "takeaway": "1 concrete, save-worthy engineering takeaway line (<=95 chars)"
  }},
  "sources_used": ["Exact source title or URL used"]
}}"""
            return """{
  "hook": "100% original scroll-stopping opening 1-2 lines (<=210 chars; NEVER reuse any benchmark hook wording/premise)",
  "caption": "Full LinkedIn post text (600-1700 chars) starting with the exact hook, written in scannable 1-2 line punchy blocks with 2-4 natural emojis, real struggle/mechanism, and one concrete takeaway",
  "hashtags": ["#AIEngineering", "#BackendEngineering", "#LLMs"],
  "diagram": {
    "title": "Crisp diagram title (<=55 chars)",
    "subtitle": "1-line context",
    "layout": "flow or comparison",
    "nodes": [
      {"title": "Step / Component", "subtitle": "Short technical mechanism (<=90 chars)", "highlight": false},
      {"title": "Where It Breaks", "subtitle": "Exact bottleneck or ironic contrast", "highlight": true}
    ],
    "footer_takeaway": "1-line rule or sharp punchline engineers will save"
  },
  "sources_used": ["Exact source title or URL used"]
}
Provide 4 to 5 crisp diagram nodes."""

        if slot == "afternoon_wit":
            return """{
  "hook": "Short, punchy, dryly funny or painfully relatable first 1-2 lines (<=210 chars)",
  "caption": "Full LinkedIn post text (300-850 chars) starting with the exact hook. Crisp, human developer humor about AI/LLM/prod quirks — zero bragging, zero lecture, optional relatable closing line",
  "hashtags": ["#AIEngineering", "#SoftwareEngineering", "#LLMs"],
  "sources_used": ["Exact source title or URL used"]
}"""

        if slot == "evening_curiosity":
            return """{
  "hook": "Candid, conversational opening thought or reaction (<=210 chars)",
  "caption": "Full LinkedIn post text (350-1200 chars) starting with the exact hook. Honest 'still figuring this out' curiosity or reacting to a live engineering debate, ending with an authentic open question to spark discussion",
  "hashtags": ["#AIEngineering", "#SoftwareEngineering", "#LLMs"],
  "sources_used": ["Exact source title or URL used"]
}"""

        return """{
  "hook": "First 2 lines (<=210 chars) creating genuine technical curiosity",
  "caption": "Full LinkedIn post text (700-1900 chars) starting with the exact hook, clear short paragraphs, grounded mechanism/tradeoff, ending with a specific engineering question",
  "hashtags": ["#AIEngineering", "#Python", "#SoftwareEngineering"],
  "sources_used": ["Exact source title or URL used"]
}"""

    def _series_block(self, series: Series | None, episode_number: int | None) -> str:
        if series is None:
            return ""
        ep = episode_number if episode_number is not None else series.next_episode_number
        label = series.episode_label(ep)
        badge = series.episode_badge(ep)
        next_ep_hint = (
            f"Episode {ep + 1}/{series.total_episodes}"
            if series.total_episodes > 0 and ep < series.total_episodes
            else (f"Part {ep + 1}" if series.total_episodes == 0 else "series finale wrap-up")
        )
        return (
            f"RECURRING SERIES CONTEXT (REQUIRED):\n"
            f"- Series Title: {series.title}\n"
            f"- Episode Label: {label} (Visual Cover Badge: {badge})\n"
            f"- Series Premise: {series.premise}\n"
            f"- Continuity Rule: Open cleanly with '{label} — {series.title}:' or weave '{label}' "
            f"naturally into the first 2 lines (still <=210 chars before 'see more'). Keep the post "
            f"fully self-contained and deeply technical, and include one concise callback line near the "
            f"end teasing what is coming next ({next_ep_hint}) before your closing engineering question "
            f"so readers have a concrete reason to follow. Zero broetry or engagement bait.\n"
        )

    def _quota_block(self, content_tag: ContentTag, topic: TopicCandidate) -> str:
        if not content_tag:
            return ""
        quotas_cfg = self.profile.get("weekly_quotas") or {}
        if content_tag == "system_design_dissection":
            cfg = quotas_cfg.get("system_design_dissection") or {}
            company = topic.source_name.replace("System Design Dissection: ", "").strip() or "this engineering team"
            framing = str(cfg.get("framing") or "").replace("{company}", company).strip()
            hook_guidance = str(cfg.get("hook_guidance") or "").strip()
            return (
                "WEEKLY QUOTA — FAMOUS SOFTWARE SYSTEM DESIGN DISSECTION (REQUIRED):\n"
                f"- Target System / Company: {company}\n"
                f"- Authentic Framing: {framing or f'I went down the rabbit hole reading how {company} actually built this — here is how it works under the hood. NEVER pretend Priyansh built it or worked at {company}.'}\n"
                f"- Scroll-Stopping Hook: {hook_guidance or 'Open with a wild, concrete scale constraint or counter-intuitive architectural trick (<=210 chars before see more).'}\n"
                "- Architecture Visual (1080x1350): Make the diagram or carousel slides map the exact real-world data/control flow, storage/routing primitives, and engineering tradeoff from the cited public source.\n"
            )
        if content_tag == "ai_trajectory":
            cfg = quotas_cfg.get("ai_trajectory") or {}
            framing = str(cfg.get("framing") or "").strip()
            return (
                "WEEKLY QUOTA — PRIYANSH'S TAKE ON WHERE AI IS GOING & NEW AI DEVELOPMENTS (REQUIRED):\n"
                f"- Angle: {framing or 'Give Priyansh’s honest practitioner take on where AI is heading and what this specific release, paper, or agent tool actually changes for software engineers.'}\n"
                "- Grounding Rule: Anchor every technical claim strictly in the fetched SOURCE MATERIAL (news/HN/GitHub/arXiv). Separate genuine engineering capability shifts from demo hype. Keep tone curious, sharp, and grounded — never breathy hype.\n"
            )
        return ""

    def _hydrate_draft(
        self,
        data: dict[str, Any],
        *,
        topic: TopicCandidate,
        post_format: PostFormat,
        hook_archetype: str,
        publish_window: str,
        version: int,
        slot: DailySlot = "morning_build",
        content_tag: ContentTag = "",
        series_id: int | None = None,
        episode_number: int | None = None,
        series_title: str = "",
        series_badge: str = "",
    ) -> DraftContent:
        slides: list[SlideSpec] = []
        for i, s in enumerate(data.get("slides") or [], start=1):
            if isinstance(s, dict):
                slides.append(
                    SlideSpec(
                        slide_number=int(s.get("slide_number") or i),
                        kicker=str(s.get("kicker") or ""),
                        headline=str(s.get("headline") or f"Key Insight {i}"),
                        bullets=[str(b) for b in (s.get("bullets") or []) if str(b).strip()],
                        callout=str(s.get("callout") or ""),
                        code_or_metric=str(s.get("code_or_metric") or ""),
                    )
                )

        diagram: DiagramSpec | None = None
        raw_diag = data.get("diagram")
        if isinstance(raw_diag, dict) and raw_diag.get("title"):
            nodes = [
                DiagramNode(
                    title=str(n.get("title") or ""),
                    subtitle=str(n.get("subtitle") or ""),
                    highlight=bool(n.get("highlight", False)),
                )
                for n in (raw_diag.get("nodes") or [])
                if isinstance(n, dict) and n.get("title")
            ]
            layout = str(raw_diag.get("layout") or "flow")
            if layout not in ("flow", "comparison", "grid"):
                layout = "flow"
            diagram = DiagramSpec(
                title=str(raw_diag["title"]),
                subtitle=str(raw_diag.get("subtitle") or ""),
                layout=layout,  # type: ignore[arg-type]
                nodes=nodes,
                footer_takeaway=str(raw_diag.get("footer_takeaway") or ""),
            )

        wit_card: WitCardSpec | None = None
        raw_wit = data.get("wit_card")
        if isinstance(raw_wit, dict) and raw_wit.get("headline") and raw_wit.get("left_body") and raw_wit.get("right_body"):
            wit_card = WitCardSpec(
                kicker=str(raw_wit.get("kicker") or "EXPECTATION VS REALITY"),
                headline=str(raw_wit["headline"]),
                left_label=str(raw_wit.get("left_label") or "EXPECTATION"),
                left_body=str(raw_wit["left_body"]),
                right_label=str(raw_wit.get("right_label") or "REALITY"),
                right_body=str(raw_wit["right_body"]),
                takeaway=str(raw_wit.get("takeaway") or ""),
            )

        hook = str(data.get("hook") or "").strip()
        caption = str(data.get("caption") or "").strip()
        if hook and not caption.startswith(hook[:40]):
            caption = f"{hook}\n\n{caption}".strip()
        elif not hook and caption:
            hook = caption.split("\n\n")[0][:210]

        draft = DraftContent(
            topic_id=int(topic.id or 0),
            version=version,
            pillar=topic.pillar,
            format=post_format,
            hook_archetype=hook_archetype,
            publish_window=publish_window,
            slot=slot,
            content_tag=content_tag,
            series_id=series_id,
            episode_number=episode_number,
            series_title=series_title,
            series_badge=series_badge,
            hook=hook,
            caption=caption,
            hashtags=[str(h) for h in (data.get("hashtags") or []) if str(h).strip()][:5],
            document_title=str(data.get("document_title") or topic.title[:70]),
            slides=slides,
            diagram=diagram,
            wit_card=wit_card,
            sources_used=[str(s) for s in (data.get("sources_used") or [topic.url or topic.source_name])],
        )

        # Render visual artifact deterministically if applicable
        author_name = str(self.profile.get("author", {}).get("name", "Priyansh Pal"))
        author_handle = str(self.profile.get("author", {}).get("handle", "priyansh-pal-3529412a4"))
        slug = f"topic_{draft.topic_id}_v{draft.version}"
        if post_format == "pdf_carousel" and draft.slides:
            draft.visual = render_carousel_pdf(
                draft.slides,
                self.artifacts_dir / f"{slug}_carousel.pdf",
                author_name=author_name,
                document_title=draft.document_title or topic.title[:70],
                series_badge=draft.series_badge,
            )
        elif post_format == "diagram_image" and draft.wit_card:
            draft.visual = render_wit_card_png(
                draft.wit_card,
                self.artifacts_dir / f"{slug}_wit_card.png",
                author_name=author_name,
                author_handle=author_handle,
            )
        elif post_format == "diagram_image" and draft.diagram:
            draft.visual = render_diagram_png(
                draft.diagram,
                self.artifacts_dir / f"{slug}_diagram.png",
                author_name=author_name,
                series_badge=draft.series_badge,
            )

        return draft

    def _retrospective_block(
        self,
        retrospective: WeeklyRetrospective | None,
        slot: DailySlot,
    ) -> str:
        if retrospective is None:
            return ""
        parts = [f"LATEST WEEKLY STRATEGY LEARNINGS (week of {retrospective.week_start}):"]
        if retrospective.double_down:
            parts.append("DOUBLE DOWN:\n" + "\n".join(f"- {x}" for x in retrospective.double_down[:4]))
        if retrospective.stop_doing:
            parts.append("STOP DOING:\n" + "\n".join(f"- {x}" for x in retrospective.stop_doing[:4]))
        if retrospective.comment_insights:
            parts.append(
                "WHAT READERS ASKED / CARED ABOUT IN COMMENTS:\n"
                + "\n".join(f"- {x}" for x in retrospective.comment_insights[:3])
            )
        slot_note = retrospective.slot_adjustments.get(slot)
        if slot_note:
            parts.append(f"SLOT ADJUSTMENT ({slot}): {slot_note}")
        return "\n".join(parts) + "\n"

    def draft_post(
        self,
        *,
        topic: TopicCandidate,
        post_format: PostFormat,
        hook_archetype: str,
        publish_window: str,
        slot: DailySlot = "morning_build",
        content_tag: ContentTag = "",
        strategy: StrategyState | None = None,
        winning_examples: list[str] | None = None,
        series: Series | None = None,
        episode_number: int | None = None,
        retrospective: WeeklyRetrospective | None = None,
    ) -> DraftContent:
        hook_guidance = (
            self.profile.get("hook_archetypes", {})
            .get(hook_archetype, {})
            .get("guidance", "Lead with a concrete technical insight.")
        )
        strategy_notes = ""
        if strategy and (strategy.winning_patterns or strategy.avoid_patterns):
            strategy_notes = (
                f"CURRENT WINNING PATTERNS: {'; '.join(strategy.winning_patterns[:4])}\n"
                f"PATTERNS TO AVOID: {'; '.join(strategy.avoid_patterns[:4])}\n"
            )
        examples_block = ""
        if winning_examples:
            examples_block = "TOP PERFORMING PAST POSTS (match craft quality, not topic):\n" + "\n---\n".join(
                ex[:350] for ex in winning_examples[:2]
            )
        slot_block = self._slot_block(slot)
        quota_block = self._quota_block(content_tag, topic)
        series_block = self._series_block(series, episode_number)
        retro_block = self._retrospective_block(retrospective, slot)

        user_prompt = (
            f"{self._voice_block()}\n"
            f"{slot_block}"
            f"{quota_block}"
            f"{series_block}"
            f"{retro_block}"
            f"{strategy_notes}"
            f"{examples_block}\n\n"
            f"TARGET FORMAT: {post_format}\n"
            f"HOOK ARCHETYPE: {hook_archetype} — {hook_guidance}\n"
            f"CONTENT PILLAR: {topic.pillar}\n\n"
            f"SOURCE MATERIAL (ground all technical claims ONLY in this):\n"
            f"Title: {topic.title}\n"
            f"Source: {topic.source_name}\n"
            f"URL: {topic.url}\n"
            f"{topic.raw_content[:3000]}\n\n"
            f"Return ONLY JSON matching this schema:\n"
            f"{self._format_schema_hint(post_format, slot=slot)}"
        )

        data = self.llm.chat_json(
            system_prompt=WRITER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.55 if slot == "afternoon_wit" else 0.45,
            role="writer_draft",
        )
        ep = episode_number if (series is not None and episode_number is not None) else (
            series.next_episode_number if series is not None else None
        )
        return self._hydrate_draft(
            data,
            topic=topic,
            post_format=post_format,
            hook_archetype=hook_archetype,
            publish_window=publish_window,
            version=1,
            slot=slot,
            content_tag=content_tag,
            series_id=series.id if series is not None else None,
            episode_number=ep,
            series_title=series.title if series is not None else "",
            series_badge=series.episode_badge(ep) if series is not None else "",
        )

    def revise_post(
        self,
        *,
        topic: TopicCandidate,
        previous_draft: DraftContent,
        revision_instructions: list[str],
    ) -> DraftContent:
        fixes = "\n".join(f"- {item}" for item in revision_instructions)
        slot_block = self._slot_block(previous_draft.slot)
        quota_block = self._quota_block(previous_draft.content_tag, topic)
        series_note = ""
        if previous_draft.series_title and previous_draft.episode_number is not None:
            series_note = (
                f"SERIES CONTINUITY TO PRESERVE: {previous_draft.series_title} "
                f"(Episode #{previous_draft.episode_number}, badge: {previous_draft.series_badge})\n"
            )
        user_prompt = (
            f"{self._voice_block()}\n"
            f"{slot_block}"
            f"{quota_block}"
            f"{series_note}\n"
            f"SOURCE MATERIAL (ground all claims strictly here):\n"
            f"{topic.raw_content[:2600]}\n\n"
            f"PREVIOUS DRAFT (v{previous_draft.version}, slot={previous_draft.slot}, format={previous_draft.format}):\n"
            f"Hook: {previous_draft.hook}\n"
            f"Caption:\n{previous_draft.caption}\n"
            f"Slides count: {len(previous_draft.slides)}\n\n"
            f"MANDATORY CRITIC FIXES (you MUST resolve every single item):\n{fixes}\n\n"
            f"Rewrite and return ONLY valid JSON matching:\n"
            f"{self._format_schema_hint(previous_draft.format, slot=previous_draft.slot)}"
        )
        data = self.llm.chat_json(
            system_prompt=WRITER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.25,
            role="writer_revise",
        )
        return self._hydrate_draft(
            data,
            topic=topic,
            post_format=previous_draft.format,
            hook_archetype=previous_draft.hook_archetype,
            publish_window=previous_draft.publish_window,
            version=previous_draft.version + 1,
            slot=previous_draft.slot,
            content_tag=previous_draft.content_tag,
            series_id=previous_draft.series_id,
            episode_number=previous_draft.episode_number,
            series_title=previous_draft.series_title,
            series_badge=previous_draft.series_badge,
        )
