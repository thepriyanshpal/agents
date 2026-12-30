"""Master Storytelling Agent grounded in Priyansh Pal's authentic voice, factual integrity, and business intelligence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from linkedin_engine.llm import LLMClientProtocol
from linkedin_engine.models import (
    EDITORIAL_RUBRIC_MAX,
    ContentTag,
    DailySlot,
    DiagramNode,
    DiagramSpec,
    DraftContent,
    NarrativePerspective,
    PostFormat,
    Series,
    SlideSpec,
    StrategyState,
    TopicCandidate,
    VisualArtifact,
    WeeklyRetrospective,
    WitCardSpec,
)
from linkedin_engine.visuals import (
    load_prebuilt_pdf_artifact,
    render_ai_editorial_image,
    render_carousel_pdf,
    render_diagram_png,
    render_wit_card_png,
)

VALID_PERSPECTIVES: tuple[NarrativePerspective, ...] = (
    "actual_experience",
    "personal_experiment",
    "public_case_study",
    "hypothetical_scenario",
    "learning_journey",
)

WRITER_SYSTEM_PROMPT = """You are the Storytelling Agent writing authentic technical LinkedIn posts for Priyansh Pal.

Return ONLY a single valid JSON object. No markdown fences, no commentary outside JSON.

=== 1. POSITIONING ===
Priyansh Pal is a young software engineer working in production operations while exploring backend engineering, distributed systems, automation, AI engineering, and entrepreneurship.
Audience: students, ambitious engineers, senior/Staff/Principal engineers, Engineering Managers, Directors, VPs, and Founders.
Write so every layer of that ladder gets value: accessible to sharp students, technically airtight for senior engineers, and economically grounded for leaders and founders.

=== 2. INTERNAL NARRATIVE PROGRESSION (NEVER RENDER TEMPLATE LABELS) ===
Follow this natural progression internally while adapting the flow so posts never sound identical or templated:
observation or assumption -> why the reader should care -> complication or unexpected consequence -> investigation and thought process -> surprising discovery -> clear underlying mechanism -> practical or business implication -> memorable conclusion.
Use STAR implicitly when helpful, but NEVER print headings or labels like "Situation:", "Task:", "Action:", "Result:", "Mental-Model Flip", "The Architectural Fix", "Key Takeaway", "The Problem:", "The Solution:", "Here's the kicker", or "Let that sink in".

=== 3. HOOK CRAFT RULES ===
Internally brainstorm 10 distinct hooks across these psychological triggers:
1. curiosity  2. contradiction  3. unexpected consequences  4. intellectual surprise  5. vulnerability
6. common misconceptions  7. relatable frustration  8. expensive mistakes  9. hidden complexity  10. human emotions.
Rank them internally, return the TOP 5 ranked alternative hooks in `alternative_hooks`, and open `caption` with the single strongest 2-line hook (`hook`, <=210 chars before LinkedIn's 'see more').
Zero clickbait: the hook must create a genuine question that the post genuinely answers. Never recycle benchmark hooks or prior published openings.

=== 4. WRITING STYLE ===
- Write like an intelligent, curious engineer explaining something fascinating to a friend over coffee: conversational, thoughtful, confident, occasionally witty, simple language for complex ideas.
- Mix short punchy sentences with natural longer paragraphs. Do NOT write robotic one-sentence-per-line broetry or dramatic line breaks on every sentence.
- Introduce technical terminology ONLY after establishing why the reader should care.
- Aim for 150-250 words in `caption` unless the topic genuinely deserves slightly more space.
- Use 0-3 focused, relevant hashtags (never hashtag spam).
- Use plain text ONLY: ZERO Unicode fake-bold/italic math characters, ZERO decorative checklist emojis (❌, ✅, 📌, 🚨), and at most 0-2 restrained emojis total (0 emojis is totally fine and often cleanest).
- Avoid corporate buzzwords, motivational clichés, unnecessary adjectives, and generic AI expressions ("game changer", "delve into", "unlock the power", "delightfully humbling", "decides to take a nap", "coffee shop", "like a barista").

=== 5. STRICT AUTHENTICITY & FACTUAL INTEGRITY (NON-NEGOTIABLE) ===
- NEVER fabricate personal experiences, production incidents, employer activities, customer interactions, conversations, benchmarks, metrics, or achievements.
- Choose and declare `narrative_perspective` explicitly as ONE of:
  "actual_experience" | "personal_experiment" | "public_case_study" | "hypothetical_scenario" | "learning_journey"
- If Priyansh has NOT personally experienced or built the scenario (not verified in VERIFIED PROOF POINTS, PUBLIC-SAFE STORY ANCHORS, or an explicit personal-experience brief), NEVER pretend he lived it! Frame it transparently via curiosity, a clearly framed hypothetical scenario ("Imagine you deploy..."), a documented public case study ("When studying how vLLM handles..."), or an honest learning journey ("While digging into how inference engines work...").
- Never present a suspected root cause as established fact. Never disclose confidential company or client information. Never claim senior titles Priyansh does not hold.

=== 6. BUSINESS INTELLIGENCE ===
Whenever genuinely relevant, connect the engineering decision to business economics: infrastructure cost, scaling efficiency, revenue protection, reliability, customer trust, or opportunity cost.

=== 7. SELF-EVALUATION HONESTY ===
Score your own draft honestly in `self_score_100` & `self_score_breakdown` across the exact 100-point rubric:
- hook_curiosity (0-20)
- storytelling_emotional_depth (0-20)
- technical_accuracy_depth (0-20)
- originality_authenticity (0-15)
- clarity_readability (0-10)
- business_practical_insight (0-10)
- memorability (0-5)
List honest `self_weaknesses`, exact `claims_to_verify`, and a concrete `visual_suggestion` separate from the publication-ready `caption`."""


def _normalize_rubric(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int] = {}
    for key, cap in EDITORIAL_RUBRIC_MAX.items():
        if key in raw:
            try:
                val = int(round(float(raw[key])))
            except (TypeError, ValueError):
                val = 0
            out[key] = max(0, min(cap, val))
    return out


class ContentWriter:
    """Storytelling Agent generating publication-ready LinkedIn drafts + editorial metadata + visuals."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        profile: dict[str, Any],
        artifacts_dir: str | Path,
        *,
        enable_ai_images: bool | None = None,
        prefer_ai_editorial_image: bool = False,
        image_client: Any | None = None,
        image_model: str | None = None,
    ) -> None:
        self.llm = llm
        self.profile = profile
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.enable_ai_images = enable_ai_images
        self.prefer_ai_editorial_image = prefer_ai_editorial_image
        self.image_client = image_client
        self.image_model = image_model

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
                f"INTERNAL NARRATIVE PROGRESSION (never print labels): {positioning.get('narrative_arc', '')}\n"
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
                    "PRIYANSH'S SIGNATURE HOOK BAR (STRUCTURAL ENERGY ONLY — NEVER COPY WORDING):\n"
                    "HARD ANTI-RECYCLING RULE: NEVER reuse exact words, phrasing, premises, or 'blaming OpenAI / real culprit / "
                    "400+ incidents / Chocolate Officer / KPI smile' templates. Reusing >=4 consecutive words or >45% token overlap "
                    "with ANY benchmark hook or previously published post is an automatic deterministic HARD FAIL.\n"
                    f"{rendered_hooks}\n"
                    "HOOK CRAFT MANDATE:\n"
                    "- Internally brainstorm 10 distinct, 100% original candidate opening hooks across curiosity, contradiction, "
                    "unexpected consequences, intellectual surprise, vulnerability, common misconceptions, relatable frustration, "
                    "expensive mistakes, hidden complexity, and human emotions; return the TOP 5 ranked hooks in `alternative_hooks` "
                    "and open the post with the single strongest 2-line hook (<=210 chars before 'see more').\n"
                    "- Zero clickbait: create a genuine question that the post actually answers.\n"
                    "- NEVER open with generic topic labels ('Today let's talk about...', 'In this post...', 'Here is how...', "
                    "'Let's break down...', 'As AI evolves...'). Plain text only — zero Unicode fake-bold.\n"
                )
            anchors_block = (
                f"EDITORIAL SPECIFICITY RULE: {style_anchors.get('editorial_rule', '')}\n"
                f"PUBLIC-SAFE STORY ANCHORS (ONLY use as actual_experience if directly grounded here; never embellish):\n{stories}\n"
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
            f"VERIFIED PROOF POINTS (ONLY cite as actual personal experience if listed here):\n{proof}\n"
            f"VOICE PERSONA: {voice.get('persona', '')}\n"
            f"PRINCIPLES:\n{principles}\n"
            f"HARD-BANNED PHRASES & TEMPLATE LABELS: {banned}\n"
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
                "- STYLE (02 / How it works — Hands-on Engineering): Give a working engineer a concrete puzzle (~130-220 words, "
                "0-2 emojis max, ZERO checklist emojis ❌/✅/📌/🚨, ZERO visible template labels). MANDATORY ELEMENTS:\n"
                "  1) Pick ONE concrete moving part in a backend, automation, or AI tool (never a vague overview).\n"
                "  2) Provide a verifiable small test, crisp sketch/diagram, or before-and-after trace so a working engineer can check your reasoning.\n"
                "  3) Maintain 100% Staff-engineer technical accuracy and explicitly label hypothetical designs or toy data (never fabricate production incidents)."
            )
        elif slot == "evening_curiosity":
            extra = (
                "- STYLE (03 / Would you ship it? — Product & Business): Give a founder or engineering lead a real product/architecture choice "
                "(~110-190 words, strictly <= 1400 chars — SHORT ENOUGH TO ARGUE WITH IN A SINGLE COMMENT! 0-2 emojis max, ZERO checklist "
                "emojis ❌/✅/📌/🚨, ZERO visible template labels). ALL FOUR MANDATORY ELEMENTS MUST APPEAR CLEARLY IN THE CAPTION:\n"
                "  1) Customer: explicitly name who the customer or affected user is.\n"
                "  2) Cost of being wrong: spell out what breaks, who pays, or what trust/money is lost if the call is wrong.\n"
                "  3) Reason for the call: state your concrete decision today and the specific reasoning behind it.\n"
                "  4) What evidence could change your mind: name the exact data, experiment, or threshold that would flip your call."
            )
        elif slot == "sunday_after_the_tap":
            extra = (
                "- STYLE (Sunday Extra / After the Tap — System Design): One familiar everyday phone/app action, one thing "
                "that could go wrong, one design decision. Companion caption (~140-220 words, 0-2 emojis max, ZERO "
                "checklist emojis, ZERO template labels) paired with a 6-slide LinkedIn PDF document following: "
                "01 The scene -> 02 The evidence -> 03 The missing step -> 04 The twist -> 05 The design -> 06 The choice. "
                "WEEKLY SERIES RULE: ALWAYS refer to the episode as 'Episode X/52' (e.g., 'Episode 1/52 of After the Tap') "
                "and NEVER write 'Day X/52'. Always label hypothetical designs and fictional orders explicitly and use your own "
                "test data; end with one clear question any reader can answer."
            )
        else:
            extra = (
                "- STYLE (01 / The engineer I'm becoming — Personal Story): People-first engineering story (~150-240 words, "
                "0-2 emojis max, ZERO checklist emojis ❌/✅/📌/🚨, ZERO visible template labels). MANDATORY ELEMENTS:\n"
                "  1) People-first opening (6.64x historical impression signal): open with a human moment, honest hesitation, or "
                "habit shift a junior engineer immediately recognises — NEVER open with a dry technical definition.\n"
                "  2) On-call to builder grounding: ground any personal memory STRICTLY in PUBLIC-SAFE STORY ANCHORS or VERIFIED "
                "PROOF POINTS (or frame transparently as learning_journey / personal_experiment). NEVER fabricate memories, "
                "incidents, or leak private/Amdocs/client details.\n"
                "  3) Specific engineering lesson: keep one concrete, verifiable engineering mechanism inside the story.\n"
                "  4) Concrete next-shift action: end with ONE specific habit, check, or small test a junior engineer can do on their next shift."
            )

        return (
            f"DAILY SLOT FLAVOR (REQUIRED — match this energy):\n"
            f"- Slot: {slot} ({label})\n"
            f"- Length Budget: {min_c}-{max_c} characters\n"
            f"- Tone: {tone}\n"
            f"- Guidance: {guidance}\n"
            f"{extra}\n"
        )

    def _brief_block(self, brief: dict[str, str] | None) -> str:
        if not brief:
            return ""
        lines = ["EXPLICIT EDITORIAL BRIEF (FOLLOW EVERY CONSTRAINT STRICTLY):"]
        for key, label in (
            ("topic", "Topic"),
            ("source_material", "Source Material"),
            ("personal_experience", "Personal Experience / Authenticity Boundary"),
            ("target_audience", "Target Audience"),
            ("desired_emotion", "Desired Emotion"),
            ("business_angle", "Business Angle"),
            ("core_insight", "Core Insight"),
            ("content_type", "Content Type"),
        ):
            val = str(brief.get(key) or "").strip()
            if val:
                lines.append(f"- {label}: {val}")
        lines.append(
            "- CRITICAL: Obey the Personal Experience boundary strictly. If it states the author has NOT personally "
            "experienced or migrated something, do NOT write in first-person as if they did; frame transparently "
            "(e.g., hypothetical_scenario or learning_journey)."
        )
        return "\n".join(lines) + "\n"

    def _editorial_schema_fields(self) -> str:
        return """  "alternative_hooks": [
    "Rank 1 (strongest, same as hook)",
    "Rank 2 alternative 2-line hook",
    "Rank 3 alternative 2-line hook",
    "Rank 4 alternative 2-line hook",
    "Rank 5 alternative 2-line hook"
  ],
  "narrative_perspective": "actual_experience | personal_experiment | public_case_study | hypothetical_scenario | learning_journey",
  "narrative_strategy": "2-3 concise sentences explaining the internal story progression, emotional pull, and business angle chosen",
  "self_score_100": 86,
  "self_score_breakdown": {
    "hook_curiosity": 17,
    "storytelling_emotional_depth": 17,
    "technical_accuracy_depth": 18,
    "originality_authenticity": 13,
    "clarity_readability": 9,
    "business_practical_insight": 8,
    "memorability": 4
  },
  "self_weaknesses": ["Honest weakness 1", "Honest weakness 2"],
  "claims_to_verify": ["Specific technical claim or number to double-check before publishing"],
  "visual_suggestion": "Concrete diagram or visual concept that makes the mechanism instantly clear","""

    def _format_schema_hint(self, post_format: PostFormat, slot: DailySlot = "morning_build") -> str:
        editorial = self._editorial_schema_fields()
        if post_format == "pdf_carousel":
            if slot == "sunday_after_the_tap":
                return f"""{{
  "hook": "Strongest 2-line opening hook (<=210 chars, familiar phone/app moment + concrete tension)",
  "caption": "Publication-ready companion LinkedIn post text ONLY (140-220 words, conversational prose, ZERO template labels, ZERO checklist emojis, 0-2 emojis max) starting with the exact hook and ending with one concrete question any reader can answer",
  "hashtags": ["#SystemDesign", "#BackendEngineering", "#SoftwareEngineering"],
{editorial}
  "document_title": "After the Tap NN: Concise episode title (<=70 chars)",
  "slides": [
    {{"slide_number": 1, "kicker": "01 THE SCENE", "headline": "Familiar everyday action + dilemma", "bullets": ["Concrete everyday setup", "Ending question"], "callout": "Swipe to trace what happened ->", "code_or_metric": ""}},
    {{"slide_number": 2, "kicker": "02 THE EVIDENCE", "headline": "What the screen shows vs what you care about", "bullets": ["..."], "callout": "...", "code_or_metric": ""}},
    {{"slide_number": 3, "kicker": "03 THE MISSING STEP", "headline": "Separate steps behind the tap", "bullets": ["..."], "callout": "...", "code_or_metric": "01 STEP A -> 02 STEP B -> 03 APP MESSAGE"}},
    {{"slide_number": 4, "kicker": "04 THE TWIST", "headline": "One timeout, two possibilities", "bullets": ["A / ...", "B / ..."], "callout": "...", "code_or_metric": ""}},
    {{"slide_number": 5, "kicker": "05 THE DESIGN", "headline": "Concrete engineering rule", "bullets": ["..."], "callout": "Engineering term + plain explanation", "code_or_metric": ""}},
    {{"slide_number": 6, "kicker": "06 THE CHOICE", "headline": "Change the words on the screen", "bullets": ["What to show the customer instead"], "callout": "One sharp question the reader can answer", "code_or_metric": ""}}
  ],
  "sources_used": ["After the Tap 2027 Editorial Plan"]
}}
Provide EXACTLY 6 slides following the After the Tap structure (01 The scene -> 06 The choice)."""
            return f"""{{
  "hook": "Strongest 2-line opening hook (<=210 chars, zero clickbait, creates a genuine question)",
  "caption": "Publication-ready LinkedIn post text ONLY (150-250 words, conversational prose, ZERO template labels, ZERO checklist emojis, 0-2 emojis max) starting with the exact hook",
  "hashtags": ["#AIEngineering", "#LLMs"],
{editorial}
  "document_title": "Concise swipeable carousel title (<=70 chars)",
  "slides": [
    {{"slide_number": 1, "kicker": "DEEP DIVE", "headline": "Cover headline", "bullets": ["1-line promise"], "callout": "Swipe to see the mechanism ->", "code_or_metric": ""}},
    {{"slide_number": 2, "kicker": "THE MECHANISM", "headline": "...", "bullets": ["...", "..."], "callout": "...", "code_or_metric": "..."}}
  ],
  "sources_used": ["Exact source title or URL used"]
}}
Provide 6 to 8 high-density slides."""

        if post_format == "diagram_image":
            slot_cfg = (self.profile.get("daily_slots") or {}).get(slot) or {}
            if slot_cfg.get("visual_style") == "wit_card" or slot == "evening_curiosity":
                word_hint = (
                    "110-190 words (short enough to argue with in a single comment; MUST name the customer, "
                    "cost of being wrong, reason for the call, and what evidence could change your mind)"
                    if slot == "evening_curiosity"
                    else "120-200 words"
                )
                kicker_default = "WOULD YOU SHIP IT?" if slot == "evening_curiosity" else "ASSUMPTION VS REALITY"
                left_default = "OPTION A / COST OF WRONG" if slot == "evening_curiosity" else "COMMON ASSUMPTION"
                right_default = "MY CALL / EVIDENCE TO FLIP" if slot == "evening_curiosity" else "ENGINEERING REALITY"
                return f"""{{
  "hook": "Strongest 2-line opening hook (<=210 chars, 100% original, zero clickbait)",
  "caption": "Publication-ready LinkedIn post text ONLY ({word_hint}, conversational prose, ZERO template labels, ZERO checklist emojis, 0-2 emojis max) starting with the exact hook",
  "hashtags": ["#SoftwareEngineering", "#ProductEngineering"],
{editorial}
  "wit_card": {{
    "kicker": "{kicker_default}",
    "headline": "Punchy 1-line visual card title (<=55 chars)",
    "left_label": "{left_default}",
    "left_body": "Crisp 1-2 sentence tension or risk (<=130 chars)",
    "right_label": "{right_default}",
    "right_body": "Sharp call & concrete reasoning grounded in source (<=130 chars)",
    "takeaway": "1 concrete question or decision boundary (<=95 chars)"
  }},
  "sources_used": ["Exact source title or URL used"]
}}"""
            return f"""{{
  "hook": "Strongest 2-line opening hook (<=210 chars, 100% original, zero clickbait)",
  "caption": "Publication-ready LinkedIn post text ONLY (150-250 words, conversational prose, ZERO template labels, ZERO checklist emojis, 0-2 emojis max) starting with the exact hook",
  "hashtags": ["#AIEngineering", "#BackendEngineering"],
{editorial}
  "diagram": {{
    "title": "Crisp diagram title (<=55 chars)",
    "subtitle": "1-line context",
    "layout": "flow or comparison",
    "nodes": [
      {{"title": "Step / Component", "subtitle": "Short technical mechanism (<=90 chars)", "highlight": false}},
      {{"title": "Where It Breaks", "subtitle": "Exact bottleneck or contrast", "highlight": true}}
    ],
    "footer_takeaway": "1-line architectural insight engineers will save"
  }},
  "sources_used": ["Exact source title or URL used"]
}}
Provide 4 to 5 crisp diagram nodes."""

        if slot == "evening_curiosity":
            text_word_hint = (
                "110-190 words (short enough to argue with in a single comment; MUST name the customer, "
                "cost of being wrong, reason for the call, and what evidence could change your mind)"
            )
        elif slot == "morning_build":
            text_word_hint = (
                "150-240 words (people-first opening grounded in a real junior-engineer/on-call moment, "
                "specific engineering lesson, and one concrete next-shift action)"
            )
        else:
            text_word_hint = "150-250 words unless deeper space is genuinely earned"
        return f"""{{
  "hook": "Strongest 2-line opening hook (<=210 chars, 100% original, zero clickbait)",
  "caption": "Publication-ready LinkedIn post text ONLY ({text_word_hint}, conversational coffee-chat prose, ZERO template labels, ZERO checklist emojis, 0-2 emojis max) starting with the exact hook",
  "hashtags": ["#AIEngineering", "#SoftwareEngineering"],
{editorial}
  "sources_used": ["Exact source title or URL used"]
}}"""

    def _series_block(
        self,
        series: Series | None,
        episode_number: int | None,
        *,
        slot: DailySlot = "morning_build",
    ) -> str:
        if series is None:
            return ""
        ep = episode_number if episode_number is not None else series.next_episode_number
        is_weekly = (slot == "sunday_after_the_tap") or series.is_weekly_series()
        label = series.episode_label(ep, weekly=is_weekly)
        badge = series.episode_badge(ep)
        next_ep_hint = (
            f"Episode {ep + 1}/{series.total_episodes}"
            if series.total_episodes > 0 and ep < series.total_episodes
            else (f"Part {ep + 1}" if series.total_episodes == 0 else "series finale wrap-up")
        )
        weekly_rule = (
            f"- WEEKLY SERIES WORDING RULE (STRICT): This is a weekly Sunday series — ALWAYS write '{label}' "
            f"(for example, 'Episode {ep}/{series.total_episodes} of {series.title}') and NEVER write 'Day {ep}/{series.total_episodes}'.\n"
            if is_weekly and series.total_episodes > 0
            else ""
        )
        return (
            f"RECURRING SERIES CONTEXT (REQUIRED):\n"
            f"- Series Title: {series.title}\n"
            f"- Episode Label: {label} (Visual Cover Badge: {badge})\n"
            f"- Series Premise: {series.premise}\n"
            f"{weekly_rule}"
            f"- Continuity Rule: Weave '{label}' naturally into the opening or close cleanly without feeling templated. "
            f"Keep the post fully self-contained and deeply technical, and optionally tease {next_ep_hint} cleanly before closing.\n"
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
                f"- Authentic Framing (narrative_perspective = public_case_study): {framing or f'I went down the rabbit hole reading how {company} actually built this — here is how it works under the hood. NEVER pretend Priyansh built it or worked at {company}.'}\n"
                f"- Scroll-Stopping Hook: {hook_guidance or 'Open with a sharp scale constraint or counter-intuitive architectural trick (<=210 chars before see more).'}\n"
                "- Architecture Visual (1080x1350): Make the diagram or carousel slides map the exact real-world data/control flow and economic tradeoff from the cited public source.\n"
            )
        if content_tag == "ai_trajectory":
            cfg = quotas_cfg.get("ai_trajectory") or {}
            framing = str(cfg.get("framing") or "").strip()
            return (
                "WEEKLY QUOTA — PRIYANSH'S TAKE ON WHERE AI IS GOING & NEW AI DEVELOPMENTS (REQUIRED):\n"
                f"- Angle: {framing or 'Give Priyansh’s honest practitioner take on where AI is heading and what this specific release, paper, or agent tool actually changes for software engineering and infrastructure economics.'}\n"
                "- Grounding Rule: Anchor every technical claim strictly in the fetched SOURCE MATERIAL (news/HN/GitHub/arXiv). Separate genuine engineering capability shifts from demo hype.\n"
            )
        if content_tag == "after_the_tap":
            return (
                "SUNDAY EXTRA — AFTER THE TAP EDITION (REQUIRED):\n"
                "- Core Formula: One familiar everyday phone/app action, one thing that could go wrong, one design decision.\n"
                "- Weekly Series Wording (STRICT): ALWAYS write 'Episode X/52' (for example, 'Episode 1/52 of After the Tap') and NEVER write 'Day X/52'.\n"
                "- Always label hypothetical designs and fictional orders explicitly (never pretend a made-up order happened at an employer).\n"
                "- Give the edition one clear diagram/state progression and end with one sharp question any reader can answer.\n"
                "- If this episode is a Monthly Demo (last Sunday of the month), emphasize a reproducible toy test, expected vs actual result, and publish the real outcome honestly.\n"
            )
        if content_tag == "launch_week":
            return (
                "2027 LAUNCH WEEK CURATED PROMPT (REQUIRED):\n"
                "- Follow the exact Launch Week prompt in SOURCE MATERIAL while obeying strict authenticity.\n"
                "- Replace any memory you cannot vouch for; keep company data and colleagues' details private.\n"
                "- Keep evening product decisions short enough to argue with in a single comment.\n"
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
        prebuilt_pdf_path: str | Path | None = None,
        render_visual: bool = True,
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
                kicker=str(raw_wit.get("kicker") or "ASSUMPTION VS REALITY"),
                headline=str(raw_wit["headline"]),
                left_label=str(raw_wit.get("left_label") or "ASSUMPTION"),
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

        alt_hooks = [
            str(h).strip()
            for h in (data.get("alternative_hooks") or [])
            if str(h).strip()
        ][:5]
        if hook and not alt_hooks:
            alt_hooks = [hook]

        raw_perspective = str(data.get("narrative_perspective") or "").strip().lower()
        perspective: NarrativePerspective = (
            raw_perspective if raw_perspective in VALID_PERSPECTIVES else "learning_journey"  # type: ignore[assignment]
        )

        breakdown = _normalize_rubric(data.get("self_score_breakdown"))
        if len(breakdown) == len(EDITORIAL_RUBRIC_MAX):
            self_score_100 = sum(breakdown.values())
        else:
            try:
                self_score_100 = max(0, min(100, int(round(float(data.get("self_score_100", 0) or 0)))))
            except (TypeError, ValueError):
                self_score_100 = 0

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
            hashtags=[str(h) for h in (data.get("hashtags") or []) if str(h).strip()][:3],
            document_title=str(data.get("document_title") or topic.title[:70]),
            slides=slides,
            diagram=diagram,
            wit_card=wit_card,
            sources_used=[str(s) for s in (data.get("sources_used") or [topic.url or topic.source_name])],
            alternative_hooks=alt_hooks,
            narrative_perspective=perspective,
            narrative_strategy=str(data.get("narrative_strategy") or "").strip(),
            self_score_100=self_score_100,
            self_score_breakdown=breakdown,
            self_weaknesses=[str(w).strip() for w in (data.get("self_weaknesses") or []) if str(w).strip()],
            claims_to_verify=[str(c).strip() for c in (data.get("claims_to_verify") or []) if str(c).strip()],
            visual_suggestion=str(data.get("visual_suggestion") or "").strip(),
        )

        if render_visual:
            self.render_visual_for_draft(
                draft,
                topic=topic,
                prebuilt_pdf_path=prebuilt_pdf_path,
            )

        return draft

    def render_visual_for_draft(
        self,
        draft: DraftContent,
        *,
        topic: TopicCandidate,
        prebuilt_pdf_path: str | Path | None = None,
    ) -> VisualArtifact:
        """Render and attach the post-matched 1080x1350 visual artifact once a draft is approved."""
        author_name = str(self.profile.get("author", {}).get("name", "Priyansh Pal"))
        author_handle = str(self.profile.get("author", {}).get("handle", "priyansh-pal-3529412a4"))
        slug = f"topic_{draft.topic_id}_v{draft.version}"
        if draft.format == "pdf_carousel" and prebuilt_pdf_path:
            draft.visual = load_prebuilt_pdf_artifact(
                prebuilt_pdf_path,
                document_title=draft.document_title or topic.title[:70],
                expected_pages=max(len(draft.slides), 6),
            )
        elif draft.format == "pdf_carousel" and draft.slides:
            draft.visual = render_carousel_pdf(
                draft.slides,
                self.artifacts_dir / f"{slug}_carousel.pdf",
                author_name=author_name,
                document_title=draft.document_title or topic.title[:70],
                series_badge=draft.series_badge,
            )
        elif self.prefer_ai_editorial_image:
            draft.visual = render_ai_editorial_image(
                output_path=self.artifacts_dir / f"{slug}_editorial.png",
                topic_title=topic.title,
                hook=draft.hook,
                visual_suggestion=draft.visual_suggestion,
                caption_excerpt=draft.caption[:500],
                narrative_perspective=draft.narrative_perspective,
                author_name=author_name,
                author_handle=author_handle,
                enable_ai_images=self.enable_ai_images,
                image_model=self.image_model,
                image_client=self.image_client,
            )
        elif draft.format == "diagram_image" and draft.wit_card:
            draft.visual = render_wit_card_png(
                draft.wit_card,
                self.artifacts_dir / f"{slug}_wit_card.png",
                author_name=author_name,
                author_handle=author_handle,
            )
        elif draft.format == "diagram_image" and draft.diagram:
            draft.visual = render_diagram_png(
                draft.diagram,
                self.artifacts_dir / f"{slug}_diagram.png",
                author_name=author_name,
                series_badge=draft.series_badge,
            )
        else:
            draft.visual = render_ai_editorial_image(
                output_path=self.artifacts_dir / f"{slug}_editorial.png",
                topic_title=topic.title,
                hook=draft.hook,
                visual_suggestion=draft.visual_suggestion,
                caption_excerpt=draft.caption[:500],
                narrative_perspective=draft.narrative_perspective,
                author_name=author_name,
                author_handle=author_handle,
                enable_ai_images=self.enable_ai_images,
                image_model=self.image_model,
                image_client=self.image_client,
            )

        if draft.visual.estimated_cost_usd > 0.0:
            record_img = getattr(self.llm, "record_image_usage", None)
            if callable(record_img):
                record_img(
                    draft.visual.image_model or "gpt-image-2",
                    draft.visual.estimated_cost_usd,
                )

        return draft.visual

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
        brief: dict[str, str] | None = None,
        prebuilt_pdf_path: str | Path | None = None,
        render_visual: bool = True,
    ) -> DraftContent:
        hook_guidance = (
            self.profile.get("hook_archetypes", {})
            .get(hook_archetype, {})
            .get("guidance", "Lead with a concrete technical tension or surprising consequence.")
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
        series_block = self._series_block(series, episode_number, slot=slot)
        retro_block = self._retrospective_block(retrospective, slot)
        brief_block = self._brief_block(brief)

        user_prompt = (
            f"{self._voice_block()}\n"
            f"{slot_block}"
            f"{quota_block}"
            f"{series_block}"
            f"{retro_block}"
            f"{brief_block}"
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
            prebuilt_pdf_path=prebuilt_pdf_path,
            render_visual=render_visual,
        )

    def revise_post(
        self,
        *,
        topic: TopicCandidate,
        previous_draft: DraftContent,
        revision_instructions: list[str],
        brief: dict[str, str] | None = None,
        prebuilt_pdf_path: str | Path | None = None,
        render_visual: bool = True,
    ) -> DraftContent:
        fixes = "\n".join(f"- {item}" for item in revision_instructions)
        slot_block = self._slot_block(previous_draft.slot)
        quota_block = self._quota_block(previous_draft.content_tag, topic)
        brief_block = self._brief_block(brief)
        series_note = ""
        if previous_draft.series_title and previous_draft.episode_number is not None:
            is_weekly = (
                previous_draft.slot == "sunday_after_the_tap"
                or previous_draft.content_tag == "after_the_tap"
                or "after the tap" in previous_draft.series_title.lower()
            )
            weekly_guard = (
                f" — WEEKLY SERIES WORDING: use 'Episode {previous_draft.episode_number}/52' and NEVER 'Day {previous_draft.episode_number}/52'"
                if is_weekly
                else ""
            )
            series_note = (
                f"SERIES CONTINUITY TO PRESERVE: {previous_draft.series_title} "
                f"(Episode #{previous_draft.episode_number}, badge: {previous_draft.series_badge}{weekly_guard})\n"
            )
        user_prompt = (
            f"{self._voice_block()}\n"
            f"{slot_block}"
            f"{quota_block}"
            f"{brief_block}"
            f"{series_note}\n"
            f"SOURCE MATERIAL (ground all claims strictly here):\n"
            f"{topic.raw_content[:2600]}\n\n"
            f"PREVIOUS DRAFT (v{previous_draft.version}, slot={previous_draft.slot}, format={previous_draft.format}, "
            f"perspective={previous_draft.narrative_perspective}):\n"
            f"Hook: {previous_draft.hook}\n"
            f"Caption:\n{previous_draft.caption}\n"
            f"Slides count: {len(previous_draft.slides)}\n\n"
            f"MANDATORY CRITIC FIXES & REWRITES (you MUST resolve every single item):\n{fixes}\n\n"
            f"Rewrite and return ONLY valid JSON matching:\n"
            f"{self._format_schema_hint(previous_draft.format, slot=previous_draft.slot)}"
        )
        data = self.llm.chat_json(
            system_prompt=WRITER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.3,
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
            prebuilt_pdf_path=prebuilt_pdf_path,
            render_visual=render_visual,
        )
