"""Strict, fail-closed 3-stage AI Critic Gate + iterative revision & automatic topic fallback."""

from __future__ import annotations

import re
from typing import Any

from linkedin_engine.db import Database
from linkedin_engine.llm import LLMClientProtocol
from linkedin_engine.models import (
    ContentTag,
    CraftCheckResult,
    CriticReport,
    DailySlot,
    DraftContent,
    FactCheckResult,
    PostFormat,
    Series,
    StrategyState,
    TopicCandidate,
    VoiceCheckResult,
    WeeklyRetrospective,
)
from linkedin_engine.writer import ContentWriter

EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF]",
    flags=re.UNICODE,
)
UNICODE_FAKE_BOLD_PATTERN = re.compile(
    "[\U0001D400-\U0001D7FF]",
    flags=re.UNICODE,
)
HARD_MAX_EMOJIS = 3

FACT_SYSTEM_PROMPT = """You are Stage 1 of a fail-closed LinkedIn editorial gate: FACTUALITY & GROUNDING VERIFIER.
Compare the draft strictly against the provided SOURCE MATERIAL and AUTHOR PROFILE.
Flag ANY invented statistic, percentage, benchmark number, paper claim, fake production incident (including fabricated first-person claims like "When we benchmarked... latency spiked 400%" not verbatim in SOURCE MATERIAL or VERIFIED PROOF POINTS), or unverified credential.
Return ONLY valid JSON:
{
  "score": 0.0-10.0,
  "unsupported_claims": ["exact unsupported claim if any"],
  "hard_fail": true/false,
  "rationale": "1-2 concise sentences",
  "fix_instructions": ["specific fix"]
}
Set hard_fail=true if there is ANY fabricated metric, unverified percentage, fake personal benchmark/incident, or factually wrong technical statement."""

VOICE_SYSTEM_PROMPT = """You are Stage 2 of a fail-closed LinkedIn editorial gate: VOICE, POSITIONING & ANTI-SLOP EDITOR.
Evaluate whether this draft authentically reinforces Priyansh Pal's positioning: a curious ~1.5-YoE backend/K8s/Kafka/Python & applied AI systems engineer who started out struggling and is visibly compounding into an exceptional engineer (showing concrete debugging/learning friction, first-principles depth, and measurable production rigor).
Target readers are Engineering Managers, Staff/Principal engineers, AI founders, and serious builders.
Return ONLY valid JSON:
{
  "score": 0.0-10.0,
  "slop_flags": ["generic phrase, fake guru bravado, empty motivational platitude, broetry refrain, or unnatural tone"],
  "hard_fail": true/false,
  "rationale": "1-2 concise sentences",
  "fix_instructions": ["specific rewrite guidance"]
}
Set hard_fail=true if it reads like generic ChatGPT influencer fluff, fake guru bravado, empty motivational LinkedIn platitudes, dramatic broetry templates, engagement bait, or exaggerated seniority."""

CRAFT_SYSTEM_PROMPT = """You are Stage 3 of a fail-closed LinkedIn editorial gate: VIRALITY, HIRING-SIGNAL & CRAFT CRITIC.
Evaluate the draft's stopping power in the opening 1-3 lines (<=210 chars before 'see more'), scannability on mobile, first-principles engineering depth, and whether an Engineering Manager, Staff/Principal engineer, or AI founder would save/repost it and respect the author's engineering rigor.
CRITICAL HOOK BAR (min_hook_score = 9.0/10):
Grade the opening 1-3 lines directly against PRIYANSH'S REAL SIGNATURE HOOK BENCHMARKS provided in the prompt:
- A >=9.0 hook creates instant scroll-stopping tension via concrete frustration, expectation subversion, staccato constraint stack, misdiagnosis twist, minimalist reveal, or vivid human contrast.
- Give hook_score < 9.0 AND set hard_fail=true for ANY generic, flat, textbook, or topic-label opener ("Today let's talk about...", "In this post...", "Here's why...", "AI is changing...", or plain neutral summaries) so the revision loop rewrites the hook until it genuinely stops the scroll.
Return ONLY valid JSON:
{
  "score": 0.0-10.0,
  "hook_score": 0.0-10.0,
  "save_worthiness_score": 0.0-10.0,
  "hard_fail": true/false,
  "rationale": "1-2 concise sentences",
  "fix_instructions": ["specific craft improvement"]
}
Set hard_fail=true if the hook is generic/flat (<9.0 bar), the post optimizes for shallow motivational engagement instead of senior engineering respect, or the visual/slides add zero concrete value."""


def run_deterministic_checks(draft: DraftContent, profile: dict[str, Any]) -> list[str]:
    """Zero-cost deterministic hard-fail guardrails run BEFORE LLM critics."""
    failures: list[str] = []
    voice_cfg = profile.get("voice", {})
    anti_slop = profile.get("anti_slop", {})
    slot_cfg = (profile.get("daily_slots") or {}).get(draft.slot, {})

    caption = draft.caption.strip()
    lower = caption.lower()

    min_chars = int(slot_cfg.get("caption_min_chars", voice_cfg.get("caption_min_chars", 350)))
    max_chars = int(slot_cfg.get("caption_max_chars", voice_cfg.get("caption_max_chars", 1900)))
    max_emojis = min(int(voice_cfg.get("max_emojis", HARD_MAX_EMOJIS)), HARD_MAX_EMOJIS)
    hook_max = int(voice_cfg.get("hook_max_chars", 210))

    if len(caption) < min_chars:
        failures.append(f"Caption too short ({len(caption)} chars < {min_chars} minimum).")
    if len(caption) > max_chars:
        failures.append(f"Caption too long ({len(caption)} chars > {max_chars} maximum).")
    if not draft.hook.strip():
        failures.append("Hook is empty.")
    elif len(draft.hook.strip()) > hook_max + 40:
        failures.append(f"Hook exceeds LinkedIn 'see more' fold ({len(draft.hook)} chars > {hook_max}).")

    # Reject Unicode mathematical fake-bold/italic characters (U+1D400–U+1D7FF) anywhere in post
    all_text_parts = [caption, draft.hook]
    for s in draft.slides:
        all_text_parts.extend([s.headline, s.kicker, s.callout, *s.bullets])
    if draft.diagram:
        all_text_parts.extend([draft.diagram.title, draft.diagram.subtitle, draft.diagram.footer_takeaway])
        for n in draft.diagram.nodes:
            all_text_parts.extend([n.title, n.subtitle])
    combined_text = "\n".join(all_text_parts)
    if UNICODE_FAKE_BOLD_PATTERN.search(combined_text):
        failures.append("Unicode mathematical fake-bold/italic characters (U+1D400-U+1D7FF) are forbidden.")

    emoji_count = len(EMOJI_PATTERN.findall(caption))
    if emoji_count > max_emojis:
        failures.append(f"Excessive emojis ({emoji_count} > {max_emojis} allowed).")

    for phrase in anti_slop.get("banned_phrases", []):
        if phrase.lower() in lower:
            failures.append(f"Banned anti-slop phrase detected: '{phrase}'.")

    for claim in anti_slop.get("forbidden_seniority_claims", []):
        if claim.lower() in lower:
            failures.append(f"Forbidden exaggerated seniority claim detected: '{claim}'.")

    if draft.format == "pdf_carousel":
        if len(draft.slides) < 5:
            failures.append(f"PDF carousel has only {len(draft.slides)} slides (minimum 5).")
        if draft.visual.artifact_type != "pdf" or not draft.visual.qa_passed:
            failures.append(f"PDF visual QA failed: {'; '.join(draft.visual.qa_issues) or 'missing artifact'}.")
    elif draft.format == "diagram_image":
        if draft.diagram is None or len(draft.diagram.nodes) < 2:
            failures.append("Diagram post missing structured nodes.")
        if draft.visual.artifact_type != "png" or not draft.visual.qa_passed:
            failures.append(f"Diagram PNG QA failed: {'; '.join(draft.visual.qa_issues) or 'missing artifact'}.")

    if draft.content_tag == "system_design_dissection" and draft.format not in ("diagram_image", "pdf_carousel"):
        failures.append("System design dissection must include a 1080x1350 diagram_image or pdf_carousel visual.")

    return failures


class MultiStageCritic:
    """Fail-closed 3-stage editorial critic (Factuality -> Voice -> Virality/Craft)."""

    def __init__(self, llm: LLMClientProtocol, profile: dict[str, Any]) -> None:
        self.llm = llm
        self.profile = profile
        gate = profile.get("quality_gate", {})
        self.min_fact = float(gate.get("min_factuality_score", 8.5))
        self.min_voice = float(gate.get("min_voice_score", 8.5))
        self.min_craft = float(gate.get("min_craft_score", 8.5))
        self.min_hook = float(gate.get("min_hook_score", 9.0))

    def _slot_eval_guidance(self, slot: DailySlot, content_tag: ContentTag = "") -> str:
        if content_tag == "system_design_dissection":
            return (
                "WEEKLY QUOTA MODE (system_design_dissection): Judge on (1) scroll-stopping opening hook "
                "spotlighting the real scale constraint or architectural trick, (2) authentic 'I went down "
                "the rabbit hole reading how they built this' framing — hard-fail if Priyansh pretends he "
                "built or operated the company's system, and (3) crisp 1080x1350 architecture diagram clarity "
                "strictly grounded in the cited public engineering blog."
            )
        if content_tag == "ai_trajectory":
            return (
                "WEEKLY QUOTA MODE (ai_trajectory): Judge on Priyansh's honest practitioner take on where AI "
                "is heading and how this specific release, paper, or tool affects software engineering. "
                "Strictly grounded in the fetched source; hard-fail generic AI hype cheerleading or invented metrics."
            )
        if slot == "afternoon_wit":
            return (
                "SLOT EVALUATION MODE (afternoon_wit): Judge on authentic human voice, dry comedic or "
                "observational sharpness, developer relatability, and punchy brevity (300-900 chars). "
                "Do NOT penalize for being short, text-only, or lacking an architecture diagram or tutorial. "
                "Hard-fail cringe dad-jokes, corporate LinkedIn clichés, accomplishment bragging, or fabricated claims."
            )
        if slot == "evening_curiosity":
            return (
                "SLOT EVALUATION MODE (evening_curiosity): Judge on genuine curiosity, honest 'still figuring "
                "this out' reflection, conversational human tone, and whether the closing question sparks real "
                "peer conversation among engineers. Do NOT penalize for being text-only or open-ended rather "
                "than a finished tutorial. Hard-fail LinkedIn slop, fake accomplishments, or fabricated claims."
            )
        return (
            "SLOT EVALUATION MODE (morning_build): Judge on concrete hands-on builder depth, debugging/system "
            "mechanisms, visual save-worthiness, and engineering rigor."
        )

    def _draft_snapshot(self, draft: DraftContent) -> str:
        slides_text = ""
        if draft.slides:
            slides_text = "\nSLIDES:\n" + "\n".join(
                f"  Slide {s.slide_number}: {s.headline} | {' ; '.join(s.bullets)} | {s.callout}"
                for s in draft.slides
            )
        diag_text = ""
        if draft.diagram:
            diag_text = "\nDIAGRAM:\n" + f"  {draft.diagram.title} ({draft.diagram.layout}): " + " -> ".join(
                f"{n.title} ({n.subtitle})" for n in draft.diagram.nodes
            )
        series_line = ""
        if draft.series_title and draft.episode_number is not None:
            series_line = (
                f"AUTHORIZED SERIES: {draft.series_title} "
                f"(Episode #{draft.episode_number}, Badge: {draft.series_badge})\n"
            )
        tag_line = f"CONTENT QUOTA TAG: {draft.content_tag}\n" if draft.content_tag else ""
        return (
            f"DAILY SLOT: {draft.slot}\n"
            f"{tag_line}"
            f"FORMAT: {draft.format}\n"
            f"{series_line}"
            f"HOOK ({len(draft.hook)} chars): {draft.hook}\n"
            f"CAPTION ({len(draft.caption)} chars):\n{draft.caption}"
            f"{slides_text}{diag_text}"
        )

    def evaluate(self, draft: DraftContent, topic: TopicCandidate) -> CriticReport:
        det_fails = run_deterministic_checks(draft, self.profile)
        draft_text = self._draft_snapshot(draft)
        author = self.profile.get("author", {})
        slot_eval = self._slot_eval_guidance(draft.slot, draft.content_tag)

        # Stage 1: Factuality & Grounding
        fact_raw = self.llm.chat_json(
            system_prompt=FACT_SYSTEM_PROMPT,
            user_prompt=(
                f"AUTHOR PROFILE: {author.get('background_summary', '')}\n"
                f"{slot_eval}\n"
                f"SOURCE MATERIAL:\n{topic.raw_content[:3000]}\n\n"
                f"DRAFT TO VERIFY:\n{draft_text}"
            ),
            temperature=0.0,
            role="critic_fact",
        )
        fact = FactCheckResult(
            score=float(fact_raw.get("score", 0.0)),
            unsupported_claims=[str(x) for x in (fact_raw.get("unsupported_claims") or [])],
            hard_fail=bool(fact_raw.get("hard_fail", False)),
            rationale=str(fact_raw.get("rationale", "")),
            fix_instructions=[str(x) for x in (fact_raw.get("fix_instructions") or [])],
        )

        positioning = self.profile.get("positioning", {})
        audience = self.profile.get("audience", {})
        style_anchors = self.profile.get("style_anchors", {})
        observations = self.profile.get("post_observations", {})
        readers = ", ".join(audience.get("primary_readers", []))
        exclusions = "; ".join(style_anchors.get("strict_exclusions") or [])
        obs_synthesis = str(observations.get("editorial_synthesis") or "")

        # Stage 2: Voice & Anti-Slop
        voice_raw = self.llm.chat_json(
            system_prompt=VOICE_SYSTEM_PROMPT,
            user_prompt=(
                f"TARGET VOICE: {self.profile.get('voice', {}).get('persona', '')}\n"
                f"READER PROMISE: {positioning.get('reader_promise', '')}\n"
                f"POSITIONING ARC: {positioning.get('narrative_arc', '')}\n"
                f"PRIMARY READERS: {readers}\n"
                f"HARD EXCLUSIONS (hard_fail if violated): {exclusions}\n"
                f"{slot_eval}\n"
                f"DRAFT TO AUDIT:\n{draft_text}"
            ),
            temperature=0.0,
            role="critic_voice",
        )
        voice = VoiceCheckResult(
            score=float(voice_raw.get("score", 0.0)),
            slop_flags=[str(x) for x in (voice_raw.get("slop_flags") or [])],
            hard_fail=bool(voice_raw.get("hard_fail", False)),
            rationale=str(voice_raw.get("rationale", "")),
            fix_instructions=[str(x) for x in (voice_raw.get("fix_instructions") or [])],
        )

        sig_hooks = style_anchors.get("signature_hooks") or []
        hook_benchmarks = "\n".join(
            f"- ({h.get('pattern', 'signature')}): {repr(str(h.get('hook', '')).strip())}"
            for h in sig_hooks
            if str(h.get("hook", "")).strip()
        )

        # Stage 3: Virality, Hook & Craft
        craft_raw = self.llm.chat_json(
            system_prompt=CRAFT_SYSTEM_PROMPT,
            user_prompt=(
                f"HOOK ARCHETYPE: {draft.hook_archetype}\n"
                f"REQUIRED MINIMUM HOOK SCORE: {self.min_hook}/10\n"
                f"PRIMARY READERS: {readers}\n"
                f"CAREER OBJECTIVE: {positioning.get('career_objective', '')}\n"
                f"HISTORICAL POST OBSERVATIONS: {obs_synthesis}\n"
                f"PRIYANSH'S REAL SIGNATURE HOOK BENCHMARKS (grade opening 1-3 lines against this bar):\n"
                f"{hook_benchmarks}\n"
                f"{slot_eval}\n"
                f"VISUAL QA PASSED: {draft.visual.qa_passed} ({draft.visual.qa_issues})\n"
                f"DRAFT TO SCORE:\n{draft_text}"
            ),
            temperature=0.0,
            role="critic_craft",
        )
        craft = CraftCheckResult(
            score=float(craft_raw.get("score", 0.0)),
            hook_score=float(craft_raw.get("hook_score", craft_raw.get("score", 0.0))),
            save_worthiness_score=float(craft_raw.get("save_worthiness_score", craft_raw.get("score", 0.0))),
            hard_fail=bool(craft_raw.get("hard_fail", False)),
            rationale=str(craft_raw.get("rationale", "")),
            fix_instructions=[str(x) for x in (craft_raw.get("fix_instructions") or [])],
        )

        visual_ok = draft.visual.qa_passed
        passed = (
            len(det_fails) == 0
            and visual_ok
            and not fact.hard_fail
            and not voice.hard_fail
            and not craft.hard_fail
            and fact.score >= self.min_fact
            and voice.score >= self.min_voice
            and craft.score >= self.min_craft
            and craft.hook_score >= self.min_hook
        )

        instructions: list[str] = []
        instructions.extend(det_fails)
        instructions.extend(fact.fix_instructions)
        instructions.extend(voice.fix_instructions)
        instructions.extend(craft.fix_instructions)
        if craft.hook_score < self.min_hook:
            instructions.append(
                f"Opening hook scored {craft.hook_score:.1f}/10 (< {self.min_hook:.1f} signature hook bar). "
                "Brainstorm 3 stronger candidates and rewrite the opening 1-3 lines (<=210 chars) with concrete "
                "tension, staccato constraint stack, expectation subversion, misdiagnosis twist, or vivid human contrast."
            )
        if not instructions and not passed:
            instructions.append(
                f"Raise all critic scores >= {self.min_fact}/{self.min_voice}/{self.min_craft} "
                f"and hook_score >= {self.min_hook} "
                f"(current: fact={fact.score}, voice={voice.score}, craft={craft.score}, hook={craft.hook_score})."
            )

        return CriticReport(
            passed=passed,
            deterministic_hard_fails=det_fails,
            fact_check=fact,
            voice_check=voice,
            craft_check=craft,
            visual_qa_passed=visual_ok,
            visual_qa_issues=list(draft.visual.qa_issues),
            revision_instructions=instructions,
        )


def produce_reviewed_draft(
    *,
    db: Database,
    writer: ContentWriter,
    critic: MultiStageCritic,
    candidate_topics: list[TopicCandidate],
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
    max_revision_rounds: int = 3,
    max_topic_fallbacks: int = 3,
) -> tuple[TopicCandidate, DraftContent, CriticReport] | None:
    """Fail-closed production loop with iterative revision and automatic topic fallback.

    Returns (topic, approved_draft, critic_report) or None if all topics trip the circuit breaker.
    """
    for topic in candidate_topics[:max_topic_fallbacks]:
        draft = writer.draft_post(
            topic=topic,
            post_format=post_format,
            hook_archetype=hook_archetype,
            publish_window=publish_window,
            slot=slot,
            content_tag=content_tag,
            strategy=strategy,
            winning_examples=winning_examples,
            series=series,
            episode_number=episode_number,
            retrospective=retrospective,
        )

        for round_idx in range(max_revision_rounds + 1):
            report = critic.evaluate(draft, topic)
            if report.passed:
                draft.status = "approved"
                draft.id = db.save_draft(draft, report)
                if topic.id is not None:
                    db.update_topic_status(topic.id, "selected")
                return topic, draft, report

            draft.status = "rejected"
            draft.id = db.save_draft(draft, report)

            if round_idx < max_revision_rounds:
                draft = writer.revise_post(
                    topic=topic,
                    previous_draft=draft,
                    revision_instructions=report.revision_instructions,
                )

        # Topic exhausted all revision rounds -> mark rejected and auto-fallback to next topic
        if topic.id is not None:
            db.update_topic_status(topic.id, "rejected")

    return None
