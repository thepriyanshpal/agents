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
HARD_MAX_EMOJIS = 8


def _tokenize_hook(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _opening_two_lines(draft: DraftContent) -> str:
    source = draft.hook.strip() or draft.caption.strip()
    lines = [ln.strip() for ln in source.splitlines() if ln.strip()][:2]
    if len(lines) < 2 and draft.caption.strip():
        cap_lines = [ln.strip() for ln in draft.caption.splitlines() if ln.strip()][:2]
        if len(cap_lines) > len(lines):
            lines = cap_lines
    return "\n".join(lines)


def detect_hook_recycling(
    opening_text: str,
    references: list[tuple[str, str]],
    *,
    min_consecutive: int = 4,
    max_token_overlap: float = 0.45,
) -> list[str]:
    """Deterministically hard-fail hooks that recycle >=4 consecutive words or >45% token overlap."""
    open_tokens = _tokenize_hook(opening_text)
    if len(open_tokens) < min_consecutive:
        return []
    open_set = set(open_tokens)
    open_ngrams = {
        tuple(open_tokens[i : i + min_consecutive])
        for i in range(len(open_tokens) - min_consecutive + 1)
    }

    failures: list[str] = []
    for label, ref_text in references:
        ref_tokens = _tokenize_hook(ref_text)
        if len(ref_tokens) < min_consecutive:
            continue
        ref_ngrams = {
            tuple(ref_tokens[i : i + min_consecutive])
            for i in range(len(ref_tokens) - min_consecutive + 1)
        }
        shared_ngram = open_ngrams & ref_ngrams
        if shared_ngram:
            phrase = " ".join(next(iter(shared_ngram)))
            failures.append(
                f"Recycled hook phrasing detected ({label}): shared >=4 consecutive words '{phrase}'. "
                "Write a 100% original opening hook."
            )
            continue

        ref_set = set(ref_tokens)
        overlap = len(open_set & ref_set) / max(1, min(len(open_set), len(ref_set)))
        if overlap > max_token_overlap:
            failures.append(
                f"Recycled hook detected ({label}): {overlap:.0%} token overlap (> {int(max_token_overlap * 100)}% max). "
                "Never copy benchmark hook premises or prior published openings."
            )
    return failures


FACT_SYSTEM_PROMPT = """You are Stage 1 of a fail-closed LinkedIn editorial gate: STAFF-ENGINEER TECHNICAL PRECISION, EMPLOYER-SAFETY & GROUNDING VERIFIER.
IMPORTANT STORYTELLING POLICY: Realistic, employer-safe dramatized/hypothetical first-person engineering stories and debugging scenarios (e.g., debugging a RAG service, an eval pipeline, a local inference test, a Kafka consumer, or an internal automation) ARE EXPLICITLY ALLOWED — DO NOT reject a post merely because the first-person debugging scenario is not listed in VERIFIED PROOF POINTS!
Instead, apply strict Staff/Principal-engineer scrutiny and HARD-FAIL ANY of the following:
1. Any sloppy, factually wrong, or technically inaccurate blanket claim that fails Staff/Principal engineer review (e.g., claiming Ollama cannot process parallel requests when OLLAMA_NUM_PARALLEL exists, mixing staging/production without explaining the architectural difference, wrong KV-cache/batching/networking/SQL mechanics, or implausible/contradictory before-and-after numbers).
2. Any leaked or fabricated real employer/client secrets, real private customer details, or fake senior credentials Priyansh does not hold ("as a CTO", "my team of 100").
3. Any misrepresented claim about a real named external company, paper, or benchmark (e.g., distorting the cited SOURCE MATERIAL or pretending Priyansh built/operated Discord/Stripe/Cloudflare's system).
Return ONLY valid JSON:
{
  "score": 0.0-10.0,
  "unsupported_claims": ["exact technical inaccuracy, employer-safety issue, or distorted external source claim if any"],
  "hard_fail": true/false,
  "rationale": "1-2 concise sentences",
  "fix_instructions": ["specific technical precision fix"]
}
Set hard_fail=true if ANY item (1-3) above is violated."""

VOICE_SYSTEM_PROMPT = """You are Stage 2 of a fail-closed LinkedIn editorial gate: VOICE, AUTHENTICITY & ANTI-TRY-HARD EDITOR.
Evaluate whether this draft authentically matches Priyansh Pal's voice & staccato discovery-driven rhythm:
- Bang-on Hook (NO spoiler in line 2) -> Wrong Assumptions (❌) -> Investigation / Escalation -> 💡 Mental-Model Flip -> Concrete Technical Fix / Code / Config / ✅ Bullets -> Hard-Hitting Emotional Punchline Takeaway + peer question.
- Realistic, employer-safe first-person engineering stories/incidents ARE encouraged when technically airtight.
- Scannable 1-2 line staccato beats (never dense 3-4 line walls of text) with tasteful functional emojis (3-6 natural emojis encouraged; never penalize 0-6 emojis, never spam).
- ZERO "AI trying-too-hard wit": hard-fail cutesy manufactured lines ("delightfully humbling", "decides to take a nap", coffee-shop/barista analogies replacing technical substance) or robotic "Mistake -> Spoiler -> Buzzwords -> Joke -> Engagement question" templates.
- Target readers are Engineering Managers, Staff/Principal engineers, AI founders, and serious builders.
Return ONLY valid JSON:
{
  "score": 0.0-10.0,
  "slop_flags": ["AI try-hard wit, spoiler in line 2, dense wall of text, coffee-shop analogy, fake guru bravado, or weak punchline"],
  "hard_fail": true/false,
  "rationale": "1-2 concise sentences",
  "fix_instructions": ["specific rewrite guidance"]
}
Set hard_fail=true if it contains AI trying-too-hard wit, manufactured humor formulas, line-2 spoiler, dense 3-4 line textbook paragraphs, fake guru bravado, or exaggerated seniority."""

CRAFT_SYSTEM_PROMPT = """You are Stage 3 of a fail-closed LinkedIn editorial gate: VIRALITY, STAFF-LEVEL CRAFT & 5-DIMENSION RUBRIC CRITIC.
Evaluate the draft strictly across FIVE gated dimensions (minimum >=8.5/10 on storytelling, technical_credibility, authenticity, and educational_value; minimum >=9.0/10 on hook_score):
1. hook_score (>=9.0): Opening 1-2 lines create scroll-stopping tension via original friction, expectation subversion, staccato constraint stack, misdiagnosis twist, or vivid contrast — WITHOUT spoiling the answer in line 2 and WITHOUT recycling benchmark hook templates.
2. storytelling_score (>=8.5): Full discovery-driven staccato 1-line arc (Hook -> Wrong Assumptions ❌ -> Investigation/Escalation -> 💡 Mental-Model Flip -> Concrete Fix/Code/✅ Bullets -> Hard-Hitting Punchline Takeaway). Never "Mistake -> Spoiler -> Buzzwords -> Joke -> Question" and never dense walls of text.
3. technical_credibility_score (>=8.5): Every technical mechanism, investigation step, config/code fix, and before/after number holds up under Staff/Principal engineer scrutiny (realistic employer-safe first-person scenarios ARE welcome when technically airtight; hard-fail sloppy blanket claims or unexplained staging/prod leaps).
4. authenticity_score (>=8.5): Reads like a sharp, real engineer — ZERO "AI trying-too-hard wit" ("delightfully humbling", "decides to take a nap", coffee-shop analogies, forced quips).
5. educational_value_score (>=8.5): Delivers concrete, save-worthy technical depth (exact mechanism/config/code/architecture) and ONE hard-hitting, memorable engineering or career punchline takeaway.
Return ONLY valid JSON:
{
  "score": 0.0-10.0,
  "hook_score": 0.0-10.0,
  "storytelling_score": 0.0-10.0,
  "technical_credibility_score": 0.0-10.0,
  "authenticity_score": 0.0-10.0,
  "educational_value_score": 0.0-10.0,
  "save_worthiness_score": 0.0-10.0,
  "hard_fail": true/false,
  "rationale": "1-2 concise sentences",
  "fix_instructions": ["specific craft improvement"]
}
Set hard_fail=true if ANY dimension fails its bar, the opener is generic/flat/recycled/spoils line 2, it contains AI try-hard wit or sloppy technical claims, or it lacks a hard-hitting takeaway."""


def run_deterministic_checks(
    draft: DraftContent,
    profile: dict[str, Any],
    *,
    recent_post_openings: list[str] | None = None,
) -> list[str]:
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

    # Deterministic hook anti-recycling check against signature_hooks + previously published posts
    opening = _opening_two_lines(draft)
    hook_refs: list[tuple[str, str]] = []
    for item in (profile.get("style_anchors") or {}).get("signature_hooks") or []:
        ref_hook = str(item.get("hook") or "").strip()
        if ref_hook:
            hook_refs.append((f"signature_hook:{item.get('pattern', 'benchmark')}", ref_hook))
    for idx, prev_open in enumerate(recent_post_openings or [], start=1):
        if prev_open.strip():
            hook_refs.append((f"published_post#{idx}", prev_open))
    failures.extend(detect_hook_recycling(opening, hook_refs))

    # Reject Unicode mathematical fake-bold/italic characters (U+1D400–U+1D7FF) anywhere in post
    all_text_parts = [caption, draft.hook]
    for s in draft.slides:
        all_text_parts.extend([s.headline, s.kicker, s.callout, *s.bullets])
    if draft.diagram:
        all_text_parts.extend([draft.diagram.title, draft.diagram.subtitle, draft.diagram.footer_takeaway])
        for n in draft.diagram.nodes:
            all_text_parts.extend([n.title, n.subtitle])
    if draft.wit_card:
        all_text_parts.extend([
            draft.wit_card.kicker,
            draft.wit_card.headline,
            draft.wit_card.left_label,
            draft.wit_card.left_body,
            draft.wit_card.right_label,
            draft.wit_card.right_body,
            draft.wit_card.takeaway,
        ])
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
        has_diagram = draft.diagram is not None and len(draft.diagram.nodes) >= 2
        has_wit_card = (
            draft.wit_card is not None
            and bool(draft.wit_card.headline.strip())
            and bool(draft.wit_card.left_body.strip())
            and bool(draft.wit_card.right_body.strip())
        )
        if not (has_diagram or has_wit_card):
            failures.append("Visual image post missing structured diagram nodes or 2-panel wit_card.")
        if draft.visual.artifact_type != "png" or not draft.visual.qa_passed:
            failures.append(f"Visual PNG QA failed: {'; '.join(draft.visual.qa_issues) or 'missing artifact'}.")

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
                "SLOT EVALUATION MODE (afternoon_wit): Judge on discovery-driven engineering storytelling (NO line-2 spoiler), "
                "Staff/Principal-level technical accuracy, realistic employer-safe first-person tension, punchy brevity (300-900 chars), "
                "and concrete educational value paired with a crisp light-mode 2-panel visual card. "
                "Hard-fail 'AI trying-too-hard wit' ('delightfully humbling', 'decides to take a nap', coffee-shop analogies), "
                "'Mistake -> Spoiler -> Buzzwords -> Joke -> Question' formulas, sloppy blanket technical claims, "
                "accomplishment bragging, or leaked real employer/client secrets."
            )
        if slot == "evening_curiosity":
            return (
                "SLOT EVALUATION MODE (evening_curiosity): Judge on realistic employer-safe first-person engineering tension OR "
                "genuine curiosity ('I dug into...' / 'When you look at how X handles...'), discovery-driven storytelling (NO line-2 spoiler), "
                "Staff/Principal-level technical accuracy, authentic human voice, concrete educational takeaway, and a closing peer question "
                "paired with a crisp light-mode 2-panel visual card. "
                "Hard-fail AI try-hard wit, sloppy technical claims, fake accomplishments, or leaked real employer/client secrets."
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
        wit_text = ""
        if draft.wit_card:
            wc = draft.wit_card
            wit_text = (
                f"\nVISUAL CARD ({wc.kicker}): {wc.headline} | "
                f"{wc.left_label}: {wc.left_body} VS {wc.right_label}: {wc.right_body} | "
                f"Takeaway: {wc.takeaway}"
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
            f"{slides_text}{diag_text}{wit_text}"
        )

    def evaluate(
        self,
        draft: DraftContent,
        topic: TopicCandidate,
        *,
        recent_post_openings: list[str] | None = None,
    ) -> CriticReport:
        det_fails = run_deterministic_checks(
            draft,
            self.profile,
            recent_post_openings=recent_post_openings,
        )
        draft_text = self._draft_snapshot(draft)
        author = self.profile.get("author", {})
        style_anchors = self.profile.get("style_anchors", {})
        proof_points = "\n".join(f"- {p}" for p in (author.get("real_proof_points") or []))
        story_bank = "\n".join(
            f"- [{s.get('id', '')}] {s.get('anchor', '')}"
            for s in (style_anchors.get("public_story_bank") or [])
        )
        slot_eval = self._slot_eval_guidance(draft.slot, draft.content_tag)

        # Stage 1: Factuality & Grounding
        fact_raw = self.llm.chat_json(
            system_prompt=FACT_SYSTEM_PROMPT,
            user_prompt=(
                f"AUTHOR PROFILE: {author.get('background_summary', '')}\n"
                f"VERIFIED PROOF POINTS:\n{proof_points}\n"
                f"PUBLIC-SAFE STORY ANCHORS:\n{story_bank}\n"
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
        base_craft_score = float(craft_raw.get("score", 0.0))
        craft = CraftCheckResult(
            score=base_craft_score,
            hook_score=float(craft_raw.get("hook_score", base_craft_score)),
            save_worthiness_score=float(craft_raw.get("save_worthiness_score", base_craft_score)),
            storytelling_score=float(craft_raw.get("storytelling_score", base_craft_score)),
            technical_credibility_score=float(craft_raw.get("technical_credibility_score", base_craft_score)),
            authenticity_score=float(craft_raw.get("authenticity_score", base_craft_score)),
            educational_value_score=float(craft_raw.get("educational_value_score", base_craft_score)),
            hard_fail=bool(craft_raw.get("hard_fail", False)),
            rationale=str(craft_raw.get("rationale", "")),
            fix_instructions=[str(x) for x in (craft_raw.get("fix_instructions") or [])],
        )

        dim_bar = self.min_craft
        weak_dims: list[tuple[str, float]] = [
            (name, val)
            for name, val in (
                ("storytelling", craft.storytelling_score),
                ("technical_credibility", craft.technical_credibility_score),
                ("authenticity", craft.authenticity_score),
                ("educational_value", craft.educational_value_score),
            )
            if val < dim_bar
        ]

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
            and len(weak_dims) == 0
        )

        instructions: list[str] = []
        instructions.extend(det_fails)
        instructions.extend(fact.fix_instructions)
        instructions.extend(voice.fix_instructions)
        instructions.extend(craft.fix_instructions)
        if craft.hook_score < self.min_hook:
            instructions.append(
                f"Opening hook scored {craft.hook_score:.1f}/10 (< {self.min_hook:.1f} signature hook bar). "
                "Brainstorm 3 stronger, 100% original candidates and rewrite the opening 1-3 lines (<=210 chars) "
                "with real friction/tension WITHOUT spoiling the answer in line 2."
            )
        for dim_name, dim_val in weak_dims:
            instructions.append(
                f"Dimension '{dim_name}' scored {dim_val:.1f}/10 (< {dim_bar:.1f} minimum). "
                "Strengthen discovery-driven storytelling, Staff-level technical precision, zero try-hard wit, "
                "and concrete educational takeaway."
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
    recent_openings = db.list_recent_post_openings(limit=100)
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
            report = critic.evaluate(draft, topic, recent_post_openings=recent_openings)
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
