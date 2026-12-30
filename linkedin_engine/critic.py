"""Fail-closed Quality Review Gate: Deterministic Checks -> Technical Fact Checker -> Brutal 4-Perspective Editorial Critic."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from linkedin_engine.db import Database
from linkedin_engine.llm import LLMClientProtocol
from linkedin_engine.models import (
    EDITORIAL_RUBRIC_MAX,
    ContentTag,
    CraftCheckResult,
    CriticReport,
    DailySlot,
    DraftContent,
    DraftStatus,
    EditorialCriticResult,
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
HARD_MAX_EMOJIS = 2

CHECKLIST_EMOJI_BANS: tuple[str, ...] = ("❌", "✅", "📌", "🚨")

BANNED_TEMPLATE_LABELS: tuple[str, ...] = (
    "mental-model flip",
    "the architectural fix",
    "key takeaway",
    "the problem:",
    "the solution:",
    "here's the kicker",
    "let that sink in",
    "game changer",
    "game-changer",
    "situation:",
    "task:",
    "action:",
    "result:",
    "📌 takeaway",
)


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


FACT_SYSTEM_PROMPT = """You are Stage 1 of a fail-closed LinkedIn Quality Review Gate: TECHNICAL FACT CHECKER & AUTHENTICITY AUDITOR.

Evaluate every technical claim and every personal/experiential claim with Staff/Principal software engineer rigor.

CRITICAL AUTHENTICITY RULES (HARD-FAIL REGARDLESS OF SCORE):
1. Fabricated Personal Experience: HARD-FAIL if the draft invents ANY personal experience, production incident, migration, employer activity, customer interaction, conversation, benchmark, metric, or achievement that is NOT verified in VERIFIED PROOF POINTS, PUBLIC-SAFE STORY ANCHORS, or EXPLICIT PERSONAL EXPERIENCE CONTEXT.
   - Clearly framed hypothetical scenarios ("Imagine you deploy...", "Picture a team running..."), documented public case studies ("In vLLM's architecture..."), and honest learning journeys ("While studying how inference servers handle concurrency...") ARE VALID and encouraged when the author has not personally lived the event.
   - Pretending an unlived scenario happened personally ("Last week our production inference cluster crashed...", "When we migrated from Ollama to vLLM...") when not verified IS a fabricated personal claim -> MUST populate `fabricated_personal_claims` AND set `hard_fail: true`!
2. Material Technical Inaccuracy: HARD-FAIL if ANY technical mechanism, systems math, hardware/memory behavior, concurrency model, or claim about named tools/papers/companies is materially inaccurate, misleading, or sloppy (e.g., falsely claiming Ollama has zero concurrency support when OLLAMA_NUM_PARALLEL exists, confusing prefill vs decode bottlenecks, misstating KV-cache scaling, or inventing unverified benchmark ratios as fact).
3. Confidentiality & Seniority: HARD-FAIL if the draft leaks confidential employer/client details, presents a suspected root cause as established fact, or claims senior titles Priyansh does not hold.

Return ONLY valid JSON:
{
  "score": 0.0-10.0,
  "unsupported_claims": ["exact technical inaccuracy or unsupported source claim, if any"],
  "fabricated_personal_claims": ["exact fabricated personal experience, incident, conversation, or metric, if any"],
  "claims_requiring_verification": ["specific technical claim or number that Priyansh should verify before publishing"],
  "hard_fail": true/false,
  "rationale": "1-3 crisp sentences",
  "fix_instructions": ["exact technical or authenticity correction required"]
}
Set hard_fail=true if fabricated_personal_claims is non-empty OR if there is any material technical inaccuracy, confidentiality leak, or fake seniority claim."""


EDITORIAL_CRITIC_SYSTEM_PROMPT = """You are Stage 2 of a fail-closed LinkedIn Quality Review Gate: BRUTAL 4-PERSPECTIVE EDITORIAL CRITIC.

Combine Staff software engineer technical judgment with creative director storytelling standards.
Be BRUTALLY HONEST — NEVER inflate scores! Most first drafts belong in the 65-82 range; 85+ is genuinely publish-ready, and 90+ is rare.

Evaluate the post from ALL FOUR perspectives:
1. `beginner`: A student or beginner who wants to actually understand the concept without drowning in premature jargon.
2. `senior_engineer`: A senior/Staff engineer hunting for technical inaccuracies, hand-wavy claims, or shallow reasoning.
3. `founder`: A founder or engineering leader looking for clear business relevance (cost, scaling, reliability, revenue, opportunity cost).
4. `linkedin_scroller`: A regular LinkedIn reader deciding in 2 seconds whether to click "see more" or keep scrolling.

Score HONESTLY across the exact 100-point rubric (`rubric_breakdown` MUST sum to `score_100`):
- `hook_curiosity` (0-20): Scroll-stopping 2-line opening, genuine curiosity gap, zero clickbait, original phrasing.
- `storytelling_emotional_depth` (0-20): Natural coffee-chat narrative progression, real tension and surprising discovery, zero visible template labels or mechanical rhythm.
- `technical_accuracy_depth` (0-20): Clear underlying mechanism that survives Staff-engineer scrutiny, jargon introduced only after reader cares.
- `originality_authenticity` (0-15): Sounds unmistakably like a thoughtful young engineer (zero generic AI tone, zero fabricated personal war stories, zero clichés).
- `clarity_readability` (0-10): Simple language for complex ideas, natural mix of short sentences and real paragraphs, tight ~150-250 word discipline, clean plain text.
- `business_practical_insight` (0-10): Genuine connection to engineering economics (cost, scaling, reliability, customer trust, opportunity cost) or practical decision-making.
- `memorability` (0-5): Conclusion that lingers in the reader's head rather than trailing off into generic engagement bait.

Also explicitly return:
- `drop_off_sentence`: The EXACT sentence from the draft where readers are most likely to lose interest or skim past.
- `unnecessary_jargon`: Terms introduced before the reader cares or without plain explanation.
- `artificial_storytelling`: Any forced drama, template rhythm, or artificial tension.
- `generic_ai_patterns`: Any LinkedIn broetry, corporate fluff, or LLM phrasing habits.
- `weak_conclusion`: Honest critique of the ending (or empty string if truly memorable).
- `originality_opportunities`: Concrete ways to make the insight sharper or more distinctive.
- `rewritten_weak_sections`: Concrete, stronger prose rewrites for the weakest 1-2 lines/paragraphs.
- `hard_fail`: MUST be `true` if there is fabricated personal experience, material technical inaccuracy, generic AI tone, visible template/checklist structure, no meaningful discovery, or missing narrative tension.

Return ONLY valid JSON:
{
  "score_100": 0-100,
  "rubric_breakdown": {
    "hook_curiosity": 0-20,
    "storytelling_emotional_depth": 0-20,
    "technical_accuracy_depth": 0-20,
    "originality_authenticity": 0-15,
    "clarity_readability": 0-10,
    "business_practical_insight": 0-10,
    "memorability": 0-5
  },
  "perspective_reviews": {
    "beginner": "Candid critique from beginner perspective",
    "senior_engineer": "Candid critique from senior engineer perspective",
    "founder": "Candid critique from founder perspective",
    "linkedin_scroller": "Candid critique from regular LinkedIn scroller perspective"
  },
  "drop_off_sentence": "Exact sentence from the draft where readers may lose interest",
  "unnecessary_jargon": ["..."],
  "artificial_storytelling": ["..."],
  "generic_ai_patterns": ["..."],
  "weak_conclusion": "...",
  "originality_opportunities": ["..."],
  "rewritten_weak_sections": ["Concrete stronger rewrite..."],
  "hard_fail": true/false,
  "rationale": "2-3 blunt sentences summarizing the verdict",
  "fix_instructions": ["Specific, high-leverage editorial fix"]
}"""


def run_deterministic_checks(
    draft: DraftContent,
    profile: dict[str, Any],
    *,
    recent_post_openings: list[str] | None = None,
    require_visual_artifact: bool = True,
    has_prebuilt_pdf: bool = False,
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

    # Reject decorative checklist/siren emoji spam (❌, ✅, 📌, 🚨)
    found_checklist_emojis = [em for em in CHECKLIST_EMOJI_BANS if em in caption]
    if found_checklist_emojis:
        failures.append(
            f"Decorative checklist emojis forbidden ({' '.join(found_checklist_emojis)}). "
            "Write natural conversational prose without checklist emoji bullets."
        )

    # Strict emoji cap (HARD_MAX_EMOJIS = 2)
    emoji_count = len(EMOJI_PATTERN.findall(caption))
    if emoji_count > max_emojis:
        failures.append(f"Excessive emojis ({emoji_count} > {max_emojis} allowed).")

    # Hard ban ALL visible template labels + profile anti-slop phrases
    seen_banned: set[str] = set()
    for label in BANNED_TEMPLATE_LABELS:
        low_lbl = label.lower()
        seen_banned.add(low_lbl)
        if low_lbl in lower:
            failures.append(f"Banned visible template label detected: '{label}'.")

    for phrase in anti_slop.get("banned_phrases", []):
        low_phrase = phrase.lower()
        if low_phrase in seen_banned:
            continue
        seen_banned.add(low_phrase)
        if low_phrase in lower:
            failures.append(f"Banned anti-slop phrase detected: '{phrase}'.")

    for claim in anti_slop.get("forbidden_seniority_claims", []):
        if claim.lower() in lower:
            failures.append(f"Forbidden exaggerated seniority claim detected: '{claim}'.")

    if draft.format == "pdf_carousel":
        has_valid_prebuilt_pdf = (
            has_prebuilt_pdf
            or (
                draft.visual.artifact_type == "pdf"
                and draft.visual.qa_passed
                and draft.visual.page_count >= 5
                and bool(draft.visual.file_path)
            )
        )
        if len(draft.slides) < 5 and not has_valid_prebuilt_pdf:
            failures.append(f"PDF carousel has only {len(draft.slides)} slides (minimum 5).")
        if require_visual_artifact:
            if draft.visual.artifact_type != "pdf" or not draft.visual.qa_passed:
                failures.append(f"PDF visual QA failed: {'; '.join(draft.visual.qa_issues) or 'missing artifact'}.")
        elif draft.visual.artifact_type != "none" and not draft.visual.qa_passed:
            failures.append(f"PDF visual QA failed: {'; '.join(draft.visual.qa_issues)}.")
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
        if require_visual_artifact:
            if draft.visual.artifact_type != "png" or not draft.visual.qa_passed:
                failures.append(f"Visual PNG QA failed: {'; '.join(draft.visual.qa_issues) or 'missing artifact'}.")
        elif draft.visual.artifact_type != "none" and not draft.visual.qa_passed:
            failures.append(f"Visual PNG QA failed: {'; '.join(draft.visual.qa_issues)}.")

    if draft.content_tag == "system_design_dissection" and draft.format not in ("diagram_image", "pdf_carousel"):
        failures.append("System design dissection must include a 1080x1350 diagram_image or pdf_carousel visual.")

    # Weekly Sunday series ('After the Tap') must NEVER say 'Day X/52' — always 'Episode X/52'
    if (
        draft.slot == "sunday_after_the_tap"
        or draft.content_tag == "after_the_tap"
        or "after the tap" in (draft.series_title or "").lower()
    ):
        if re.search(r"\bday\s+\d+\s*/\s*52\b", combined_text, flags=re.IGNORECASE):
            failures.append(
                "Weekly Sunday series 'After the Tap' must use 'Episode X/52', never 'Day X/52'."
            )

    # Evening 'Would you ship it?' brevity guard: keep short enough to argue with in a single comment
    if draft.slot == "evening_curiosity":
        max_words = int(slot_cfg.get("caption_max_words", 220))
        word_count = len(caption.split())
        if word_count > max_words:
            failures.append(
                f"Evening 'Would you ship it?' post too long ({word_count} words > {max_words} max) — "
                "keep it short enough to argue with in a single comment."
            )

    return failures


def _parse_rubric_breakdown(raw: Any) -> dict[str, int]:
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


class MultiStageCritic:
    """Fail-closed Quality Review Gate: Deterministic -> Technical Fact Checker -> Brutal 4-Perspective Editorial Critic."""

    def __init__(self, llm: LLMClientProtocol, profile: dict[str, Any]) -> None:
        self.llm = llm
        self.profile = profile
        gate = profile.get("quality_gate", {})
        self.min_fact = float(gate.get("min_factuality_score", 8.5))
        self.min_editorial_score_100 = int(gate.get("min_editorial_score_100", 82))

    def _slot_eval_guidance(self, slot: DailySlot, content_tag: ContentTag = "") -> str:
        if content_tag == "after_the_tap" or slot == "sunday_after_the_tap":
            return (
                "SUNDAY EDITION MODE (sunday_after_the_tap — After the Tap): Judge on (1) familiar everyday "
                "phone/app tension opening, (2) clear separation of steps & failure mode, (3) one concrete "
                "design decision + engineering term introduced after earning it, (4) explicit labeling of "
                "hypothetical designs/fictional orders (zero fabricated employer incidents), (5) weekly "
                "'Episode X/52' wording (NEVER 'Day X/52'), and (6) one clear question any reader can answer."
            )

        if slot == "afternoon_wit":
            slot_msg = (
                "SLOT EVALUATION MODE (afternoon_wit) — 02 / How it works: Judge on (1) hands-on engineering "
                "puzzle framing (~130-220 words), (2) ONE concrete moving part in a backend/automation/AI tool, "
                "(3) a verifiable small test, crisp sketch/diagram, or before-and-after trace so a working "
                "engineer can check the reasoning, (4) Staff-engineer technical accuracy, zero template headers, "
                "zero checklist emojis, and honest labeling of hypothetical/toy setups."
            )
        elif slot == "evening_curiosity":
            slot_msg = (
                "SLOT EVALUATION MODE (evening_curiosity) — 03 / Would you ship it?: Judge on sharp product & "
                "business decision clarity (~110-190 words — MUST stay short enough to argue with in a single "
                "comment). ALL FOUR MANDATORY ELEMENTS MUST BE PRESENT (set hard_fail=true if any is missing): "
                "(1) explicit customer, (2) explicit cost of being wrong, (3) clear reason for the call, and "
                "(4) concrete evidence that could change the author's mind. Zero fabricated personal war stories."
            )
        else:
            slot_msg = (
                "SLOT EVALUATION MODE (morning_build) — 01 / The engineer I'm becoming: Judge on (1) people-first "
                "opening (6.64x historical signal — penalize/hard-fail dry technical-first lectures with no human "
                "moment), (2) relatable junior-engineer / on-call-to-builder moment grounded strictly in "
                "PUBLIC-SAFE STORY ANCHORS or VERIFIED PROOF POINTS (hard-fail fabricated memories or private/"
                "Amdocs leaks), (3) one specific, accurate engineering lesson, and (4) a concrete next-shift action "
                "a junior engineer can try immediately (~150-240 words, zero template labels)."
            )

        if content_tag == "system_design_dissection":
            return (
                "WEEKLY QUOTA MODE (system_design_dissection): Judge on (1) scroll-stopping 2-line hook "
                "spotlighting the real scale constraint or architectural trick, (2) authentic public_case_study "
                "framing — hard-fail if Priyansh pretends he built or operated the company's system, and "
                "(3) crisp 1080x1350 architecture visual clarity strictly grounded in the cited source.\n"
                f"{slot_msg}"
            )
        if content_tag == "ai_trajectory":
            return (
                "WEEKLY QUOTA MODE (ai_trajectory): Judge on Priyansh's honest practitioner take on where AI "
                "is heading and what this specific release, paper, or tool changes for engineering & economics. "
                "Strictly grounded in the fetched source; hard-fail hype cheerleading or invented metrics.\n"
                f"{slot_msg}"
            )
        return slot_msg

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
        word_count = len(draft.caption.split())
        return (
            f"DAILY SLOT: {draft.slot}\n"
            f"{tag_line}"
            f"FORMAT: {draft.format}\n"
            f"DECLARED NARRATIVE PERSPECTIVE: {draft.narrative_perspective}\n"
            f"{series_line}"
            f"HOOK ({len(draft.hook)} chars): {draft.hook}\n"
            f"CAPTION ({len(draft.caption)} chars, {word_count} words):\n{draft.caption}"
            f"{slides_text}{diag_text}{wit_text}"
        )

    def evaluate(
        self,
        draft: DraftContent,
        topic: TopicCandidate,
        *,
        recent_post_openings: list[str] | None = None,
        personal_experience_context: str = "",
        require_visual_artifact: bool = True,
        has_prebuilt_pdf: bool = False,
    ) -> CriticReport:
        det_fails = run_deterministic_checks(
            draft,
            self.profile,
            recent_post_openings=recent_post_openings,
            require_visual_artifact=require_visual_artifact,
            has_prebuilt_pdf=has_prebuilt_pdf,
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
        exp_ctx_block = (
            f"EXPLICIT PERSONAL EXPERIENCE CONTEXT (AUTHOR-STATED TRUTH):\n{personal_experience_context}\n"
            if personal_experience_context.strip()
            else ""
        )

        # Stage 1: Technical Fact Checker & Authenticity Auditor
        fact_raw = self.llm.chat_json(
            system_prompt=FACT_SYSTEM_PROMPT,
            user_prompt=(
                f"AUTHOR PROFILE: {author.get('background_summary', '')}\n"
                f"VERIFIED PROOF POINTS:\n{proof_points}\n"
                f"PUBLIC-SAFE STORY ANCHORS:\n{story_bank}\n"
                f"{exp_ctx_block}"
                f"{slot_eval}\n"
                f"SOURCE MATERIAL:\n{topic.raw_content[:3000]}\n\n"
                f"DRAFT TO VERIFY:\n{draft_text}"
            ),
            temperature=0.0,
            role="critic_fact",
        )
        fabricated_personal = [str(x).strip() for x in (fact_raw.get("fabricated_personal_claims") or []) if str(x).strip()]
        unsupported = [str(x).strip() for x in (fact_raw.get("unsupported_claims") or []) if str(x).strip()]
        verify_claims = [str(x).strip() for x in (fact_raw.get("claims_requiring_verification") or []) if str(x).strip()]
        fact_hard_fail = bool(fact_raw.get("hard_fail", False)) or bool(fabricated_personal)
        fact = FactCheckResult(
            score=max(0.0, min(10.0, float(fact_raw.get("score", 0.0) or 0.0))),
            unsupported_claims=unsupported,
            fabricated_personal_claims=fabricated_personal,
            claims_requiring_verification=verify_claims,
            hard_fail=fact_hard_fail,
            rationale=str(fact_raw.get("rationale", "")),
            fix_instructions=[str(x).strip() for x in (fact_raw.get("fix_instructions") or []) if str(x).strip()],
        )

        # Stage 2: Brutal 4-Perspective Editorial Critic
        positioning = self.profile.get("positioning", {})
        audience = self.profile.get("audience", {})
        observations = self.profile.get("post_observations", {})
        readers = ", ".join(audience.get("primary_readers", []))
        exclusions = "; ".join(style_anchors.get("strict_exclusions") or [])
        obs_synthesis = str(observations.get("editorial_synthesis") or "")
        sig_hooks = style_anchors.get("signature_hooks") or []
        hook_benchmarks = "\n".join(
            f"- ({h.get('pattern', 'signature')}): {repr(str(h.get('hook', '')).strip())}"
            for h in sig_hooks
            if str(h.get("hook", "")).strip()
        )

        visual_qa_note = (
            "pending post-approval render"
            if (not require_visual_artifact and draft.visual.artifact_type == "none")
            else f"{draft.visual.qa_passed} ({draft.visual.qa_issues})"
        )

        editorial_raw = self.llm.chat_json(
            system_prompt=EDITORIAL_CRITIC_SYSTEM_PROMPT,
            user_prompt=(
                f"TARGET VOICE: {self.profile.get('voice', {}).get('persona', '')}\n"
                f"POSITIONING: {positioning.get('career_objective', '')}\n"
                f"PRIMARY READERS: {readers}\n"
                f"HARD EXCLUSIONS: {exclusions}\n"
                f"HISTORICAL POST OBSERVATIONS: {obs_synthesis}\n"
                f"PRIYANSH'S SIGNATURE HOOK BAR (structural quality bar — NEVER copy):\n{hook_benchmarks}\n"
                f"{exp_ctx_block}"
                f"{slot_eval}\n"
                f"FACT CHECKER FINDINGS: score={fact.score}/10, hard_fail={fact.hard_fail}, "
                f"unsupported={fact.unsupported_claims}, fabricated={fact.fabricated_personal_claims}\n"
                f"VISUAL QA PASSED: {visual_qa_note}\n"
                f"SOURCE MATERIAL SUMMARY:\n{topic.raw_content[:2000]}\n\n"
                f"DRAFT TO CRITIQUE BRUTALLY:\n{draft_text}"
            ),
            temperature=0.0,
            role="critic_editorial",
        )

        breakdown = _parse_rubric_breakdown(editorial_raw.get("rubric_breakdown"))
        if len(breakdown) == len(EDITORIAL_RUBRIC_MAX):
            score_100 = sum(breakdown.values())
        elif "score_100" in editorial_raw and editorial_raw["score_100"] is not None:
            score_100 = max(0, min(100, int(round(float(editorial_raw["score_100"])))))
        elif "score" in editorial_raw and editorial_raw["score"] is not None:
            raw_s = float(editorial_raw["score"])
            score_100 = max(0, min(100, int(round(raw_s * 10.0 if raw_s <= 10.0 else raw_s))))
        else:
            score_100 = 0

        raw_persp = editorial_raw.get("perspective_reviews") or {}
        perspective_reviews = {
            k: str(raw_persp.get(k) or "").strip()
            for k in ("beginner", "senior_engineer", "founder", "linkedin_scroller")
            if isinstance(raw_persp, dict) and str(raw_persp.get(k) or "").strip()
        }

        editorial = EditorialCriticResult(
            score_100=score_100,
            rubric_breakdown=breakdown,
            perspective_reviews=perspective_reviews,
            drop_off_sentence=str(editorial_raw.get("drop_off_sentence") or "").strip(),
            unnecessary_jargon=[str(x).strip() for x in (editorial_raw.get("unnecessary_jargon") or []) if str(x).strip()],
            artificial_storytelling=[str(x).strip() for x in (editorial_raw.get("artificial_storytelling") or []) if str(x).strip()],
            generic_ai_patterns=[str(x).strip() for x in (editorial_raw.get("generic_ai_patterns") or []) if str(x).strip()],
            weak_conclusion=str(editorial_raw.get("weak_conclusion") or "").strip(),
            originality_opportunities=[str(x).strip() for x in (editorial_raw.get("originality_opportunities") or []) if str(x).strip()],
            rewritten_weak_sections=[str(x).strip() for x in (editorial_raw.get("rewritten_weak_sections") or []) if str(x).strip()],
            hard_fail=bool(editorial_raw.get("hard_fail", False)),
            rationale=str(editorial_raw.get("rationale") or "").strip(),
            fix_instructions=[str(x).strip() for x in (editorial_raw.get("fix_instructions") or []) if str(x).strip()],
        )

        # Backwards-compatible summary mirrors mapped cleanly from editorial_check
        score_10 = round(editorial.score_100 / 10.0, 2)
        hook_10 = round((breakdown.get("hook_curiosity", score_10 * 2.0) / 20.0) * 10.0, 2)
        story_10 = round((breakdown.get("storytelling_emotional_depth", score_10 * 2.0) / 20.0) * 10.0, 2)
        tech_10 = round((breakdown.get("technical_accuracy_depth", score_10 * 2.0) / 20.0) * 10.0, 2)
        auth_10 = round((breakdown.get("originality_authenticity", score_10 * 1.5) / 15.0) * 10.0, 2)
        biz_10 = round((breakdown.get("business_practical_insight", score_10) / 10.0) * 10.0, 2)

        voice_compat = VoiceCheckResult(
            score=min(10.0, max(0.0, auth_10)),
            slop_flags=list(editorial.generic_ai_patterns),
            hard_fail=editorial.hard_fail,
            rationale=editorial.rationale,
            fix_instructions=list(editorial.fix_instructions),
        )
        craft_compat = CraftCheckResult(
            score=min(10.0, max(0.0, score_10)),
            hook_score=min(10.0, max(0.0, hook_10)),
            save_worthiness_score=min(10.0, max(0.0, biz_10)),
            storytelling_score=min(10.0, max(0.0, story_10)),
            technical_credibility_score=min(10.0, max(0.0, tech_10)),
            authenticity_score=min(10.0, max(0.0, auth_10)),
            educational_value_score=min(10.0, max(0.0, biz_10)),
            hard_fail=editorial.hard_fail,
            rationale=editorial.rationale,
            fix_instructions=list(editorial.fix_instructions),
        )

        visual_ok = draft.visual.qa_passed
        passed = (
            len(det_fails) == 0
            and visual_ok
            and not fact.hard_fail
            and not editorial.hard_fail
            and fact.score >= self.min_fact
            and editorial.score_100 >= self.min_editorial_score_100
        )

        instructions: list[str] = []
        instructions.extend(det_fails)
        for fab in fact.fabricated_personal_claims:
            instructions.append(
                f"HARD-FAIL FABRICATED PERSONAL CLAIM: {fab} — remove fabricated first-person framing and reframe "
                "honestly as hypothetical_scenario, public_case_study, or learning_journey."
            )
        for unsup in fact.unsupported_claims:
            instructions.append(f"TECHNICAL ACCURACY FIX: {unsup}")
        instructions.extend(fact.fix_instructions)
        if editorial.drop_off_sentence:
            instructions.append(f"FIX DROP-OFF SENTENCE: '{editorial.drop_off_sentence}'")
        if editorial.weak_conclusion:
            instructions.append(f"STRENGTHEN CONCLUSION: {editorial.weak_conclusion}")
        for rw in editorial.rewritten_weak_sections:
            instructions.append(f"EDITORIAL REWRITE GUIDANCE: {rw}")
        instructions.extend(editorial.fix_instructions)

        if not instructions and not passed:
            instructions.append(
                f"Raise fact score >= {self.min_fact}/10 (current {fact.score}) and brutal editorial score "
                f">= {self.min_editorial_score_100}/100 (current {editorial.score_100}/100)."
            )

        return CriticReport(
            passed=passed,
            deterministic_hard_fails=det_fails,
            fact_check=fact,
            editorial_check=editorial,
            voice_check=voice_compat,
            craft_check=craft_compat,
            visual_qa_passed=visual_ok,
            visual_qa_issues=list(draft.visual.qa_issues),
            revision_instructions=instructions,
        )


def _check_rendered_visual(draft: DraftContent) -> list[str]:
    issues: list[str] = []
    if draft.format == "pdf_carousel":
        if draft.visual.artifact_type != "pdf" or not draft.visual.qa_passed:
            issues.append(
                f"PDF visual QA failed: {'; '.join(draft.visual.qa_issues) or 'missing artifact'}."
            )
    elif draft.format == "diagram_image":
        if draft.visual.artifact_type != "png" or not draft.visual.qa_passed:
            issues.append(
                f"Visual PNG QA failed: {'; '.join(draft.visual.qa_issues) or 'missing artifact'}."
            )
    elif not draft.visual.qa_passed:
        issues.append(
            f"Visual QA failed: {'; '.join(draft.visual.qa_issues) or 'visual QA failed'}."
        )
    return issues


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
    ready_status: DraftStatus | None = None,
    brief: dict[str, str] | None = None,
    prebuilt_pdf_path: str | Path | None = None,
) -> tuple[TopicCandidate, DraftContent, CriticReport] | None:
    """Fail-closed Storytelling -> Technical Fact Checker -> Editorial Critic -> Quality Review Gate loop.

    Defers visual / gpt-image-2 rendering until AFTER a draft passes the critic so rejected drafts
    and intermediate revisions never waste image generation calls.

    Returns (topic, ready_draft, critic_report) or None if all topics trip the circuit breaker.
    """
    if ready_status is None:
        require_approval = bool((writer.profile.get("approval") or {}).get("require_human_approval", False))
        resolved_ready_status: DraftStatus = "pending_approval" if require_approval else "approved"
    else:
        resolved_ready_status = ready_status

    recent_openings = db.list_recent_post_openings(limit=100)
    personal_exp_ctx = str((brief or {}).get("personal_experience") or "")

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
            brief=brief,
            prebuilt_pdf_path=prebuilt_pdf_path,
            render_visual=False,
        )

        for round_idx in range(max_revision_rounds + 1):
            report = critic.evaluate(
                draft,
                topic,
                recent_post_openings=recent_openings,
                personal_experience_context=personal_exp_ctx,
                require_visual_artifact=False,
                has_prebuilt_pdf=bool(prebuilt_pdf_path),
            )
            if report.passed:
                writer.render_visual_for_draft(
                    draft,
                    topic=topic,
                    prebuilt_pdf_path=prebuilt_pdf_path,
                )
                visual_fails = _check_rendered_visual(draft)
                report.visual_qa_passed = draft.visual.qa_passed and not visual_fails
                report.visual_qa_issues = list(draft.visual.qa_issues)
                if not visual_fails:
                    draft.status = resolved_ready_status
                    draft.id = db.save_draft(draft, report)
                    if topic.id is not None:
                        db.update_topic_status(topic.id, "selected")
                    return topic, draft, report

                report.passed = False
                report.deterministic_hard_fails.extend(visual_fails)
                report.revision_instructions.extend(visual_fails)

            draft.status = "rejected"
            draft.id = db.save_draft(draft, report)

            if round_idx < max_revision_rounds:
                draft = writer.revise_post(
                    topic=topic,
                    previous_draft=draft,
                    revision_instructions=report.revision_instructions,
                    brief=brief,
                    prebuilt_pdf_path=prebuilt_pdf_path,
                    render_visual=False,
                )

        # Topic exhausted all revision rounds -> mark rejected and auto-fallback to next topic
        if topic.id is not None:
            db.update_topic_status(topic.id, "rejected")

    return None
