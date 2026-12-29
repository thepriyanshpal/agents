"""Tests for the 2027 Editorial Plan (Priyansh_LinkedIn_2027.pdf & After_the_Tap_01.pdf)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from linkedin_engine.critic import MultiStageCritic, run_deterministic_checks
from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import DryRunAdapter
from linkedin_engine.models import DraftContent, MetricSnapshot, PublishedPost, Series, TopicCandidate
from linkedin_engine.optimizer import evaluate_evening_pilot
from linkedin_engine.pipeline import (
    IST_TZ,
    load_editorial_plan,
    plan_after_the_tap_episode,
    resolve_daily_slot,
    run_analytics_sync,
    run_daily_publish,
    run_weekly_review,
    should_skip_evening_pilot,
)
from linkedin_engine.telegram_bot import TelegramNotifier
from linkedin_engine.tests.conftest import ScriptedLLM, valid_carousel_draft_payload
from linkedin_engine.visuals import load_prebuilt_pdf_artifact
from linkedin_engine.writer import ContentWriter


class _Editorial2027LLM(ScriptedLLM):
    def __init__(self) -> None:
        super().__init__()
        self.writer_prompts: list[str] = []
        self._n = 0

    def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
        if role.startswith("writer"):
            self.writer_prompts.append(user_prompt)
            self._n += 1
            n = self._n
            if "Slot: sunday_after_the_tap" in user_prompt:
                payload = valid_carousel_draft_payload()
                if n == 1:
                    payload["hook"] = "Recharge successful — so why is the phone still offline?\nPayment and activation are two separate steps."
                else:
                    payload["hook"] = "You tapped Pay once — why did two identical charges hit your bank?\nTimeout retries without idempotency double-spend."
                payload["caption"] = (
                    f"{payload['hook']}\n\n"
                    "When a prepaid recharge takes your money but data stays dead, the payment gateway and the "
                    "telecom activation service drifted out of sync. In this fictional Order R17 walk-through, "
                    "we separate payment from activation, handle ambiguous timeouts with one idempotency key, "
                    "and update the UI copy so it stops lying to the user.\n\n"
                    "What should 'successful' mean here: payment received, pack activated, or the first time data actually works?"
                )
                payload["narrative_perspective"] = "technical_breakdown"
                return payload
            if "Slot: evening_curiosity" in user_prompt:
                return {
                    "hook": f"Would you ship decision #{n} if the customer still pays for a broken retry?",
                    "caption": (
                        f"Would you ship decision #{n} if the customer still pays for a broken retry?\n\n"
                        "Customer: mobile prepaid users on flaky connections. Cost of being wrong: double charges "
                        "and angry support queues. My call: block auto-retry until an idempotency key exists. "
                        "What would change my mind: a clean rollback guarantee under two seconds. Would you ship it?"
                    ),
                    "hashtags": ["#ProductEngineering", "#SystemDesign", "#SoftwareEngineering"],
                    "narrative_perspective": "industry_observation",
                    "wit_card": {
                        "kicker": "WOULD YOU SHIP IT?",
                        "headline": "Ship Fast vs. Safe Retries",
                        "left_label": "SHIP NOW",
                        "left_body": "Faster checkout, but flaky networks risk double charges.",
                        "right_label": "GUARD FIRST",
                        "right_body": "Add one idempotency key and honest status copy first.",
                        "takeaway": "Name the customer and cost of being wrong before shipping.",
                    },
                    "sources_used": ["2027 Editorial Plan"],
                }
            if "Slot: afternoon_wit" in user_prompt:
                if "TARGET FORMAT: pdf_carousel" in user_prompt:
                    payload = valid_carousel_draft_payload()
                    payload["hook"] = f"Puzzle #{n}: a worker sends the email and crashes before committing its checkpoint.\nWhat happens on restart?"
                    payload["caption"] = (
                        f"{payload['hook']}\n\n"
                        "Without an outbox record or idempotency key, restarting the worker replays the same email "
                        "twice. In a tiny local toy trace with two runs against one SQLite table, writing the "
                        "dedup key inside the same transaction stops duplicate sends cleanly.\n\n"
                        "How would you test crash recovery before shipping this worker?"
                    )
                    payload["narrative_perspective"] = "hypothetical_scenario"
                    return payload
                return {
                    "hook": f"Puzzle #{n}: a worker sends the email and crashes before saving progress.\nWhat happens on restart?",
                    "caption": (
                        f"Puzzle #{n}: a worker sends the email and crashes before saving progress.\n"
                        "What happens on restart?\n\n"
                        "In a tiny toy worker loop, sending the email before updating the checkpoint row leaves "
                        "an ambiguous gap whenever the container restarts mid-flight. A before-and-after trace "
                        "with an idempotent outbox key makes replay behavior easy to verify locally.\n\n"
                        "Which single invariant would you check first in this trace?"
                    ),
                    "hashtags": ["#BackendEngineering", "#SystemDesign", "#SoftwareEngineering"],
                    "narrative_perspective": "hypothetical_scenario",
                    "diagram": {
                        "title": f"Worker Crash Replay Trace #{n}",
                        "subtitle": "Before vs after adding an outbox idempotency key",
                        "layout": "flow",
                        "nodes": [
                            {"title": "1. Send Email", "subtitle": "External side effect succeeds", "highlight": False},
                            {"title": "2. Crash", "subtitle": "Process dies before DB commit", "highlight": True},
                            {"title": "3. Restart", "subtitle": "Outbox key skips duplicate send", "highlight": False},
                        ],
                        "footer_takeaway": "Trace side effects and checkpoints separately.",
                    },
                    "sources_used": ["2027 Editorial Plan"],
                }
            return {
                "hook": f"Launch Day #{n}: the five-minute habit that saves an entire on-call shift.\nWrite down what confused you first.",
                "caption": (
                    f"Launch Day #{n}: the five-minute habit that saves an entire on-call shift.\n"
                    "Write down what confused you first.\n\n"
                    "When you start out in production support, it feels safer to stay quiet than ask a naive question "
                    "in a noisy incident channel. Asking one concrete question with the exact log line you checked "
                    "turns confusion into a reusable runbook for the next junior engineer.\n\n"
                    "On your next shift, write down one question you almost skipped and test the answer yourself."
                ),
                "hashtags": ["#SoftwareEngineering", "#ProductionSupport", "#CareerGrowth"],
                "narrative_perspective": "learning_journey",
                "diagram": {
                    "title": "On-Call to Builder Loop",
                    "subtitle": "Turn incident questions into small experiments",
                    "layout": "flow",
                    "nodes": [
                        {"title": "1. Notice", "subtitle": "Catch one confusing alert", "highlight": False},
                        {"title": "2. Reproduce", "subtitle": "Build a tiny local test", "highlight": True},
                        {"title": "3. Share", "subtitle": "Document for the next shift", "highlight": False},
                    ],
                    "footer_takeaway": "Small experiments compound faster than passive reading.",
                },
                "sources_used": ["2027 Editorial Plan"],
            }
        return {
            "score": 9.3,
            "score_100": 89,
            "rubric_breakdown": {
                "hook_curiosity": 18,
                "storytelling_emotional_depth": 18,
                "technical_accuracy_depth": 18,
                "originality_authenticity": 13,
                "clarity_readability": 9,
                "business_practical_insight": 8,
                "memorability": 5,
            },
            "unsupported_claims": [],
            "fabricated_personal_claims": [],
            "hard_fail": False,
            "rationale": "Grounded, specific, authentic.",
            "fix_instructions": [],
        }


def test_editorial_2027_yaml_completeness_and_prebuilt_ep01_pdf(config_dir: Path):
    plan = load_editorial_plan(config_dir)
    assert plan, "editorial_2027.yaml must load"

    # 21 curated Launch Week prompts (7 days x 3 slots)
    lw = plan["launch_week_prompts"]
    assert len(lw) == 7
    total_prompts = sum(
        1 for day in lw.values() for slot in ("morning_build", "afternoon_wit", "evening_curiosity") if slot in day
    )
    assert total_prompts == 21

    # 52 Sunday After the Tap episodes (Jan 3 -> Dec 26, 2027) with 12 monthly demos
    episodes = plan["after_the_tap_episodes"]
    assert len(episodes) == 52
    assert [int(ep["episode"]) for ep in episodes] == list(range(1, 53))
    assert episodes[0]["date_ist"] == "2027-01-03"
    assert episodes[-1]["date_ist"] == "2027-12-26"
    assert sum(1 for ep in episodes if ep.get("monthly_demo")) == 12

    # Episode 01 prebuilt PDF exists and passes QA (6 slides)
    ep1_pdf = (config_dir.parent / episodes[0]["prebuilt_pdf"]).resolve()
    assert ep1_pdf.exists()
    visual = load_prebuilt_pdf_artifact(ep1_pdf)
    assert visual.qa_passed is True
    assert visual.artifact_type == "pdf"
    assert visual.page_count == 6


def test_resolve_daily_slot_sunday_window_and_aliases():
    assert resolve_daily_slot("morning_personal") == "morning_build"
    assert resolve_daily_slot("afternoon_engineering") == "afternoon_wit"
    assert resolve_daily_slot("evening_business") == "evening_curiosity"
    assert resolve_daily_slot("after_the_tap") == "sunday_after_the_tap"
    # Sunday 16:30 IST = 11:00 UTC -> sunday_after_the_tap
    sun_afternoon_utc = datetime(2027, 1, 3, 11, 0, tzinfo=timezone.utc)
    assert resolve_daily_slot("auto", now_utc=sun_afternoon_utc) == "sunday_after_the_tap"
    # Monday 16:30 IST = 11:00 UTC -> afternoon_wit
    mon_afternoon_utc = datetime(2027, 1, 4, 11, 0, tzinfo=timezone.utc)
    assert resolve_daily_slot("auto", now_utc=mon_afternoon_utc) == "afternoon_wit"


def test_sunday_after_the_tap_uses_prebuilt_ep01_pdf_and_generates_ep02(
    tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path
):
    llm = _Editorial2027LLM()
    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")

    # Non-Sunday skips cleanly
    sat_utc = datetime(2027, 1, 2, 11, 0, tzinfo=timezone.utc)
    skip_res = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "tap_art",
        config_dir=config_dir, include_web_research=False, slot="sunday_after_the_tap",
        now_utc=sat_utc, auto_publish=True,
    )
    assert skip_res["status"] == "skipped_non_sunday_slot"

    # Sunday Jan 3, 2027 -> Episode 01 attaches prebuilt After_the_Tap_01.pdf
    sun_ep1_utc = datetime(2027, 1, 3, 10, 30, tzinfo=timezone.utc)
    ep1_res = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "tap_art",
        config_dir=config_dir, include_web_research=False, slot="sunday_after_the_tap",
        now_utc=sun_ep1_utc, auto_publish=True,
    )
    assert ep1_res["status"] == "published"
    assert ep1_res["content_tag"] == "after_the_tap"
    assert ep1_res["series"]["slug"] == "after-the-tap"
    assert ep1_res["series"]["episode"] == 1
    assert Path(ep1_res["visual_path"]).name == "After_the_Tap_01.pdf"

    # Sunday Jan 10, 2027 -> Episode 02 generates a fresh 6-slide PDF carousel
    sun_ep2_utc = datetime(2027, 1, 10, 10, 30, tzinfo=timezone.utc)
    ep2_res = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "tap_art",
        config_dir=config_dir, include_web_research=False, slot="sunday_after_the_tap",
        now_utc=sun_ep2_utc, auto_publish=True,
    )
    assert ep2_res["status"] == "published"
    assert ep2_res["content_tag"] == "after_the_tap"
    assert ep2_res["series"]["episode"] == 2
    assert Path(ep2_res["visual_path"]).exists()
    assert Path(ep2_res["visual_path"]).name != "After_the_Tap_01.pdf"


def test_four_week_evening_pilot_alternates_odd_and_even_weeks(
    tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path
):
    plan = load_editorial_plan(config_dir)
    # Week 1 starts Mon 2027-01-11: Mon/Wed/Fri/Sun ON, Tue/Thu/Sat OFF
    w1_mon = datetime(2027, 1, 11, 19, 0, tzinfo=IST_TZ)
    for offset, expect_skip in [(0, False), (1, True), (2, False), (3, True), (4, False), (5, True), (6, False)]:
        skipped, _ = should_skip_evening_pilot("evening_curiosity", plan, w1_mon + timedelta(days=offset))
        assert skipped is expect_skip

    # Week 2 starts Mon 2027-01-18: Tue/Thu/Sat ON, Mon/Wed/Fri/Sun OFF
    w2_mon = datetime(2027, 1, 18, 19, 0, tzinfo=IST_TZ)
    for offset, expect_skip in [(0, True), (1, False), (2, True), (3, False), (4, True), (5, False), (6, True)]:
        skipped, _ = should_skip_evening_pilot("evening_curiosity", plan, w2_mon + timedelta(days=offset))
        assert skipped is expect_skip

    # Week 5 (2027-02-08 onwards): pilot complete -> never skipped
    w5_tue = datetime(2027, 2, 9, 19, 0, tzinfo=IST_TZ)
    assert should_skip_evening_pilot("evening_curiosity", plan, w5_tue)[0] is False

    # End-to-end pipeline enforcement: Tue 2027-01-12 skips unless --force is passed
    llm = _Editorial2027LLM()
    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")
    tue_w1_utc = datetime(2027, 1, 12, 13, 30, tzinfo=timezone.utc)
    res_skip = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "pilot_art",
        config_dir=config_dir, include_web_research=False, slot="evening_curiosity",
        now_utc=tue_w1_utc, auto_publish=True,
    )
    assert res_skip["status"] == "skipped_evening_pilot_off_day"

    res_forced = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "pilot_art",
        config_dir=config_dir, include_web_research=False, slot="evening_curiosity",
        now_utc=tue_w1_utc, auto_publish=True, force=True,
    )
    assert res_forced["status"] == "published"


def test_launch_week_routes_curated_prompts(
    tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path
):
    llm = _Editorial2027LLM()
    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")

    # Fri Jan 1, 2027 morning_build -> Day 1 Launch Week personal story prompt
    jan1_morning_utc = datetime(2027, 1, 1, 3, 0, tzinfo=timezone.utc)
    res = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "lw_art",
        config_dir=config_dir, include_web_research=False, slot="morning_build",
        now_utc=jan1_morning_utc, auto_publish=True,
    )
    assert res["status"] == "published"
    assert res["content_tag"] == "launch_week"
    assert "mysql" in res["topic_title"].lower() or "food app" in res["topic_title"].lower()
    assert any("2027 LAUNCH WEEK CURATED PROMPT" in p for p in llm.writer_prompts)


def test_weekly_after_the_tap_uses_episode_wording_and_rejects_day_x_of_52(profile_cfg, tmp_path: Path):
    weekly_series = Series(
        id=1,
        slug="after-the-tap",
        title="After the Tap",
        premise="A 6-slide Sunday system design LinkedIn document every Sunday at 5 PM IST.",
        total_episodes=52,
        current_episode=0,
        pillar="production_automation_reality",
        default_format="pdf_carousel",
    )
    daily_series = Series(
        id=2,
        slug="30-days-agentic-rag-architectures",
        title="30 Days of Agentic & RAG Architectures",
        premise="One saveable architecture blueprint per episode.",
        total_episodes=30,
        current_episode=0,
        pillar="experiments_and_blueprints",
        default_format="diagram_image",
    )
    assert weekly_series.is_weekly_series() is True
    assert weekly_series.episode_label(1) == "Episode 1/52"
    assert daily_series.is_weekly_series() is False
    assert daily_series.episode_label(1) == "Day 1/30"

    writer = ContentWriter(llm=ScriptedLLM(), profile=profile_cfg, artifacts_dir=tmp_path)
    s_block = writer._series_block(weekly_series, 1, slot="sunday_after_the_tap")
    assert "Episode 1/52" in s_block
    assert "NEVER write 'Day 1/52'" in s_block

    # Critic deterministically hard-fails 'Day 1/52' on sunday_after_the_tap / after_the_tap
    ep1_pdf = (Path(__file__).resolve().parent.parent / "assets" / "after_the_tap" / "After_the_Tap_01.pdf").resolve()
    valid_visual = load_prebuilt_pdf_artifact(ep1_pdf)
    bad_day_draft = DraftContent(
        topic_id=1,
        pillar="production_automation_reality",
        format="pdf_carousel",
        hook_archetype="failure_mode",
        slot="sunday_after_the_tap",
        content_tag="after_the_tap",
        series_id=1,
        episode_number=1,
        series_title="After the Tap",
        series_badge="EPISODE 01 / 52",
        hook="Your phone says recharge successful.\nYour map still won't load. Would you pay again?",
        caption=(
            "Your phone says recharge successful.\n"
            "Your map still won't load. Would you pay again?\n\n"
            "Day 1/52 of After the Tap.\n\n"
            "In this hypothetical system design using fictional Order R17, payment and activation run as two separate "
            "steps. Retry the same order ID with idempotency so a lost reply never double-applies the pack.\n\n"
            "What should successful mean here?"
        ),
        visual=valid_visual,
    )
    bad_fails = run_deterministic_checks(bad_day_draft, profile_cfg)
    assert any("episode x/52" in f.lower() and "day x/52" in f.lower() for f in bad_fails)

    good_ep_draft = bad_day_draft.model_copy(
        update={"caption": bad_day_draft.caption.replace("Day 1/52", "Episode 1/52")}
    )
    assert run_deterministic_checks(good_ep_draft, profile_cfg) == []

    # Revise prompt also preserves the weekly Episode X/52 rule
    revise_prompts: list[str] = []

    class _CaptureReviseLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            revise_prompts.append(user_prompt)
            p = valid_carousel_draft_payload()
            p["hook"] = good_ep_draft.hook
            p["caption"] = good_ep_draft.caption
            return p

    rev_writer = ContentWriter(llm=_CaptureReviseLLM(), profile=profile_cfg, artifacts_dir=tmp_path)
    topic = TopicCandidate(
        id=1,
        source_type="after_the_tap",
        source_name="After the Tap Ep 01",
        title="Recharge successful. So why am I still offline?",
        raw_content="Fictional Order R17 idempotency.",
        pillar="production_automation_reality",
    )
    rev_writer.revise_post(
        topic=topic,
        previous_draft=bad_day_draft,
        revision_instructions=["Use Episode 1/52 instead of Day 1/52."],
        prebuilt_pdf_path=ep1_pdf,
    )
    assert any("Episode 1/52" in p and "NEVER 'Day 1/52'" in p for p in revise_prompts)


def test_all_52_after_the_tap_episodes_and_12_last_sunday_monthly_demos_route_cleanly(
    tmp_db: Database, profile_cfg, config_dir: Path
):
    plan = load_editorial_plan(config_dir)
    episodes = plan["after_the_tap_episodes"]
    assert len(episodes) == 52

    prev_date = None
    demo_months: list[int] = []
    for idx, ep in enumerate(episodes, start=1):
        assert int(ep["episode"]) == idx
        d = datetime.strptime(str(ep["date_ist"]), "%Y-%m-%d").date()
        assert d.weekday() == 6, f"Episode {idx} ({ep['date_ist']}) must be a Sunday"
        if prev_date is not None:
            assert (d - prev_date).days == 7, f"Episode {idx} must be 7 days after previous Sunday"
        prev_date = d

        is_last_sunday_of_month = (d + timedelta(days=7)).month != d.month
        assert bool(ep.get("monthly_demo")) is is_last_sunday_of_month, (
            f"Episode {idx} ({ep['date_ist']}) monthly_demo={ep.get('monthly_demo')} mismatch with last-Sunday rule"
        )
        if ep.get("monthly_demo"):
            demo_months.append(d.month)

    assert demo_months == list(range(1, 13))

    # Spot-check routing for Ep 01 (prebuilt PDF) and Ep 05 (Jan 31 Monthly Working Demo)
    ep1_res = plan_after_the_tap_episode(
        db=tmp_db, profile=profile_cfg, editorial_plan=plan, config_dir=config_dir, date_ist="2027-01-03"
    )
    assert ep1_res is not None
    t1, s1, n1, pdf1, _ = ep1_res
    assert n1 == 1 and s1 is not None and s1.slug == "after-the-tap"
    assert pdf1 is not None and pdf1.name == "After_the_Tap_01.pdf"
    assert "Label hypothetical designs" in t1.raw_content

    ep5_res = plan_after_the_tap_episode(
        db=tmp_db, profile=profile_cfg, editorial_plan=plan, config_dir=config_dir, date_ist="2027-01-31"
    )
    assert ep5_res is not None
    t5, _, n5, pdf5, meta5 = ep5_res
    assert n5 == 5 and pdf5 is None and meta5.get("monthly_demo") is True
    assert "Monthly Working Demo Edition: YES" in t5.raw_content


def test_year_round_slot_bible_enforcement_in_writer_and_critic(
    tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path
):
    captured: list[tuple[str, str]] = []

    class _BibleCaptureLLM(_Editorial2027LLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            captured.append((role, user_prompt))
            return super().chat_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=model,
                temperature=temperature,
                role=role,
            )

    llm = _BibleCaptureLLM()
    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")

    # Dec 30, 2026 (pre-Launch-Week year-round day) — morning_build, afternoon_wit, evening_curiosity
    dec30_morning = datetime(2026, 12, 30, 3, 0, tzinfo=timezone.utc)
    r_morn = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "yr_art",
        config_dir=config_dir, include_web_research=False, slot="morning_build",
        now_utc=dec30_morning, auto_publish=True,
    )
    assert r_morn["status"] == "published"
    assert r_morn["content_tag"] != "launch_week"
    morn_writer_prompt = next(p for role, p in captured if role == "writer_draft")
    morn_critic_prompt = next(p for role, p in captured if role == "critic_editorial")
    assert "6.64x" in morn_writer_prompt
    assert "story_bank" in morn_writer_prompt.lower() or "public-safe story anchors" in morn_writer_prompt.lower()
    assert "next shift" in morn_writer_prompt.lower()
    assert "6.64x" in morn_critic_prompt and "next-shift action" in morn_critic_prompt.lower()

    captured.clear()
    # Jan 9, 2027 (Saturday post-Launch-Week) — afternoon_wit runs standalone (no weekday series on Sat)
    jan9_sat = datetime(2027, 1, 9, 7, 0, tzinfo=timezone.utc)
    r_aft = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "yr_art",
        config_dir=config_dir, include_web_research=False, slot="afternoon_wit",
        now_utc=jan9_sat, auto_publish=True,
    )
    assert r_aft["status"] == "published"
    assert "series" not in r_aft, "Weekend afternoon_wit should stay standalone (series_weekdays_only=true)"
    aft_writer_prompt = next(p for role, p in captured if role == "writer_draft")
    aft_critic_prompt = next(p for role, p in captured if role == "critic_editorial")
    assert "ONE concrete moving part" in aft_writer_prompt
    assert "before-and-after trace" in aft_writer_prompt.lower()
    assert "ONE concrete moving part" in aft_critic_prompt

    captured.clear()
    # Jan 9, 2027 evening_curiosity (post-Launch-Week, pre-pilot) — enforces 4 mandatory elements + brevity
    jan9_eve = datetime(2027, 1, 9, 14, 0, tzinfo=timezone.utc)
    r_eve = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "yr_art",
        config_dir=config_dir, include_web_research=False, slot="evening_curiosity",
        now_utc=jan9_eve, auto_publish=True,
    )
    assert r_eve["status"] == "published"
    eve_writer_prompt = next(p for role, p in captured if role == "writer_draft")
    eve_critic_prompt = next(p for role, p in captured if role == "critic_editorial")
    for required_phrase in ("customer", "cost of being wrong", "reason for", "single comment"):
        assert required_phrase in eve_writer_prompt.lower()
        assert required_phrase in eve_critic_prompt.lower()
    assert "change your mind" in eve_writer_prompt.lower()
    assert "evidence that could change" in eve_critic_prompt.lower()

    # Deterministic brevity guard rejects rambling >220-word evening posts
    bloated_evening = DraftContent(
        topic_id=1,
        pillar="experiments_and_blueprints",
        format="text",
        hook_archetype="counter_intuitive",
        slot="evening_curiosity",
        hook="Would you ship an automated refund bot before verifying ledger rollbacks?",
        caption=(
            "Would you ship an automated refund bot before verifying ledger rollbacks?\n\n"
            + ("word " * 230)
        ),
    )
    eve_fails = run_deterministic_checks(bloated_evening, profile_cfg)
    assert any("single comment" in f.lower() or "too long" in f.lower() for f in eve_fails)


def test_evening_pilot_7d_metric_freeze_and_weekly_review_comparison(
    tmp_db: Database, profile_cfg, config_dir: Path, tmp_path: Path
):
    plan = load_editorial_plan(config_dir)

    def _seed_pilot_post(
        idx: int,
        *,
        slot: str,
        published_ist_iso: str,
        impressions: int,
        comments: int,
        followers: int,
        freeze_now: bool = True,
    ) -> int:
        tid = tmp_db.insert_topic(
            TopicCandidate(
                source_type="editorial_plan",
                source_name="Pilot Test",
                title=f"Pilot Post {idx} ({slot})",
                raw_content=f"Pilot test content {idx}.",
                pillar="production_automation_reality",
                curiosity_score=85.0,
                dedup_hash=f"pilot-eval-{idx}",
                status="used",
            )
        )
        assert tid is not None
        did = tmp_db.save_draft(
            DraftContent(
                topic_id=tid,
                pillar="production_automation_reality",
                format="text",
                hook_archetype="failure_mode",
                slot=slot,  # type: ignore[arg-type]
                hook=f"Pilot Hook {idx}",
                caption=f"Pilot Hook {idx}\n\nPilot body {idx}.",
                status="published",
            )
        )
        pid = tmp_db.save_post(
            PublishedPost(
                draft_id=did,
                topic_id=tid,
                adapter="dry_run",
                external_post_id=f"ext-p-{idx}",
                linkedin_urn=f"urn:li:share:pilot-{idx}",
                pillar="production_automation_reality",
                format="text",
                hook_archetype="failure_mode",
                publish_window="morning_personal",
                slot=slot,  # type: ignore[arg-type]
                word_count=120,
                caption_preview=f"Pilot Hook {idx}",
                published_at=published_ist_iso,
            )
        )
        if freeze_now:
            pub_dt = datetime.fromisoformat(published_ist_iso).astimezone(timezone.utc)
            tmp_db.save_metric_snapshot(
                MetricSnapshot(
                    post_id=pid,
                    checkpoint="day_7_frozen",
                    impressions=impressions,
                    comments=comments,
                    saves=max(5, comments * 2),
                    followers_gained=followers,
                    profile_views=followers * 4,
                    captured_at=(pub_dt + timedelta(days=7, hours=1)).isoformat(),
                )
            )
        return pid

    # Week 1 Mon 2027-01-11 = 3_posts_day (anchors hold up + evening adds followers/comments)
    _seed_pilot_post(1, slot="morning_build", published_ist_iso="2027-01-11T09:00:00+05:30", impressions=2200, comments=18, followers=12)
    _seed_pilot_post(2, slot="afternoon_wit", published_ist_iso="2027-01-11T13:00:00+05:30", impressions=1900, comments=14, followers=9)
    _seed_pilot_post(3, slot="evening_curiosity", published_ist_iso="2027-01-11T20:00:00+05:30", impressions=1500, comments=16, followers=8)

    # Week 1 Tue 2027-01-12 = 2_posts_day
    _seed_pilot_post(4, slot="morning_build", published_ist_iso="2027-01-12T09:00:00+05:30", impressions=2100, comments=15, followers=10)
    _seed_pilot_post(5, slot="afternoon_wit", published_ist_iso="2027-01-12T13:00:00+05:30", impressions=1850, comments=12, followers=7)

    # Week 2 Mon 2027-01-18 = 2_posts_day (matching Monday!)
    _seed_pilot_post(6, slot="morning_build", published_ist_iso="2027-01-18T09:00:00+05:30", impressions=2150, comments=16, followers=10)
    _seed_pilot_post(7, slot="afternoon_wit", published_ist_iso="2027-01-18T13:00:00+05:30", impressions=1800, comments=11, followers=8)

    # Week 2 Tue 2027-01-19 = 3_posts_day (matching Tuesday!) — leave post #10 un-frozen to verify analytics sync freezes at >=7d
    _seed_pilot_post(8, slot="morning_build", published_ist_iso="2027-01-19T09:00:00+05:30", impressions=2300, comments=19, followers=13)
    _seed_pilot_post(9, slot="afternoon_wit", published_ist_iso="2027-01-19T13:00:00+05:30", impressions=2000, comments=15, followers=10)
    p10_id = _seed_pilot_post(
        10, slot="evening_curiosity", published_ist_iso="2027-01-19T20:00:00+05:30",
        impressions=1400, comments=15, followers=7, freeze_now=False,
    )

    # Syncing on 2027-01-27 (>= 7 days after 2027-01-19) freezes p10 with checkpoint='day_7_frozen'
    class _PilotMetricsAdapter(DryRunAdapter):
        def get_post_metrics(self, post: PublishedPost) -> MetricSnapshot | None:
            return MetricSnapshot(
                post_id=int(post.id or 0),
                impressions=1450,
                comments=15,
                saves=30,
                followers_gained=7,
                profile_views=28,
            )

    # Note: use since_days=3650 so 2027 synthetic dates are included regardless of system clock
    sync_res = run_analytics_sync(
        db=tmp_db,
        adapter=_PilotMetricsAdapter(),
        profile=profile_cfg,
        since_days=3650,
        config_dir=config_dir,
        now_utc=datetime(2027, 1, 27, 4, 0, tzinfo=timezone.utc),
    )
    assert sync_res["frozen_7d_posts"] >= 1
    assert tmp_db.has_metric_checkpoint(p10_id, "day_7_frozen") is True

    # Evaluate pilot comparison directly
    report = evaluate_evening_pilot(tmp_db, plan, now_utc=datetime(2027, 1, 27, 13, 0, tzinfo=timezone.utc))
    assert report["enabled"] is True
    assert report["phase"] == "active_week_3"
    assert report["frozen_posts_count"] == 10
    assert report["pending_freeze_posts_count"] == 0
    assert report["two_posts_day"]["days_with_frozen_data"] == 2
    assert report["three_posts_day"]["days_with_frozen_data"] == 2
    assert report["three_posts_day"]["median_daily_impressions"] > report["two_posts_day"]["median_daily_impressions"]
    assert report["three_posts_day"]["median_daily_followers"] > report["two_posts_day"]["median_daily_followers"]
    assert report["anchor_retention_ratio"] is not None and report["anchor_retention_ratio"] >= 0.95
    assert "Mon" in report["matching_weekdays"] and "Tue" in report["matching_weekdays"]
    assert report["recommendation"] == "keep_3_posts_day"

    # Weekly review surfaces pilot report in summary, strategist prompt, and <=700 char Telegram digest
    strategist_prompts: list[str] = []

    class _PilotStrategistLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            strategist_prompts.append(user_prompt)
            return {
                "summary": "3-post/day pilot days outperformed 2-post/day on matching weekdays without hurting anchors.",
                "double_down": ["Keep the 8 PM 'Would you ship it?' slot on high-signal product debates."],
                "stop_doing": ["Long evening intros."],
                "comment_insights": ["Founders debated idempotency tradeoffs directly in replies."],
                "comment_driven_topics": [],
                "slot_adjustments": {
                    "morning_build": "Keep people-first openings tight.",
                    "afternoon_wit": "Lead with one verifiable trace.",
                    "evening_curiosity": "Keep under 160 words.",
                    "sunday_after_the_tap": "Use Episode X/52 wording.",
                },
            }

    review_res = run_weekly_review(
        db=tmp_db,
        adapter=DryRunAdapter(),
        notifier=TelegramNotifier(bot_token="", chat_id=""),
        profile=profile_cfg,
        llm=_PilotStrategistLLM(),
        config_dir=config_dir,
        include_web_trends=False,
        artifacts_dir=tmp_path / "pilot_review_art",
        now_utc=datetime(2027, 1, 27, 13, 10, tzinfo=timezone.utc),
    )
    assert review_res["evening_pilot"]["recommendation"] == "keep_3_posts_day"
    assert any("4-WEEK EVENING A/B PILOT" in p and "keep_3_posts_day" in p for p in strategist_prompts)
    assert "Pilot (7d-frozen):" in review_res["digest"]
    assert len(review_res["digest"]) <= 700
