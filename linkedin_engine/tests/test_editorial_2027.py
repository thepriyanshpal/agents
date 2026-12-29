"""Tests for the 2027 Editorial Plan (Priyansh_LinkedIn_2027.pdf & After_the_Tap_01.pdf)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import DryRunAdapter
from linkedin_engine.pipeline import (
    IST_TZ,
    load_editorial_plan,
    resolve_daily_slot,
    run_daily_publish,
    should_skip_evening_pilot,
)
from linkedin_engine.telegram_bot import TelegramNotifier
from linkedin_engine.tests.conftest import ScriptedLLM, valid_carousel_draft_payload
from linkedin_engine.visuals import load_prebuilt_pdf_artifact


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
