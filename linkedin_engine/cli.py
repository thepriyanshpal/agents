"""Command-line entrypoints for local execution and GitHub Actions 24/7 workflows."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import build_adapter
from linkedin_engine.llm import OpenAILLMClient
from linkedin_engine.pipeline import (
    run_analytics_sync,
    run_comment_replies,
    run_daily_publish,
    run_generate_weekly_batch,
    run_publish_approved,
    run_weekly_review,
)
from linkedin_engine.research import DEFAULT_CONFIG_DIR, ResearchScout, load_yaml
from linkedin_engine.ssl_init import init_ssl
from linkedin_engine.telegram_bot import TelegramNotifier

ENGINE_ROOT = Path(__file__).parent
DEFAULT_DB_PATH = ENGINE_ROOT / "data" / "linkedin.db"
DEFAULT_ARTIFACTS_DIR = ENGINE_ROOT / "data" / "artifacts"


def _load_env_and_configs(config_dir: Path) -> tuple[dict, dict]:
    init_ssl()
    if not os.getenv("PYTEST_CURRENT_TEST"):
        # Load engine-local .env first (with utf-8-sig to handle Windows BOM cleanly), then repo root .env
        load_dotenv(ENGINE_ROOT / ".env", override=False, encoding="utf-8-sig")
        load_dotenv(ENGINE_ROOT.parent / ".env", override=False, encoding="utf-8-sig")
    profile = load_yaml(config_dir / "profile.yaml")
    sources = load_yaml(config_dir / "sources.yaml")
    return profile, sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous LinkedIn Growth Engine CLI")
    parser.add_argument(
        "command",
        choices=[
            "scout",
            "run-daily",
            "queue-draft",
            "generate-weekly-batch",
            "list-pending",
            "approve-draft",
            "reject-draft",
            "publish-approved",
            "sync-analytics",
            "reply-comments",
            "weekly-review",
            "smoke-dry-run",
        ],
    )
    parser.add_argument("--db", default=os.getenv("LINKEDIN_DB_PATH", str(DEFAULT_DB_PATH)))
    parser.add_argument("--artifacts", default=os.getenv("LINKEDIN_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR)))
    parser.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR))
    parser.add_argument("--adapter", default=None, help="Override adapter: zernio | direct | dry_run")
    parser.add_argument("--no-web", action="store_true", help="Use local notes corpus only during scout")
    parser.add_argument("--force", action="store_true", help="Bypass slot idempotency & weekend skip guards")
    parser.add_argument("--force-series", action="store_true", help="Force publishing an episode from an active recurring series")
    parser.add_argument(
        "--auto-publish",
        action="store_true",
        help="Force autonomous publish on run-daily (default respects approval.require_human_approval in profile.yaml)",
    )
    parser.add_argument(
        "--require-approval",
        action="store_true",
        help="Override into manual pending_approval queue mode on run-daily",
    )
    parser.add_argument("--count", type=int, default=5, help="Number of drafts for generate-weekly-batch")
    parser.add_argument("--draft-id", type=int, default=None, help="Draft ID for approve-draft / reject-draft")
    parser.add_argument(
        "--slot",
        default="auto",
        choices=[
            "auto",
            "morning_build",
            "afternoon_wit",
            "evening_curiosity",
            "sunday_after_the_tap",
            "morning_personal",
            "afternoon_engineering",
            "evening_business",
            "after_the_tap",
        ],
        help="Daily content slot: morning_build (9 AM personal) | afternoon_wit (1 PM engineering) | evening_curiosity (8 PM business) | sunday_after_the_tap (Sun 5 PM) | auto",
    )
    parser.add_argument(
        "--schedule-exact",
        action="store_true",
        help="Schedule post via Zernio scheduledFor at the slot's exact target IST minute (falls back to immediate publish if already at/past target)",
    )
    args = parser.parse_args(argv)

    config_dir = Path(args.config_dir)
    profile, sources = _load_env_and_configs(config_dir)
    db = Database(args.db)
    notifier = TelegramNotifier()

    if args.command == "scout":
        scout = ResearchScout(sources, config_dir=config_dir)
        res = scout.run(db, include_web=not args.no_web)
        print(json.dumps(res, indent=2))
        return 0

    if args.command in ("run-daily", "queue-draft"):
        adapter = build_adapter(args.adapter)
        llm = OpenAILLMClient()
        if args.command == "queue-draft" or args.require_approval:
            auto_pub: bool | None = False
        elif args.auto_publish:
            auto_pub = True
        else:
            auto_pub = None
        prefer_ai_img = (
            not bool(os.getenv("PYTEST_CURRENT_TEST"))
            and bool(os.getenv("OPENAI_API_KEY", "").strip())
            and os.getenv("ENABLE_AI_IMAGES", "true").strip().lower() not in ("0", "false", "no")
        )
        res = run_daily_publish(
            db=db,
            llm=llm,
            adapter=adapter,
            notifier=notifier,
            profile=profile,
            sources=sources,
            artifacts_dir=args.artifacts,
            config_dir=config_dir,
            include_web_research=not args.no_web,
            force=args.force,
            force_series=args.force_series,
            slot=args.slot,
            auto_publish=auto_pub,
            prefer_ai_editorial_image=prefer_ai_img,
            schedule_exact=args.schedule_exact,
        )
        print(json.dumps(res, indent=2))
        ok_statuses = (
            "published",
            "scheduled",
            "pending_approval",
            "circuit_breaker_rejected",
            "already_handled_today",
            "skipped_already_published_today",
            "skipped_weekend_slot",
            "skipped_non_sunday_slot",
            "skipped_evening_pilot_off_day",
        )
        return 0 if res.get("status") in ok_statuses else 1

    if args.command == "generate-weekly-batch":
        adapter = build_adapter(args.adapter)
        llm = OpenAILLMClient()
        res = run_generate_weekly_batch(
            db=db,
            llm=llm,
            adapter=adapter,
            notifier=notifier,
            profile=profile,
            sources=sources,
            artifacts_dir=args.artifacts,
            config_dir=config_dir,
            count=args.count,
            include_web_research=not args.no_web,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("queued_count", 0) > 0 else 1

    if args.command == "list-pending":
        pending = db.list_drafts_by_status("pending_approval", limit=50)
        items = []
        for d in pending:
            critic = None
            if d.id is not None:
                pair = db.get_draft_with_critic(d.id)
                if pair is not None:
                    critic = pair[1]
            items.append(
                {
                    "draft_id": d.id,
                    "slot": d.slot,
                    "format": d.format,
                    "pillar": d.pillar,
                    "narrative_perspective": d.narrative_perspective,
                    "critic_score_100": critic.score_100 if critic else d.self_score_100,
                    "fact_score": critic.fact_check.score if critic else None,
                    "drop_off_sentence": critic.editorial_check.drop_off_sentence if critic else "",
                    "claims_to_verify": d.claims_to_verify,
                    "hook": d.hook,
                    "visual_path": d.visual.file_path,
                    "created_at": d.created_at,
                }
            )
        print(json.dumps({"pending_count": len(items), "drafts": items}, indent=2))
        return 0

    if args.command in ("approve-draft", "reject-draft"):
        if args.draft_id is None:
            print(json.dumps({"status": "error", "detail": "--draft-id is required"}))
            return 2
        target_status = "approved" if args.command == "approve-draft" else "rejected"
        updated = db.set_draft_status(args.draft_id, target_status)
        if not updated:
            print(json.dumps({"status": "not_found", "draft_id": args.draft_id}))
            return 1
        print(json.dumps({"status": target_status, "draft_id": args.draft_id}, indent=2))
        return 0

    if args.command == "publish-approved":
        adapter = build_adapter(args.adapter)
        res = run_publish_approved(
            db=db,
            adapter=adapter,
            notifier=notifier,
            profile=profile,
            slot=args.slot,
            force=args.force,
            schedule_exact=args.schedule_exact,
        )
        print(json.dumps(res, indent=2))
        ok_statuses = (
            "published",
            "scheduled",
            "no_approved_draft_ready",
            "already_handled_today",
            "skipped_already_published_today",
            "skipped_weekend_slot",
            "skipped_non_sunday_slot",
            "skipped_evening_pilot_off_day",
        )
        return 0 if res.get("status") in ok_statuses else 1

    if args.command == "smoke-dry-run":
        adapter = build_adapter("dry_run")
        llm = OpenAILLMClient()
        silent_notifier = TelegramNotifier(bot_token="", chat_id="")
        queued_res = run_daily_publish(
            db=db,
            llm=llm,
            adapter=adapter,
            notifier=silent_notifier,
            profile=profile,
            sources=sources,
            artifacts_dir=args.artifacts,
            config_dir=config_dir,
            include_web_research=not args.no_web,
            force=True,
            force_series=args.force_series,
            slot=args.slot,
            auto_publish=False,
        )
        if queued_res.get("status") == "pending_approval" and queued_res.get("draft_id") is not None:
            db.set_draft_status(int(queued_res["draft_id"]), "approved")
            pub_res = run_publish_approved(
                db=db,
                adapter=adapter,
                notifier=silent_notifier,
                profile=profile,
                slot=args.slot,
                force=True,
            )
        else:
            pub_res = queued_res

        sync_res = run_analytics_sync(db=db, adapter=adapter, profile=profile)
        review_res = run_weekly_review(
            db=db,
            adapter=adapter,
            notifier=silent_notifier,
            profile=profile,
            artifacts_dir=args.artifacts,
        )
        print(
            json.dumps(
                {
                    "queued": queued_res,
                    "publish": pub_res,
                    "analytics": sync_res,
                    "weekly_review": review_res,
                },
                indent=2,
            )
        )
        return 0 if pub_res.get("status") == "published" else 1

    if args.command == "sync-analytics":
        adapter = build_adapter(args.adapter)
        res = run_analytics_sync(db=db, adapter=adapter, profile=profile, config_dir=config_dir)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "reply-comments":
        adapter = build_adapter(args.adapter)
        llm = OpenAILLMClient()
        res = run_comment_replies(db=db, llm=llm, adapter=adapter)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "weekly-review":
        adapter = build_adapter(args.adapter)
        llm: OpenAILLMClient | None = None
        try:
            llm = OpenAILLMClient()
        except ValueError:
            llm = None
        res = run_weekly_review(
            db=db,
            adapter=adapter,
            notifier=notifier,
            profile=profile,
            llm=llm,
            sources=sources,
            config_dir=config_dir,
            include_web_trends=not args.no_web,
            artifacts_dir=args.artifacts,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
