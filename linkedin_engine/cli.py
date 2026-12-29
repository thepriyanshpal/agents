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
    load_dotenv(ENGINE_ROOT.parent / ".env", override=False)
    load_dotenv(ENGINE_ROOT / ".env", override=False)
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
        "--slot",
        default="auto",
        choices=["auto", "morning_build", "afternoon_wit", "evening_curiosity"],
        help="Daily content slot: morning_build | afternoon_wit | evening_curiosity | auto",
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

    if args.command == "run-daily":
        adapter = build_adapter(args.adapter)
        llm = OpenAILLMClient()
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
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") in ("published", "skipped_already_published_today", "skipped_weekend_slot") else 1

    if args.command == "smoke-dry-run":
        adapter = build_adapter("dry_run")
        llm = OpenAILLMClient()
        silent_notifier = TelegramNotifier(bot_token="", chat_id="")
        pub_res = run_daily_publish(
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
        )
        sync_res = run_analytics_sync(db=db, adapter=adapter, profile=profile)
        review_res = run_weekly_review(
            db=db,
            adapter=adapter,
            notifier=silent_notifier,
            profile=profile,
            artifacts_dir=args.artifacts,
        )
        print(json.dumps({"publish": pub_res, "analytics": sync_res, "weekly_review": review_res}, indent=2))
        return 0 if pub_res.get("status") == "published" else 1

    if args.command == "sync-analytics":
        adapter = build_adapter(args.adapter)
        res = run_analytics_sync(db=db, adapter=adapter, profile=profile)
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
