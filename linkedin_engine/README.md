# Autonomous LinkedIn Content & Growth Engine

100% autonomous, `$0/month` GitHub Actions LinkedIn growth engine for **Priyansh Pal**:
- **Curiosity-driven research**: arXiv (`cs.CL`, `cs.AI`), Hugging Face / Simon Willison / Lil'Log / Meta Eng RSS, Hacker News Algolia, DuckDuckGo, and the 57-topic local AI corpus (`notes/ai_engineer_notes_content.py`).
- **Multi-format creation**: Text posts, `1080×1350` PNG architecture diagrams, and `6–10` slide swipeable `1080×1350` PDF carousels (`/rest/documents`).
- **Fail-closed 3-stage quality gate**: Deterministic anti-slop & visual QA + independent Factuality, Voice/Genuineness, and Virality/Craft critics (≥ `8.5/10` on every axis, up to 3 revisions, automatic fallback across 3 topics, circuit breaker if none pass).
- **Safe official API publishing & analytics**: Primary **Zernio** vetted partner bridge (publishing + personal post/follower analytics), Direct LinkedIn `/rest/posts` fallback, and `DryRunAdapter` for testing. Zero scraping or outbound auto-liking/commenting/DMs.
- **Compounding iteration**: 70/30 bandit optimizer weighted by follower conversion, automatic "Part 2" sequel queuing on `>=3x` median breakout posts, capability-gated own-post comment replies, and Sunday Telegram executive digests.

## GitHub Actions Secrets Setup

Add these in **GitHub Repo → Settings → Secrets and variables → Actions**:

### Required (Go Live with Zernio + Gemini Free Tier — Recommended `$0/mo`)
| Secret | Description |
| --- | --- |
| `GEMINI_API_KEY` | Google AI Studio free-tier API key (auto-routes to `https://generativelanguage.googleapis.com/v1beta/openai/` with `gemini-3.5-flash-lite` / `gemini-3.8-flash` defaults & 429/503/404 fallback). Or supply `OPENAI_API_KEY` instead as fallback. |
| `LINKEDIN_ADAPTER` | Set to `zernio` (or `dry_run` while calibrating) |
| `ZERNIO_API_KEY` | API key from [zernio.com](https://zernio.com) (free tier supports up to 2 accounts) |
| `ZERNIO_LINKEDIN_ACCOUNT_ID` | Connected personal LinkedIn `accountId` from Zernio dashboard |
| `TELEGRAM_BOT_TOKEN` | Bot token from `@BotFather` |
| `TELEGRAM_CHAT_ID` | Your personal Telegram chat ID (from `@userinfobot` or `getUpdates`) |

### Optional Overrides & Direct Fallback
| Secret | Default / Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Optional OpenAI fallback key (used automatically when `GEMINI_API_KEY` is unset or `LLM_PROVIDER=openai`) |
| `LLM_PROVIDER` | Auto-detected (`gemini` when `GEMINI_API_KEY` is set & `OPENAI_API_KEY` is absent; set `gemini` to prefer Gemini when both keys exist) |
| `LLM_MODEL` | `gemini-3.5-flash-lite` (Gemini) or `gpt-4.1-mini` (OpenAI) |
| `LLM_CRITIC_MODEL` | `gemini-3.8-flash` (Gemini, falls back to `gemini-3.5-flash-lite` on 429/503/404) or `gpt-4.1` (OpenAI) |
| `LLM_BASE_URL` | Optional OpenAI-compatible base URL (OpenRouter, local Ollama, etc.) |
| `ZERNIO_BASE_URL` | `https://api.zernio.com/v2` |
| `ENABLE_OWN_POST_COMMENT_REPLIES` | `true` (auto-skips safely if Zernio Inbox/LinkedIn scope isn't enabled) |
| `LINKEDIN_ACCESS_TOKEN` | Only if using `LINKEDIN_ADAPTER=direct` (self-serve `w_member_social`, 60-day TTL) |
| `LINKEDIN_PERSON_URN` | Only if using `LINKEDIN_ADAPTER=direct` (`urn:li:person:<sub_id>`) |
| `LINKEDIN_TOKEN_EXPIRES_AT` | Only if using `LINKEDIN_ADAPTER=direct` (ISO date for 10-day Telegram expiry alert) |

## Local Commands

Run from `C:\Users\palpr\projects\llm_engineering`:

```bash
# Run full offline + live LLM dry-run smoke check
python -m linkedin_engine.cli smoke-dry-run --db linkedin_engine/data/smoke.db

# Individual stages
python -m linkedin_engine.cli scout
python -m linkedin_engine.cli run-daily --adapter dry_run --force
python -m linkedin_engine.cli sync-analytics --adapter dry_run
python -m linkedin_engine.cli weekly-review --adapter dry_run

# Run full pytest suite
uv run --no-project --with pytest --with pillow --with pydantic --with pyyaml --with feedparser --with httpx --with openai --with python-dotenv python -m pytest linkedin_engine/tests -v
```

## Schedule (`.github/workflows/linkedin-automation.yml`)
- **Daily 09:30 IST (`04:00 UTC`)**: `run-daily --slot morning_build` (builds, AI agents, recurring series carousels/diagrams)
- **Mon–Fri 14:30 IST (`09:00 UTC`)**: `run-daily --slot afternoon_wit` (short, sharp, funny/relatable AI & dev observations; skipped on weekends for 2-post Sat/Sun cadence)
- **Daily 19:30 IST (`14:00 UTC`)**: `run-daily --slot evening_curiosity` (candid thoughts, "still figuring this out" reflections, HN/GitHub builder discussions)
- **Daily 08:30 IST (`03:00 UTC`)**: `sync-analytics` + `reply-comments` (pull metrics, update bandit & series weights, queue breakout sequels, capability-gated own-post replies)
- **Sunday 19:00 IST (`13:30 UTC`)**: `weekly-review` (send Telegram executive digest)
