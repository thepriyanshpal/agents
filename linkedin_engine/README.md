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

## 2027 Editorial Bible (`linkedin_engine/config/editorial_2027.yaml`)

Positioning: **From on-call to builder** — *"I work in production support. I rebuild small pieces of everyday apps to see how they break."*

- **Slot 1 — `morning_build` (`morning_personal`) — `09:00 IST` daily (`01 / The engineer I'm becoming`)**: People-first personal engineering story (leveraging the 6.64× historical impression signal), grounded strictly in verified `public_story_bank` anchors or honest learning journeys (never fabricating memories or leaking private/employer details), with one specific engineering lesson and a concrete next-shift action.
- **Slot 2 — `afternoon_wit` (`afternoon_engineering`) — `13:00 IST` daily (`02 / How it works`)**: Hands-on engineering puzzle isolating one concrete moving part in a backend, automation, or AI tool with a verifiable small test, crisp `1080×1350` sketch, or before-and-after trace. Owns the weekly `system_design_dissection` quota and Mon–Fri recurring technical series.
- **Slot 4 — `sunday_after_the_tap` (`after_the_tap`) — `17:00 IST` Sundays (`Sunday Extra / After the Tap`)**: 6-slide LinkedIn PDF system design edition (`52` episodes across 2027: `2027-01-03` – `2027-12-26`, including `12` last-Sunday Monthly Working Demos). Always uses weekly `"Episode X/52"` wording (never `"Day X/52"`), labels hypothetical designs/fictional orders explicitly, and attaches `prebuilt_pdf` when present (e.g., `linkedin_engine/assets/after_the_tap/After_the_Tap_01.pdf` for Episode 01).
- **Slot 3 — `evening_curiosity` (`evening_business`) — `20:00 IST` (`03 / Would you ship it?`)**: Crisp product & business decision (`~110–190` words, short enough to argue with in a single comment) explicitly naming the customer, cost of being wrong, reason for the call, and what evidence could change your mind.
- **Launch Week (`2027-01-01` – `2027-01-07`)**: All `21` curated prompts (`7` days × `3` daily slots) with automatic Swap Rule deduplication.
- **4-Week Evening A/B Pilot (`2027-01-11` – `2027-02-07`)**: Weeks 1 & 3 publish the 8 PM slot on Mon/Wed/Fri/Sun (`3 posts/day`); Weeks 2 & 4 publish on Tue/Thu/Sat (`2 posts/day` on off-days, returning `skipped_evening_pilot_off_day`, bypassable with `--force`). `sync-analytics` freezes each post's 7-day metrics (`checkpoint='day_7_frozen'`), and `weekly-review` compares matching weekdays + anchor health (`2 posts/day` vs `3 posts/day`).

## Schedule (`.github/workflows/linkedin-automation.yml`)

Each publishing slot runs an early primary cron (~90 minutes ahead) plus a backup catch-up cron with `--schedule-exact` (Zernio `scheduledFor` targets the exact IST minute; strict per-`(date_ist, slot)` idempotency skips immediately once scheduled or published):

- **Daily `09:00 IST`** (triggers `02:00 UTC` / `02:40 UTC`): `run-daily --slot morning_build --schedule-exact` (`01 / The engineer I'm becoming`)
- **Daily `13:00 IST`** (triggers `06:00 UTC` / `06:40 UTC`): `run-daily --slot afternoon_wit --schedule-exact` (`02 / How it works`)
- **Sundays `17:00 IST`** (triggers `10:00 UTC` / `10:40 UTC` Sun): `run-daily --slot sunday_after_the_tap --schedule-exact` (`After the Tap`, 52 episodes + 12 monthly demos)
- **Daily `20:00 IST`** (triggers `13:00 UTC` / `13:40 UTC`, auto-gated by 4-week A/B pilot): `run-daily --slot evening_curiosity --schedule-exact` (`03 / Would you ship it?`)
- **Daily `08:47 IST` (`03:17 UTC`)**: `sync-analytics` + `reply-comments` (pull metrics, freeze 7-day pilot snapshots, update bandit & series weights, queue breakout sequels, capability-gated own-post replies)
- **Sunday `18:40 IST` (`13:10 UTC`)**: `weekly-review` (strategist retrospective, 4-week pilot comparison, and Telegram visual dashboard digest)
