"""Pluggable LinkedIn publishing, analytics, and capability-gated comment-reply adapters."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import re
from datetime import datetime, timedelta, timezone as dt_timezone
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from linkedin_engine.db import Database
from linkedin_engine.llm import LLMClientProtocol
from linkedin_engine.models import (
    CommentItem,
    DraftContent,
    MetricSnapshot,
    PublishedPost,
    PublishReceipt,
)
from linkedin_engine.ssl_init import init_ssl


def _parse_scheduled_datetime(scheduled_for: str | None, timezone_name: str = "Asia/Kolkata") -> datetime | None:
    raw = (scheduled_for or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        tz = _resolve_tz(timezone_name)
        dt = dt.replace(tzinfo=tz)
    return dt


def _resolve_tz(timezone_name: str):
    if timezone_name in ("Asia/Kolkata", "Asia/Calcutta", "IST"):
        return dt_timezone(timedelta(hours=5, minutes=30))
    try:
        return ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        return dt_timezone.utc


def _is_future_schedule(
    scheduled_for: str | None,
    timezone_name: str = "Asia/Kolkata",
    *,
    now_utc: datetime | None = None,
    min_lead_seconds: int = 30,
) -> bool:
    dt = _parse_scheduled_datetime(scheduled_for, timezone_name)
    if dt is None:
        return False
    ref = now_utc or datetime.now(dt_timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=dt_timezone.utc)
    return (dt.astimezone(dt_timezone.utc) - ref.astimezone(dt_timezone.utc)).total_seconds() >= min_lead_seconds


class LinkedInAdapter(Protocol):
    adapter_name: str
    supports_analytics: bool
    supports_own_post_comments: bool

    def publish_post(
        self,
        draft: DraftContent,
        *,
        scheduled_for: str | None = None,
        timezone: str = "Asia/Kolkata",
    ) -> PublishReceipt: ...

    def get_post_metrics(self, post: PublishedPost) -> MetricSnapshot | None: ...

    def get_follower_count(self) -> int | None: ...

    def list_post_comments(self, post: PublishedPost, limit: int = 20) -> list[CommentItem]: ...

    def reply_to_comment(self, post: PublishedPost, comment_id: str, message: str) -> bool: ...

    def token_days_remaining(self) -> int | None: ...


class ZernioAdapter:
    """Primary adapter: Vetted LinkedIn Community Management Standard Tier bridge (Zernio API v2)."""

    adapter_name = "zernio"
    supports_analytics = True

    def __init__(
        self,
        api_key: str | None = None,
        account_id: str | None = None,
        base_url: str | None = None,
        enable_comment_replies: bool | None = None,
        http_client: httpx.Client | None = None,
        urn_poll_attempts: int = 5,
        urn_poll_interval_s: float = 3.0,
    ) -> None:
        init_ssl()
        self.api_key = (api_key or os.getenv("ZERNIO_API_KEY", "")).strip()
        self.account_id = (account_id or os.getenv("ZERNIO_LINKEDIN_ACCOUNT_ID", "")).strip()
        self.base_url = (base_url or os.getenv("ZERNIO_BASE_URL", "https://api.zernio.com/v2")).rstrip("/")
        if enable_comment_replies is None:
            env_flag = os.getenv("ENABLE_OWN_POST_COMMENT_REPLIES", "true").strip().lower()
            self.supports_own_post_comments = env_flag in ("1", "true", "yes")
        else:
            self.supports_own_post_comments = enable_comment_replies
        self._http = http_client
        self.urn_poll_attempts = max(0, int(urn_poll_attempts))
        self.urn_poll_interval_s = max(0.0, float(urn_poll_interval_s))

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        if not self.api_key:
            raise ValueError("ZERNIO_API_KEY is not configured.")
        h = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if extra:
            h.update(extra)
        return h

    def _client(self) -> tuple[httpx.Client, bool]:
        if self._http is not None:
            return self._http, False
        return httpx.Client(timeout=30.0, follow_redirects=True), True

    def ensure_profile(self, name: str = "Priyansh Pal LinkedIn") -> dict[str, Any]:
        """Return an existing Zernio profile or create one via API v2."""
        client, owns = self._client()
        try:
            list_resp = client.get(f"{self.base_url}/profiles", headers=self._headers())
            list_resp.raise_for_status()
            payload = list_resp.json()
            existing = payload.get("data") or payload.get("profiles") or []
            if existing:
                return dict(existing[0])

            idem = hashlib.sha256(f"profile:{name}".encode("utf-8")).hexdigest()[:32]
            create_resp = client.post(
                f"{self.base_url}/profiles",
                headers=self._headers({"Idempotency-Key": idem}),
                json={"name": name},
            )
            create_resp.raise_for_status()
            return dict(create_resp.json())
        finally:
            if owns:
                client.close()

    def create_linkedin_connection(
        self,
        profile_id: str,
        *,
        redirect_url: str = "https://zernio.com/connected",
        scopes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Initiate a LinkedIn OAuth connection (POST /v2/connections) and return id + authUrl."""
        body: dict[str, Any] = {
            "platform": "linkedin",
            "profileId": profile_id,
            "redirectUrl": redirect_url,
            "scopes": scopes or ["posting", "analytics", "comments"],
        }
        client, owns = self._client()
        try:
            resp = client.post(
                f"{self.base_url}/connections",
                headers=self._headers(),
                json=body,
            )
            resp.raise_for_status()
            return dict(resp.json())
        finally:
            if owns:
                client.close()

    def get_connection(self, connection_id: str) -> dict[str, Any]:
        """Inspect OAuth connection status/options (GET /v2/connections/{id})."""
        client, owns = self._client()
        try:
            resp = client.get(
                f"{self.base_url}/connections/{connection_id}",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return dict(resp.json())
        finally:
            if owns:
                client.close()

    def complete_connection(self, connection_id: str, option_ids: list[str]) -> dict[str, Any]:
        """Finalize secondary profile/page selection (POST /v2/connections/{id}/complete)."""
        client, owns = self._client()
        try:
            resp = client.post(
                f"{self.base_url}/connections/{connection_id}/complete",
                headers=self._headers(),
                json={"optionIds": option_ids},
            )
            resp.raise_for_status()
            return dict(resp.json())
        finally:
            if owns:
                client.close()

    def _upload_media(self, file_path: str, media_type: str) -> str:
        """Zernio API v2 3-step presigned upload: POST /v2/media/uploads -> PUT -> /complete."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Media artifact not found: {file_path}")
        content_type = (
            "application/pdf"
            if media_type == "document"
            else (mimetypes.guess_type(path.name)[0] or "image/png")
        )
        raw_bytes = path.read_bytes()
        upload_idem_key = hashlib.sha256(
            f"media-upload:{path.name}:{content_type}:".encode("utf-8") + raw_bytes
        ).hexdigest()[:32]
        client, owns = self._client()
        try:
            create_resp = client.post(
                f"{self.base_url}/media/uploads",
                headers=self._headers({"Idempotency-Key": upload_idem_key}),
                json={
                    "filename": path.name,
                    "contentType": content_type,
                    "size": len(raw_bytes),
                },
            )
            create_resp.raise_for_status()
            udata = create_resp.json()
            upload_id = str(udata.get("id") or "")
            upload_url = udata["uploadUrl"]
            public_url = str(udata.get("url") or udata.get("publicUrl") or "")

            put_resp = client.put(
                upload_url,
                headers={"Content-Type": content_type},
                content=raw_bytes,
            )
            put_resp.raise_for_status()

            if upload_id:
                done_resp = client.post(
                    f"{self.base_url}/media/uploads/{upload_id}/complete",
                    headers=self._headers({"Idempotency-Key": f"{upload_idem_key}-done"}),
                    json={},
                )
                done_resp.raise_for_status()
                done_data = done_resp.json()
                public_url = str(done_data.get("url") or public_url)

            return public_url
        finally:
            if owns:
                client.close()

    def build_post_payload(
        self,
        draft: DraftContent,
        public_media_url: str | None = None,
        *,
        scheduled_for: str | None = None,
        timezone: str = "Asia/Kolkata",
    ) -> dict[str, Any]:
        if not self.account_id:
            raise ValueError("ZERNIO_LINKEDIN_ACCOUNT_ID is not configured.")
        platform_entry: dict[str, Any] = {
            "platform": "linkedin",
            "accountId": self.account_id,
        }
        media_items: list[dict[str, Any]] = []
        if public_media_url and draft.visual.artifact_type == "pdf":
            doc_title = (draft.document_title or draft.visual.document_title or "Engineering Breakdown")[:70]
            platform_entry["platformOptions"] = {"documentTitle": doc_title}
            media_items.append({"type": "document", "url": public_media_url, "title": doc_title})
        elif public_media_url and draft.visual.artifact_type == "png":
            media_items.append({"type": "image", "url": public_media_url})

        payload: dict[str, Any] = {
            "content": draft.full_post_text(),
            "platforms": [platform_entry],
        }
        if scheduled_for:
            # Zernio v2: publishNow=true overrides scheduledFor, so explicitly set publishNow=false
            # alongside scheduledFor + IANA timezone when scheduling for a future exact minute.
            payload["publishNow"] = False
            payload["scheduledFor"] = scheduled_for
            payload["timezone"] = timezone
        else:
            payload["publishNow"] = True
        if media_items:
            payload["mediaItems"] = media_items
        return payload

    def publish_post(
        self,
        draft: DraftContent,
        *,
        scheduled_for: str | None = None,
        timezone: str = "Asia/Kolkata",
    ) -> PublishReceipt:
        public_url: str | None = None
        if draft.visual.artifact_type in ("pdf", "png") and draft.visual.file_path:
            mtype = "document" if draft.visual.artifact_type == "pdf" else "image"
            public_url = self._upload_media(draft.visual.file_path, mtype)

        use_schedule = _is_future_schedule(scheduled_for, timezone)
        effective_schedule = scheduled_for if use_schedule else None

        payload = self.build_post_payload(
            draft,
            public_media_url=public_url,
            scheduled_for=effective_schedule,
            timezone=timezone,
        )
        idem_seed = f"{draft.topic_id}:{draft.version}:{draft.hook}:{effective_schedule or 'now'}"
        idem_key = hashlib.sha256(idem_seed.encode("utf-8")).hexdigest()[:32]

        def _extract_li_fields(resp_data: dict[str, Any], ext_id: str) -> tuple[str, str, bool]:
            p_obj = resp_data.get("post") if isinstance(resp_data.get("post"), dict) else resp_data
            plat_list = p_obj.get("platforms") or resp_data.get("platforms") or []
            entry = next(
                (p for p in plat_list if isinstance(p, dict) and p.get("platform") == "linkedin"),
                {},
            )
            url = str(entry.get("platformPostUrl") or resp_data.get("platformPostUrl") or "").strip()
            raw_urn = str(
                entry.get("platformPostId")
                or entry.get("urn")
                or resp_data.get("postUrn")
                or ""
            ).strip()
            has_real = bool(
                raw_urn
                and raw_urn.startswith("urn:li:")
                and raw_urn not in (f"urn:li:share:{ext_id}", f"urn:li:scheduled:{ext_id}")
            )
            fallback_urn = f"urn:li:scheduled:{ext_id}" if use_schedule else f"urn:li:share:{ext_id}"
            return (raw_urn or fallback_urn), url, has_real

        client, owns = self._client()
        try:
            resp = client.post(
                f"{self.base_url}/posts",
                headers=self._headers({"Idempotency-Key": idem_key}),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

            post_obj = data.get("post") if isinstance(data.get("post"), dict) else data
            external_id = str(post_obj.get("id") or post_obj.get("_id") or data.get("id") or idem_key)
            urn, post_url, has_real_urn = _extract_li_fields(data, external_id)
            returned_status = str(post_obj.get("status") or data.get("status") or "").strip().lower()
            returned_sched = str(post_obj.get("scheduledFor") or data.get("scheduledFor") or effective_schedule or "").strip()

            # For future scheduled posts, LinkedIn will not assign a URN until publish time,
            # so skip immediate URN polling and return status="scheduled".
            if use_schedule and not has_real_urn:
                return PublishReceipt(
                    adapter=self.adapter_name,
                    external_post_id=external_id,
                    linkedin_urn=urn,
                    post_url=post_url,
                    status="scheduled",
                    scheduled_for=returned_sched or (effective_schedule or ""),
                    raw_response=data,
                )

            # Zernio publishes asynchronously to LinkedIn: poll GET /v2/posts/{id} (~15s max)
            # until the real LinkedIn share/ugcPost URN and post_url are populated.
            if (not has_real_urn or not post_url) and external_id and external_id != idem_key:
                import time

                for _ in range(self.urn_poll_attempts):
                    if self.urn_poll_interval_s > 0:
                        time.sleep(self.urn_poll_interval_s)
                    try:
                        poll_resp = client.get(
                            f"{self.base_url}/posts/{external_id}",
                            headers=self._headers(),
                        )
                        if poll_resp.status_code != 200:
                            break
                        poll_data = poll_resp.json()
                        p_urn, p_url, p_real = _extract_li_fields(poll_data, external_id)
                        if p_real:
                            urn = p_urn
                            has_real_urn = True
                        if p_url:
                            post_url = p_url
                        if has_real_urn and post_url:
                            data = poll_data
                            break
                        status_str = str(
                            (poll_data.get("post") or poll_data).get("status") or ""
                        ).lower()
                        if status_str in ("failed", "error"):
                            break
                    except Exception:
                        break
        finally:
            if owns:
                client.close()

        return PublishReceipt(
            adapter=self.adapter_name,
            external_post_id=external_id,
            linkedin_urn=urn,
            post_url=post_url,
            status="scheduled" if (use_schedule and returned_status == "scheduled" and not has_real_urn) else "published",
            scheduled_for=returned_sched if use_schedule else "",
            raw_response=data,
        )

    def resolve_scheduled_post(self, post: PublishedPost) -> tuple[str, str, str] | None:
        """Poll GET /v2/posts/{external_post_id} to upgrade a scheduled post once Zernio publishes it."""
        if not post.external_post_id or not self.api_key:
            return None
        client, owns = self._client()
        try:
            resp = client.get(
                f"{self.base_url}/posts/{post.external_post_id}",
                headers=self._headers(),
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            post_obj = data.get("post") if isinstance(data.get("post"), dict) else data
            plat_list = post_obj.get("platforms") or data.get("platforms") or []
            entry = next(
                (p for p in plat_list if isinstance(p, dict) and p.get("platform") == "linkedin"),
                {},
            )
            raw_urn = str(entry.get("platformPostId") or entry.get("urn") or "").strip()
            post_url = str(entry.get("platformPostUrl") or "").strip()
            published_at = str(entry.get("publishedAt") or post_obj.get("publishedAt") or "").strip()
            if raw_urn.startswith("urn:li:") and not raw_urn.startswith("urn:li:scheduled:"):
                return raw_urn, post_url, published_at
            return None
        except Exception:
            return None
        finally:
            if owns:
                client.close()

    def get_post_metrics(self, post: PublishedPost) -> MetricSnapshot | None:
        """Fetch LinkedIn post metrics via Zernio v2 (/v2/metrics/insights -> /v2/metrics/posts)."""
        if not self.account_id:
            return None
        client, owns = self._client()
        try:
            # 1. Live LinkedIn personal post insights (includes saves & sends)
            if post.linkedin_urn.startswith("urn:li:") and not post.linkedin_urn.startswith("urn:li:scheduled:"):
                resp = client.get(
                    f"{self.base_url}/metrics/insights",
                    headers=self._headers(),
                    params={
                        "accountId": self.account_id,
                        "platformPostId": post.linkedin_urn,
                        "granularity": "total",
                        "metrics": "impressions,reach,reactions,comments,shares,saves,sends",
                    },
                )
                if resp.status_code == 200:
                    rows = resp.json().get("data") or []
                    metrics = (rows[0].get("metrics") if rows and isinstance(rows[0], dict) else {}) or {}
                    if metrics:
                        return MetricSnapshot(
                            post_id=int(post.id or 0),
                            checkpoint="daily",
                            impressions=int(metrics.get("impressions") or 0),
                            members_reached=int(metrics.get("reach") or 0),
                            reactions=int(metrics.get("reactions") or metrics.get("likes") or 0),
                            comments=int(metrics.get("comments") or 0),
                            reposts=int(metrics.get("shares") or 0),
                            saves=int(metrics.get("saves") or 0),
                            sends=int(metrics.get("sends") or 0),
                            clicks=int(metrics.get("clicks") or 0),
                            followers_gained=int(metrics.get("follows") or metrics.get("followersGained") or 0),
                            profile_views=int(metrics.get("profileViews") or 0),
                        )
                if resp.status_code in (402, 403, 412):
                    return None

            # 2. Fallback to stored post metrics: GET /v2/metrics/posts?postId=...
            resp2 = client.get(
                f"{self.base_url}/metrics/posts",
                headers=self._headers(),
                params={"postId": post.external_post_id},
            )
            if resp2.status_code != 200:
                return None
            rows2 = resp2.json().get("data") or []
            entry = (rows2[0].get("metrics") if rows2 and isinstance(rows2[0], dict) else {}) or {}
            if not entry:
                return None
            return MetricSnapshot(
                post_id=int(post.id or 0),
                checkpoint="daily",
                impressions=int(entry.get("impressions") or 0),
                members_reached=int(entry.get("reach") or 0),
                reactions=int(entry.get("likes") or entry.get("reactions") or 0),
                comments=int(entry.get("comments") or 0),
                reposts=int(entry.get("shares") or entry.get("reposts") or 0),
                saves=int(entry.get("saves") or 0),
                sends=int(entry.get("sends") or 0),
                clicks=int(entry.get("clicks") or 0),
                followers_gained=int(entry.get("follows") or 0),
                profile_views=int(entry.get("profileViews") or 0),
            )
        finally:
            if owns:
                client.close()

    def get_follower_count(self) -> int | None:
        """Fetch current LinkedIn follower count via GET /v2/metrics/accounts."""
        if not self.account_id:
            return None
        client, owns = self._client()
        try:
            resp = client.get(
                f"{self.base_url}/metrics/accounts",
                headers=self._headers(),
                params={
                    "accountId": self.account_id,
                    "metrics": "followers,followersGrowth",
                    "granularity": "total",
                },
            )
            if resp.status_code != 200:
                return None
            rows = resp.json().get("data") or []
            for row in rows:
                metrics = row.get("metrics") or {}
                if metrics.get("followers") is not None:
                    return int(metrics["followers"])
            return None
        finally:
            if owns:
                client.close()

    def list_post_comments(self, post: PublishedPost, limit: int = 20) -> list[CommentItem]:
        """Capability-gated Zernio v2 comment listing: GET /v2/comments."""
        if not self.supports_own_post_comments or not self.account_id:
            return []
        client, owns = self._client()
        try:
            resp = client.get(
                f"{self.base_url}/comments",
                headers=self._headers(),
                params={
                    "accountId": self.account_id,
                    "postId": post.external_post_id,
                    "limit": limit,
                },
            )
            if resp.status_code in (402, 403, 404, 412):
                return []
            resp.raise_for_status()
            payload = resp.json()
            raw_comments = payload.get("data") or payload.get("comments") or []
            items: list[CommentItem] = []
            for raw in raw_comments:
                sender = raw.get("from") or {}
                items.append(
                    CommentItem(
                        comment_id=str(raw.get("id") or ""),
                        post_id=post.external_post_id,
                        author_name=str(sender.get("name") or "Reader"),
                        author_id=str(sender.get("id") or ""),
                        is_owner=bool(sender.get("isOwner", False)),
                        message=str(raw.get("message") or raw.get("text") or ""),
                        created_at=str(raw.get("createdTime") or raw.get("createdAt") or ""),
                        can_reply=bool(raw.get("canReply", True)),
                    )
                )
            return items
        finally:
            if owns:
                client.close()

    def reply_to_comment(self, post: PublishedPost, comment_id: str, message: str) -> bool:
        """Reply in a comment thread via Zernio v2: POST /v2/comments/{commentId}/replies."""
        if not self.supports_own_post_comments or not self.account_id:
            return False
        from urllib.parse import quote

        encoded_id = quote(comment_id, safe="")
        idem_key = hashlib.sha256(f"reply:{comment_id}:{message}".encode("utf-8")).hexdigest()[:32]
        client, owns = self._client()
        try:
            resp = client.post(
                f"{self.base_url}/comments/{encoded_id}/replies",
                headers=self._headers({"Idempotency-Key": idem_key}),
                json={
                    "text": message,
                    "mentionAuthor": True,
                },
            )
            if resp.status_code in (402, 403, 412):
                return False
            resp.raise_for_status()
            return True
        finally:
            if owns:
                client.close()

    def token_days_remaining(self) -> int | None:
        return None  # Managed by Zernio OAuth


class DirectLinkedInAdapter:
    """Fallback adapter: Official self-serve LinkedIn Posts API (POST /rest/posts, w_member_social)."""

    adapter_name = "linkedin_direct"
    supports_analytics = False  # r_member_postAnalytics requires vetted Community Management API
    supports_own_post_comments = False  # w_member_social_feed / r_member_social_feed not in self-serve

    def __init__(
        self,
        access_token: str | None = None,
        person_urn: str | None = None,
        api_version: str | None = None,
        token_expires_at: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        init_ssl()
        self.access_token = (access_token or os.getenv("LINKEDIN_ACCESS_TOKEN", "")).strip()
        raw_urn = (person_urn or os.getenv("LINKEDIN_PERSON_URN", "")).strip()
        if raw_urn and not raw_urn.startswith("urn:li:person:"):
            raw_urn = f"urn:li:person:{raw_urn}"
        self.person_urn = raw_urn
        self.api_version = (api_version or os.getenv("LINKEDIN_API_VERSION", "202611")).strip()
        self.token_expires_at = (token_expires_at or os.getenv("LINKEDIN_TOKEN_EXPIRES_AT", "")).strip()
        self._http = http_client

    def _headers(self) -> dict[str, str]:
        if not self.access_token:
            raise ValueError("LINKEDIN_ACCESS_TOKEN is not configured.")
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Linkedin-Version": self.api_version,
            "X-Restli-Protocol-Version": "2.0.0",
            "Content-Type": "application/json",
        }

    def _client(self) -> tuple[httpx.Client, bool]:
        if self._http is not None:
            return self._http, False
        return httpx.Client(timeout=30.0, follow_redirects=True), True

    def _upload_asset(self, file_path: str, endpoint: str, urn_key: str) -> str:
        path = Path(file_path)
        client, owns = self._client()
        try:
            init_resp = client.post(
                f"https://api.linkedin.com/rest/{endpoint}?action=initializeUpload",
                headers=self._headers(),
                json={"initializeUploadRequest": {"owner": self.person_urn}},
            )
            init_resp.raise_for_status()
            val = init_resp.json()["value"]
            upload_url = val["uploadUrl"]
            asset_urn = val[urn_key]

            put_resp = client.put(
                upload_url,
                headers={"Authorization": f"Bearer {self.access_token}"},
                content=path.read_bytes(),
            )
            put_resp.raise_for_status()
            return str(asset_urn)
        finally:
            if owns:
                client.close()

    def build_post_payload(self, draft: DraftContent, media_urn: str | None = None) -> dict[str, Any]:
        if not self.person_urn:
            raise ValueError("LINKEDIN_PERSON_URN is not configured.")
        body: dict[str, Any] = {
            "author": self.person_urn,
            "commentary": draft.full_post_text(),
            "visibility": "PUBLIC",
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        if media_urn:
            media_obj: dict[str, Any] = {"id": media_urn}
            if draft.visual.artifact_type == "pdf":
                media_obj["title"] = (draft.document_title or "Engineering Breakdown")[:70]
            body["content"] = {"media": media_obj}
        return body

    def publish_post(
        self,
        draft: DraftContent,
        *,
        scheduled_for: str | None = None,
        timezone: str = "Asia/Kolkata",
    ) -> PublishReceipt:
        media_urn: str | None = None
        if draft.visual.artifact_type == "pdf" and draft.visual.file_path:
            media_urn = self._upload_asset(draft.visual.file_path, "documents", "document")
        elif draft.visual.artifact_type == "png" and draft.visual.file_path:
            media_urn = self._upload_asset(draft.visual.file_path, "images", "image")

        payload = self.build_post_payload(draft, media_urn=media_urn)
        client, owns = self._client()
        try:
            resp = client.post(
                "https://api.linkedin.com/rest/posts",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            urn = str(resp.headers.get("x-restli-id") or f"urn:li:share:direct-{draft.topic_id}")
        finally:
            if owns:
                client.close()

        return PublishReceipt(
            adapter=self.adapter_name,
            external_post_id=urn,
            linkedin_urn=urn,
            post_url=f"https://www.linkedin.com/feed/update/{urn}/",
            raw_response={"x-restli-id": urn},
        )

    def get_post_metrics(self, post: PublishedPost) -> MetricSnapshot | None:
        return None

    def get_follower_count(self) -> int | None:
        return None

    def list_post_comments(self, post: PublishedPost, limit: int = 20) -> list[CommentItem]:
        return []

    def reply_to_comment(self, post: PublishedPost, comment_id: str, message: str) -> bool:
        return False

    def token_days_remaining(self) -> int | None:
        if not self.token_expires_at:
            return None
        try:
            exp = datetime.fromisoformat(self.token_expires_at.replace("Z", "+00:00"))
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=dt_timezone.utc)
            return max(0, (exp - datetime.now(dt_timezone.utc)).days)
        except ValueError:
            return None


class DryRunAdapter:
    """Safe offline adapter for testing, smoke checks, and quality calibration."""

    adapter_name = "dry_run"
    supports_analytics = True
    supports_own_post_comments = False

    def __init__(self) -> None:
        self.published_drafts: list[DraftContent] = []
        self.publish_calls: list[dict[str, Any]] = []
        self._counter = 1000

    def publish_post(
        self,
        draft: DraftContent,
        *,
        scheduled_for: str | None = None,
        timezone: str = "Asia/Kolkata",
    ) -> PublishReceipt:
        self._counter += 1
        self.published_drafts.append(draft)
        self.publish_calls.append(
            {"draft_id": draft.id, "scheduled_for": scheduled_for, "timezone": timezone}
        )
        is_scheduled = _is_future_schedule(scheduled_for, timezone)
        urn = (
            f"urn:li:scheduled:dryrun-{draft.topic_id}-{self._counter}"
            if is_scheduled
            else f"urn:li:share:dryrun-{draft.topic_id}-{self._counter}"
        )
        return PublishReceipt(
            adapter=self.adapter_name,
            external_post_id=f"dryrun_{self._counter}",
            linkedin_urn=urn,
            post_url="" if is_scheduled else f"https://www.linkedin.com/feed/update/{urn}/",
            status="scheduled" if is_scheduled else "published",
            scheduled_for=(scheduled_for or "") if is_scheduled else "",
            raw_response={
                "dry_run": True,
                "format": draft.format,
                "visual": draft.visual.file_path,
                "scheduled_for": scheduled_for if is_scheduled else None,
                "timezone": timezone,
            },
        )

    def get_post_metrics(self, post: PublishedPost) -> MetricSnapshot | None:
        base = 2400 if post.format == "pdf_carousel" else (1600 if post.format == "diagram_image" else 900)
        return MetricSnapshot(
            post_id=int(post.id or 0),
            checkpoint="dry_run",
            impressions=base,
            members_reached=int(base * 0.72),
            reactions=int(base * 0.032),
            comments=int(base * 0.006),
            reposts=int(base * 0.005),
            saves=int(base * 0.015),
            sends=int(base * 0.004),
            followers_gained=max(3, int(base * 0.008)),
        )

    def get_follower_count(self) -> int | None:
        return 1000 + len(self.published_drafts) * 25

    def list_post_comments(self, post: PublishedPost, limit: int = 20) -> list[CommentItem]:
        return []

    def reply_to_comment(self, post: PublishedPost, comment_id: str, message: str) -> bool:
        return False

    def token_days_remaining(self) -> int | None:
        return None


def build_adapter(mode: str | None = None) -> LinkedInAdapter:
    """Factory picking Zernio (primary), Direct LinkedIn (fallback), or DryRun."""
    selected = (mode or os.getenv("LINKEDIN_ADAPTER", "dry_run")).strip().lower()
    if selected == "zernio":
        return ZernioAdapter()
    if selected in ("direct", "linkedin_direct"):
        return DirectLinkedInAdapter()
    return DryRunAdapter()


COMMENT_REPLY_SYSTEM_PROMPT = """You are drafting a brief, genuinely helpful technical reply on behalf of Priyansh Pal to a reader who commented on Priyansh's own LinkedIn post.
Rules:
- 1 to 3 concise sentences max (<= 320 chars).
- Add real technical substance or ask a thoughtful follow-up.
- ZERO promotional links, ZERO sales pitches, ZERO sycophantic fluff ("Thanks so much for your amazing comment!").
Return ONLY JSON: {"reply": "text", "should_reply": true/false}."""


class CommentResponder:
    """Capability-gated own-post comment responder (strictly rate-limited, zero scraping)."""

    def __init__(
        self,
        adapter: LinkedInAdapter,
        db: Database,
        llm: LLMClientProtocol,
        max_replies_per_run: int = 5,
    ) -> None:
        self.adapter = adapter
        self.db = db
        self.llm = llm
        self.max_replies_per_run = max_replies_per_run

    def process_recent_posts(self, since_days: int = 2) -> dict[str, int]:
        if not self.adapter.supports_own_post_comments:
            return {"checked_posts": 0, "replied": 0, "skipped_unsupported": 1}

        posts = self.db.list_posts(since_days=since_days)
        replied = 0
        for post in posts:
            if replied >= self.max_replies_per_run:
                break
            comments = self.adapter.list_post_comments(post, limit=20)
            for item in comments:
                if replied >= self.max_replies_per_run:
                    break
                if item.is_owner or not item.can_reply or len(item.message.strip()) < 8:
                    continue
                if post.id is None or self.db.has_replied_to_comment_or_author(post.id, item.comment_id, item.author_id):
                    continue

                resp = self.llm.chat_json(
                    system_prompt=COMMENT_REPLY_SYSTEM_PROMPT,
                    user_prompt=(
                        f"POST SUMMARY: {post.caption_preview[:500]}\n"
                        f"READER ({item.author_name}): {item.message[:500]}"
                    ),
                    temperature=0.2,
                    role="comment_reply",
                )
                reply_text = str(resp.get("reply") or "").strip()
                if not resp.get("should_reply", True) or not reply_text:
                    continue
                # Hard safety guard: never emit URLs or overly long replies
                if re.search(r"https?://", reply_text) or len(reply_text) > 360:
                    continue

                if self.adapter.reply_to_comment(post, item.comment_id, reply_text):
                    self.db.record_comment_reply(
                        comment_id=item.comment_id,
                        post_id=post.id,
                        author_id=item.author_id,
                        author_name=item.author_name,
                        reply_text=reply_text,
                    )
                    replied += 1

        return {"checked_posts": len(posts), "replied": replied, "skipped_unsupported": 0}
