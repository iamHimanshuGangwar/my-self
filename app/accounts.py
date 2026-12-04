"""Authentication, plans, quotas, and MongoDB persistence."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from fastapi import HTTPException, Request
from pymongo import MongoClient, ReturnDocument

from . import config

SESSION_COOKIE = "reelcraft_session"
PLANS = {
    "free": {"name": "All Features Free", "monthly": 0, "yearly": 0, "quota": None, "period": "month", "minutes": 240},
}
FREE_SETTINGS = {"clip_count": 15, "min_len": 10, "max_len": 180, "aspect": "9:16", "layout": "auto"}


@lru_cache(maxsize=1)
def mongo_db():
    if not config.MONGODB_URI:
        raise HTTPException(503, "User accounts are not configured. Set MONGODB_URI in the deployment environment.")
    client = MongoClient(config.MONGODB_URI, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000, tz_aware=True)
    try:
        client.admin.command("ping")
        db = client[config.MONGODB_DATABASE]
        db.users.create_index("email", unique=True)
        db.jobs.create_index("id", unique=True)
        db.jobs.create_index("owner_id")
    except Exception as exc:
        client.close()
        raise HTTPException(503, "The account database is unavailable.") from exc
    return client[config.MONGODB_DATABASE]


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _session_secret() -> bytes:
    secret = config.SESSION_SECRET
    if len(secret) < 32:
        raise HTTPException(503, "Set SESSION_SECRET to a random value at least 32 characters long.")
    return secret.encode()


def make_session(user_id: str) -> str:
    payload = _b64(json.dumps({"sub": user_id, "exp": int(time.time()) + 60 * 60 * 24 * 14}).encode())
    sig = _b64(hmac.new(_session_secret(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def read_session(token: str) -> str | None:
    try:
        payload, signature = token.split(".", 1)
        expected = _b64(hmac.new(_session_secret(), payload.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            return None
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        return str(data["sub"]) if int(data["exp"]) > time.time() else None
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _public_user(user: dict[str, Any]) -> dict[str, Any]:
    plan_key = user.get("plan", "free")
    plan = PLANS.get(plan_key, PLANS["free"])
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    used = int(user.get("used", 0)) if user.get("cycle") == month else 0
    return {
        "id": str(user["_id"]), "email": user["email"], "name": user.get("name", ""),
        "picture": user.get("picture", ""), "role": user.get("role", "user"), "plan": plan_key,
        "plan_name": plan["name"], "billing": user.get("billing", "monthly"),
        "used": used, "quota": plan["quota"],
        "cycle": user.get("cycle", ""), "banned": bool(user.get("banned", False)),
    }


def google_login(credential: str) -> dict[str, Any]:
    if not config.GOOGLE_CLIENT_ID:
        raise HTTPException(503, "Google sign-in is not configured.")
    try:
        from google.auth.transport.requests import Request as GoogleRequest
        from google.oauth2 import id_token

        claims = id_token.verify_oauth2_token(credential, GoogleRequest(), config.GOOGLE_CLIENT_ID)
    except Exception as exc:
        raise HTTPException(401, "Google sign-in could not be verified. Please try again.") from exc
    email = str(claims.get("email", "")).strip().lower()
    if not email or claims.get("email_verified") is not True:
        raise HTTPException(403, "Use a Google account with a verified email address.")
    blocked = {d.strip().lower() for d in config.BLOCKED_EMAIL_DOMAINS.split(",") if d.strip()}
    if email.rsplit("@", 1)[-1] in blocked:
        raise HTTPException(403, "This email domain is not allowed.")
    if email == config.ADMIN_EMAIL:
        raise HTTPException(403, "Use the administrator sign-in page for this account.")
    db = mongo_db()
    user = db.users.find_one({"email": email})
    if user and user.get("banned"):
        raise HTTPException(403, "This account has been disabled.")
    if not user:
        user = {
            "email": email, "name": claims.get("name", ""), "picture": claims.get("picture", ""),
            "role": "user",
            "plan": "free", "used": 0, "cycle": "",
            "banned": False, "created_at": datetime.now(timezone.utc),
        }
        db.users.insert_one(user)
    else:
        db.users.update_one({"_id": user["_id"]}, {"$set": {
            "name": claims.get("name", user.get("name", "")), "picture": claims.get("picture", user.get("picture", "")),
        }})
        user.update(name=claims.get("name", user.get("name", "")), picture=claims.get("picture", user.get("picture", "")))
    return user


def current_user(request: Request) -> dict[str, Any]:
    return {"_id": "public-user", "email": "public@reelcraft.local", "role": "user", "plan": "free", "used": 0}


def _object_id(value: str):
    from bson import ObjectId

    try:
        return ObjectId(value)
    except Exception:
        raise HTTPException(401, "Invalid account session.") from None


def admin_user(request: Request) -> dict[str, Any]:
    user = current_user(request)
    if user.get("role") != "admin":
        raise HTTPException(403, "Administrator access required.")
    return user


def reserve_quota(user: dict[str, Any], requested: int) -> dict[str, Any]:
    public = dict(user)
    public.update(plan="free", used=0, cycle="")
    if "_id" not in public:
        public["_id"] = "test-user"
    return _public_user(public)


def refund_quota(job: dict[str, Any], count: int) -> None:
    if count <= 0 or not config.MONGODB_URI or job.get("owner_id") == "test-user":
        return
    plan_key = job.get("plan", "free")
    field, period_field, period_value = "used", "cycle", job.get("quota_period")
    if not period_value:
        return
    mongo_db().users.update_one(
        {"_id": _object_id(str(job["owner_id"])), period_field: period_value},
        [{"$set": {field: {"$max": [0, {"$subtract": [{"$ifNull": [f"${field}", 0]}, count]}]}}}],
    )


def job_store():
    return mongo_db().jobs


def persist_job(job: dict[str, Any]) -> None:
    if config.MONGODB_URI and str(job.get("owner_id", "")) != "test-user":
        mongo_db().jobs.replace_one({"id": job["id"]}, job, upsert=True)


def user_job(user: dict[str, Any], job: dict[str, Any] | None) -> dict[str, Any]:
    if not job or (user.get("role") != "admin" and job.get("owner_id") != str(user["_id"])):
        raise HTTPException(404, "Video job not found.")
    return job


def active_plan(user: dict[str, Any]) -> str:
    return "free"


def server_max_minutes() -> int:
    cap = config.MAX_VIDEO_HOURS * 60
    if not config.MONGODB_URI:
        return config.MAX_SOURCE_MINUTES
    saved = mongo_db().settings.find_one({"_id": "max_source_minutes"})
    if not saved:
        return config.MAX_SOURCE_MINUTES
    return max(1, min(cap, int(saved.get("value", config.MAX_SOURCE_MINUTES))))
