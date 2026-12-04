"""Web server: accepts a YouTube link, runs the clipping pipeline in the
background, and serves progress and finished clips to the page."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
import hmac
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from math import gcd
from pathlib import Path
from urllib.parse import quote
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.background import BackgroundTask

from . import accounts, config, render, selector, source, trim

app = FastAPI(title="ReelCraft AI")


_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"} | {
    h.strip().lower() for h in os.environ.get("CLIPSMITH_ALLOWED_HOSTS", "").split(",") if h.strip()
}
_RENDER_HOST = os.environ.get("RENDER_EXTERNAL_HOSTNAME", "").strip().lower()
if _RENDER_HOST:
    _ALLOWED_HOSTS.add(_RENDER_HOST)
_ADMIN_LOGIN_ATTEMPTS: dict[str, list[float]] = {}
_ADMIN_LOGIN_LOCK = threading.Lock()


def _hostname(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:8765
        return host[1:host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    """Allow only configured hosts and same-origin state-changing browser requests."""
    host = _hostname(request.headers.get("host", ""))
    if host not in _ALLOWED_HOSTS:
        return JSONResponse({"detail": "This host is not configured for ReelCraft AI."}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin:
            scheme = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
            expected_origin = f"{scheme}://{request.headers.get('host', '')}".rstrip("/")
            if origin.rstrip("/") != expected_origin:
                return JSONResponse({"detail": "Request from another website refused."}, status_code=403)
    return await call_next(request)

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=1)  # one video at a time; encoding uses every core

_YT = re.compile(r"^https?://([\w-]+\.)?(youtube\.com|youtu\.be)/", re.I)
_GAMEPLAY_PRESETS = {
    "minecraft-parkour": ("Minecraft Parkour", "minecraft-parkour.mp4"),
    "gta-ramps": ("GTA Ramps", "gta-ramps.mp4"),
    "subway-surfers": ("Subway Surfers", "subway-surfers.mp4"),
}
_GAMEPLAY_UPLOADS = config.JOBS_DIR / "_gameplay_uploads"
_GAMEPLAY_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
_GAMEPLAY_UPLOADS.mkdir(parents=True, exist_ok=True)


def _gameplay_asset_path(asset_id: str | None) -> Path:
    if asset_id in _GAMEPLAY_PRESETS:
        path = config.STATIC_DIR / "gameplay-presets" / _GAMEPLAY_PRESETS[asset_id][1]
        if path.is_file():
            return path
        raise HTTPException(404, "That gameplay preset is not installed yet.")
    if not asset_id or not re.fullmatch(r"[0-9a-f]{32}", asset_id):
        raise HTTPException(400, "Choose a valid gameplay video.")
    matches = list(_GAMEPLAY_UPLOADS.glob(f"{asset_id}.*"))
    if len(matches) != 1 or matches[0].suffix.lower() not in _GAMEPLAY_EXTS:
        raise HTTPException(404, "Gameplay upload not found. Upload it again.")
    return matches[0]


def _restore_cloudinary_asset(job_dir: Path, asset: dict, stem: str) -> Path:
    if not config.CLOUDINARY_URL:
        raise HTTPException(503, "Cloudinary storage is not configured.")
    extension = str(asset.get("format") or "mp4").lower()
    if not re.fullmatch(r"[a-z0-9]{2,8}", extension):
        raise HTTPException(409, "Stored media metadata is invalid.")
    target = job_dir / f"{stem}.{extension}"
    if target.is_file():
        return target
    import cloudinary
    import cloudinary.utils

    cloudinary.config(url=config.CLOUDINARY_URL, secure=True)
    url = cloudinary.utils.cloudinary_url(
        asset["public_id"], resource_type=asset["resource_type"], type="authenticated",
        sign_url=True, secure=True, format=extension,
    )[0]
    temporary = job_dir / f".{stem}.download"
    try:
        with urlopen(url, timeout=120) as remote, temporary.open("wb") as local:
            shutil.copyfileobj(remote, local)
        temporary.replace(target)
    except (OSError, URLError) as exc:
        temporary.unlink(missing_ok=True)
        raise HTTPException(502, "Could not restore the source media from Cloudinary.") from exc
    return target


def _job_source_path(job_dir: Path, job: dict | None = None) -> Path:
    matches = list(job_dir.glob("source.*"))
    if len(matches) == 1 and matches[0].is_file():
        return matches[0]
    if not matches and job and job.get("source_asset"):
        return _restore_cloudinary_asset(job_dir, job["source_asset"], "source")
    raise HTTPException(409, "The source video is no longer available for editing.")


def _job_gameplay_path(job_dir: Path, job: dict | None = None) -> Path:
    matches = list(job_dir.glob("gameplay.*"))
    if len(matches) == 1 and matches[0].is_file():
        return matches[0]
    if not matches and job and job.get("gameplay_asset"):
        return _restore_cloudinary_asset(job_dir, job["gameplay_asset"], "gameplay")
    if not matches:
        return _job_source_path(job_dir, job)
    raise HTTPException(409, "The gameplay video is no longer available for editing.")


def _job_source_words(job_dir: Path, job: dict, fallback: list[dict] | None = None) -> list[dict]:
    path = job_dir / "source_words.json"
    if not path.is_file() and job.get("transcript_asset"):
        _restore_cloudinary_asset(job_dir, job["transcript_asset"], "source_words")
    if path.is_file():
        try:
            words = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise HTTPException(409, "The saved transcript could not be read.") from error
        if not isinstance(words, list):
            raise HTTPException(409, "The saved transcript is invalid.")
        return words
    return fallback or []


def _studio_aspect(layout_mode: str, source_video: Path) -> str:
    if layout_mode == "square-game":
        return "1:1"
    if layout_mode == "original":
        width, height = render._probe_size(source_video)
        divisor = gcd(width, height)
        return f"{width // divisor}:{height // divisor}"
    return "9:16"


class JobRequest(BaseModel):
    url: str
    clip_count: int = Field(default=5, ge=1, le=15)
    min_len: int = Field(default=30, ge=10, le=170)
    max_len: int = Field(default=60, ge=15, le=180)
    style: str = "yellow"
    layout: str = "auto"
    hook: bool = True
    prompt: str = Field(default="", max_length=300)
    start_time: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end_time: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    aspect: str = "9:16"
    trim_pauses: bool = True
    panel_order: str = Field(default="gameplay-top", pattern=r"^(gameplay-top|facecam-top)$")
    gameplay_id: str | None = Field(
        default=None, pattern=r"^(?:[0-9a-f]{32}|minecraft-parkour|gta-ramps|subway-surfers)$"
    )


class CropBox(BaseModel):
    x: float = Field(ge=0, le=1, allow_inf_nan=False)
    y: float = Field(ge=0, le=1, allow_inf_nan=False)
    w: float = Field(gt=0, le=1, allow_inf_nan=False)
    h: float = Field(gt=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def stays_inside_source(self):
        if self.x + self.w > 1.000001 or self.y + self.h > 1.000001:
            raise ValueError("Crop boxes must stay inside the source video.")
        return self


class ViewMarker(BaseModel):
    time: float = Field(ge=0, allow_inf_nan=False)
    facecam_crop: CropBox = Field(alias="facecamCrop")
    game_crop: CropBox = Field(alias="gameCrop")
    layout_order: str = Field(default="game-top", alias="layoutOrder", pattern=r"^(game-top|facecam-top)$")

    model_config = ConfigDict(populate_by_name=True)


class ManualMomentRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    start_time: float = Field(alias="startTime", ge=0, allow_inf_nan=False)
    end_time: float = Field(alias="endTime", gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_range(self):
        if self.end_time <= self.start_time:
            raise ValueError("The clip end must be after its start.")
        return self


class ClipExportRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    facecam_crop: CropBox = Field(alias="facecamCrop")
    game_crop: CropBox = Field(alias="gameCrop")
    layout_order: str = Field(default="game-top", alias="layoutOrder", pattern=r"^(game-top|facecam-top)$")
    layout_mode: str = Field(
        default="stacked", alias="layoutMode",
        pattern=r"^(stacked|full-game|big-facecam|blurred-game|original|square-game)$",
    )
    game_fit_mode: str = Field(default="fit", alias="gameFitMode", pattern=r"^(fit|fill)$")
    caption_style: str = Field(
        default="karaoke", alias="captionStyle",
        pattern=r"^(karaoke|box|outline|glow|minimal|behind-you|giant-word|hollow)$",
    )
    caption_y: float = Field(default=0.5, alias="captionY", ge=0.05, le=0.95, allow_inf_nan=False)
    show_captions: bool = Field(default=True, alias="showCaptions")
    caption_size: int = Field(default=92, alias="captionSize", ge=40, le=180)
    caption_color: str = Field(default="#FFF600", alias="captionColor", pattern=r"^#[0-9a-fA-F]{6}$")
    progress_bar_enabled: bool = Field(default=True, alias="progressBarEnabled")
    progress_bar_color: str = Field(default="#00F5FF", alias="progressBarColor", pattern=r"^#[0-9a-fA-F]{6}$")
    lock_crop_ratio: bool = Field(default=True, alias="lockCropRatio")
    overlay_pack: str = Field(default="none", alias="overlayPack", pattern=r"^(none|neon|violet|gold)$")
    start_time: float | None = Field(default=None, alias="startTime", ge=0, allow_inf_nan=False)
    end_time: float | None = Field(default=None, alias="endTime", gt=0, allow_inf_nan=False)
    view_markers: list[ViewMarker] = Field(default_factory=list, alias="viewMarkers", max_length=100)
    auto_views: bool = Field(default=False, alias="autoViews")
    gameplay_id: str | None = Field(
        default=None, alias="gameplayId",
        pattern=r"^(?:[0-9a-f]{32}|minecraft-parkour|gta-ramps|subway-surfers)$"
    )


class GoogleCredential(BaseModel):
    credential: str = Field(max_length=8192)


class AdminLogin(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=1024)


class AdminPlanUpdate(BaseModel):
    plan: str
    billing: str = "monthly"


class AdminBanUpdate(BaseModel):
    banned: bool


class AdminLimitUpdate(BaseModel):
    max_source_minutes: int = Field(ge=1, le=240)


def _session_cookie(response: Response, user_id: str, request: Request) -> None:
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip().lower()
    response.set_cookie(
        accounts.SESSION_COOKIE, accounts.make_session(user_id), httponly=True,
        secure=scheme == "https",
        samesite="lax", max_age=60 * 60 * 24 * 14, path="/",
    )


@app.post("/api/auth/google")
def google_auth(body: GoogleCredential, request: Request, response: Response) -> dict:
    user = accounts.google_login(body.credential)
    _session_cookie(response, str(user["_id"]), request)
    return accounts._public_user(user)


@app.post("/api/admin/login")
def admin_login(body: AdminLogin, request: Request, response: Response) -> dict:
    if not config.ADMIN_EMAIL or not config.ADMIN_PASSWORD:
        raise HTTPException(503, "Administrator login is not configured.")
    now = time.time()
    address = request.client.host if request.client else "unknown"
    with _ADMIN_LOGIN_LOCK:
        recent = [t for t in _ADMIN_LOGIN_ATTEMPTS.get(address, []) if now - t < 900]
        _ADMIN_LOGIN_ATTEMPTS[address] = recent
        if len(recent) >= 5:
            raise HTTPException(429, "Too many administrator sign-in attempts. Try again in 15 minutes.")
    if len(config.ADMIN_PASSWORD) < 16:
        raise HTTPException(503, "ADMIN_PASSWORD must be at least 16 characters. Rotate and configure a strong secret.")
    if not hmac.compare_digest(body.email.strip().lower(), config.ADMIN_EMAIL) or not hmac.compare_digest(
        body.password, config.ADMIN_PASSWORD
    ):
        with _ADMIN_LOGIN_LOCK:
            _ADMIN_LOGIN_ATTEMPTS.setdefault(address, []).append(now)
        raise HTTPException(401, "Invalid administrator credentials.")
    with _ADMIN_LOGIN_LOCK:
        _ADMIN_LOGIN_ATTEMPTS.pop(address, None)
    db = accounts.mongo_db()
    user = db.users.find_one({"email": config.ADMIN_EMAIL})
    if not user:
        user = {
            "email": config.ADMIN_EMAIL, "name": "Administrator", "role": "admin", "plan": "free",
            "used": 0, "cycle": "", "banned": False,
            "created_at": datetime.now().astimezone(),
        }
        db.users.insert_one(user)
    else:
        db.users.update_one({"_id": user["_id"]}, {"$set": {"role": "admin"}})
        user["role"] = "admin"
    _session_cookie(response, str(user["_id"]), request)
    return accounts._public_user(user)


@app.post("/api/auth/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(accounts.SESSION_COOKIE, path="/", httponly=True, samesite="lax")
    return {"ok": True}


@app.get("/api/auth/me")
def auth_me(request: Request) -> dict | None:
    try:
        user = accounts.current_user(request)
    except HTTPException as exc:
        if exc.status_code == 401:
            return None
        raise
    plan = accounts.active_plan(user)
    return accounts._public_user(user) | {
        "plan": plan, "max_minutes": min(accounts.server_max_minutes(), accounts.PLANS[plan]["minutes"]),
    }


@app.get("/api/plans")
def plans() -> dict:
    return {"plans": accounts.PLANS}


@app.get("/api/gameplay-presets")
def gameplay_presets() -> list[dict[str, str | bool]]:
    root = config.STATIC_DIR / "gameplay-presets"
    return [
        {"id": key, "label": label, "available": (root / filename).is_file()}
        for key, (label, filename) in _GAMEPLAY_PRESETS.items()
    ]


@app.post("/api/gameplay-assets")
async def upload_gameplay(file: UploadFile = File(...)) -> dict[str, str]:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in _GAMEPLAY_EXTS:
        raise HTTPException(400, "Upload gameplay as MP4, MOV, MKV or WebM.")
    asset_id = uuid.uuid4().hex
    path = _GAMEPLAY_UPLOADS / f"{asset_id}{ext}"
    size = 0
    try:
        with path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > _MAX_UPLOAD_BYTES:
                    raise HTTPException(413, f"Gameplay upload exceeds {_MAX_UPLOAD_BYTES // 1024**2} MiB.")
                out.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {"id": asset_id, "name": Path(file.filename or "gameplay").name}


@app.get("/api/gameplay-assets/{asset_id}")
def get_gameplay_asset(asset_id: str) -> FileResponse:
    return FileResponse(_gameplay_asset_path(asset_id))


@app.get("/api/admin/users")
def admin_users(user: dict = Depends(accounts.admin_user)) -> list[dict]:
    users = accounts.mongo_db().users.find({}, {"email": 1, "name": 1, "role": 1, "plan": 1, "billing": 1,
                                                  "used": 1, "cycle": 1, "banned": 1})
    return [accounts._public_user(item) for item in users]


@app.patch("/api/admin/users/{email}/plan")
def admin_update_plan(email: str, body: AdminPlanUpdate, user: dict = Depends(accounts.admin_user)) -> dict:
    if body.plan not in accounts.PLANS or body.billing not in ("monthly", "yearly"):
        raise HTTPException(400, "Invalid plan or billing period.")
    result = accounts.mongo_db().users.update_one({"email": email.lower()}, {"$set": {
        "plan": body.plan, "billing": body.billing, "used": 0, "cycle": "",
        "plan_expires": datetime.now().astimezone() + timedelta(days=365 if body.billing == "yearly" else 30),
    }})
    if not result.matched_count:
        raise HTTPException(404, "User not found.")
    return {"ok": True}


@app.patch("/api/admin/users/{email}/ban")
def admin_ban_user(email: str, body: AdminBanUpdate, user: dict = Depends(accounts.admin_user)) -> dict:
    if email.lower() == config.ADMIN_EMAIL:
        raise HTTPException(400, "The administrator account cannot be banned.")
    result = accounts.mongo_db().users.update_one({"email": email.lower()}, {"$set": {"banned": body.banned}})
    if not result.matched_count:
        raise HTTPException(404, "User not found.")
    return {"ok": True}


@app.post("/api/admin/users/{email}/reset")
def admin_reset_user(email: str, user: dict = Depends(accounts.admin_user)) -> dict:
    result = accounts.mongo_db().users.update_one(
        {"email": email.lower()}, {"$set": {"used": 0, "cycle": ""}}
    )
    if not result.matched_count:
        raise HTTPException(404, "User not found.")
    return {"ok": True}


@app.put("/api/admin/settings/max-source-minutes")
def admin_update_limit(body: AdminLimitUpdate, user: dict = Depends(accounts.admin_user)) -> dict:
    accounts.mongo_db().settings.update_one(
        {"_id": "max_source_minutes"}, {"$set": {"value": body.max_source_minutes}}, upsert=True
    )
    return {"max_source_minutes": body.max_source_minutes}


def _delete_cloudinary_assets(clips: list[dict], project_assets: list[dict] | None = None) -> None:
    if os.environ.get("APP_ENV") != "production":
        return
    assets_to_delete = [
        (public_id, resource_type)
        for clip in clips
        for key, resource_type in (("video", "video"), ("thumb", "image"))
        if (public_id := (clip.get("cloudinary") or {}).get(key))
    ]
    assets_to_delete.extend(
        (asset["public_id"], asset["resource_type"])
        for asset in project_assets or []
        if asset and asset.get("public_id") and asset.get("resource_type")
    )
    if not assets_to_delete:
        return
    if not config.CLOUDINARY_URL:
        raise HTTPException(503, "Cloudinary storage is not configured.")
    import cloudinary
    import cloudinary.uploader

    cloudinary.config(url=config.CLOUDINARY_URL, secure=True)
    for public_id, resource_type in assets_to_delete:
        try:
            result = cloudinary.uploader.destroy(
                public_id, resource_type=resource_type, type="authenticated", invalidate=True,
            )
        except Exception as exc:
            raise HTTPException(502, "Could not delete the clip from Cloudinary. Please retry.") from exc
        if result.get("result") not in ("ok", "not found"):
            raise HTTPException(502, "Cloudinary did not confirm clip deletion. Please retry.")


def _upload_project_assets(job_id: str, source_path: Path, gameplay_path: Path, words: list) -> dict:
    if not config.CLOUDINARY_URL:
        raise RuntimeError("Source storage is not configured. Set CLOUDINARY_URL.")
    import cloudinary
    import cloudinary.uploader

    cloudinary.config(url=config.CLOUDINARY_URL, secure=True)
    assets: list[dict] = []
    try:
        source_asset = cloudinary.uploader.upload(
            str(source_path), resource_type="video", type="authenticated",
            public_id=f"reelcraft/{job_id}/project/source", overwrite=True,
        )
        assets.append({"public_id": source_asset["public_id"], "resource_type": "video"})
        transcript_path = source_path.parent / "source_words.json"
        transcript_path.write_text(json.dumps([asdict(word) for word in words]), encoding="utf-8")
        transcript_asset = cloudinary.uploader.upload(
            str(transcript_path), resource_type="raw", type="authenticated",
            public_id=f"reelcraft/{job_id}/project/source_words", format="json", overwrite=True,
        )
        assets.append({"public_id": transcript_asset["public_id"], "resource_type": "raw"})
        gameplay_asset = None
        if gameplay_path.resolve() != source_path.resolve():
            uploaded_gameplay = cloudinary.uploader.upload(
                str(gameplay_path), resource_type="video", type="authenticated",
                public_id=f"reelcraft/{job_id}/project/gameplay", overwrite=True,
            )
            gameplay_asset = {"public_id": uploaded_gameplay["public_id"], "resource_type": "video"}
            assets.append(gameplay_asset)
        return {
            "source_asset": assets[0] | {"format": source_asset["format"]},
            "transcript_asset": assets[1] | {"format": "json"},
            "gameplay_asset": gameplay_asset,
            "source_video_url": f"/api/jobs/{job_id}/editor/source",
        }
    except Exception:
        for asset in assets:
            cloudinary.uploader.destroy(
                asset["public_id"], resource_type=asset["resource_type"],
                type="authenticated", invalidate=True,
            )
        raise


_JOB_ID = re.compile(r"[0-9a-f]{10}")  # uuid4().hex[:10], see _new_job


def _job_dir(job_id: str) -> Path:
    """A job's folder. Job IDs come from URLs, so anything that isn't exactly a
    generated ID is refused before it can become part of a file path."""
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        raise ValueError("Not a valid job ID.")
    # Belt and braces: resolve the path and confirm it is still inside the jobs folder.
    root = os.path.realpath(config.JOBS_DIR)
    path = os.path.realpath(os.path.join(root, job_id))
    if not path.startswith(root + os.sep):
        raise ValueError("Not a valid job ID.")
    return Path(path)


def _save(job: dict) -> None:
    d = _job_dir(job["id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "job.json.tmp"
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(d / "job.json")
    accounts.persist_job(job)


def _update(job_id: str, **fields) -> None:
    with _lock:
        job = _jobs[job_id]
        job.update(fields)
        _save(job)


def _recover_interrupted_job(job: dict) -> None:
    recovered = bool(job.pop("moment_creating", None))
    for clip in job.get("clips") or []:
        recovered |= bool(clip.pop("exporting", None))
    if job.get("status") not in ("queued", "running"):
        if recovered:
            _save(job)
        return
    job["status"] = "error"
    job["error"] = "Processing was interrupted when the server restarted. Start a new job to try again."
    reserved = int(job.get("quota_reserved", 0))
    remaining = reserved - len(job.get("clips") or [])
    if not job.get("quota_refunded") and remaining > 0:
        accounts.refund_quota(job, remaining)
        job["quota_refunded"] = True
    _save(job)


def _read_clip_editor_state(job_dir: Path, clip: dict) -> dict | None:
    editor_file = Path(str(clip.get("editor_file") or "")).name
    if not re.fullmatch(r"clip_[0-9]{2,}\.editor\.json", editor_file):
        return None
    path = job_dir / editor_file
    try:
        state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else clip.get("editor_state")
    except (OSError, json.JSONDecodeError):
        return None
    return state if isinstance(state, dict) else None


def _recover_legacy_editor_metadata(job: dict) -> bool:
    job_id = str(job.get("id") or "")
    if not _JOB_ID.fullmatch(job_id):
        return False
    job_dir = _job_dir(job_id)
    if not (any(job_dir.glob("source.*")) or job.get("source_asset")):
        return False

    changed = False
    for clip in job.get("clips") or []:
        state = _read_clip_editor_state(job_dir, clip)
        if not state or not isinstance(state.get("words"), list):
            continue
        options = clip.get("editor_options") or state.get("options")
        if not isinstance(options, dict):
            continue
        if clip.get("editor_options") is None:
            clip["editor_options"] = options
            changed = True
        if clip.get("editor_state") is None:
            clip["editor_state"] = state
            changed = True
        if clip.get("editor_words") is None:
            clip["editor_words"] = state["words"]
            changed = True
        if clip.get("project_state") is None:
            clip["project_state"] = {
                "sourceVideoUrl": job.get("source_video_url") or f"/api/jobs/{job_id}/editor/source",
                "startTime": clip.get("start"),
                "endTime": clip.get("end"),
                "facecamCrop": options.get("facecam_crop"),
                "gameCrop": options.get("game_crop"),
                "layoutType": options.get("layout_mode", "stacked"),
                "captionStyle": options.get("caption_style", "karaoke"),
                "captionY": options.get("caption_y", .625),
                "overlayPack": options.get("overlay_pack", "none"),
            }
            changed = True
        if not clip.get("edit_ready"):
            clip["edit_ready"] = True
            changed = True
    return changed


def _load_existing() -> None:
    for f in config.JOBS_DIR.glob("*/job.json"):
        try:
            job = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not _JOB_ID.fullmatch(str(job.get("id", ""))):
            continue  # not a job this app created
        _recover_interrupted_job(job)
        if _recover_legacy_editor_metadata(job):
            _save(job)
        _jobs[job["id"]] = job


_load_existing()


def _clock(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def friendly_error(exc: BaseException) -> str:
    """Turn a pipeline exception (often raw yt-dlp output) into a message for the page."""
    text = _ANSI.sub("", str(exc)).strip()
    text = re.sub(r"^ERROR:\s*", "", text)
    low = text.lower()
    if "getaddrinfo" in low or "failed to resolve" in low or "connection refused" in low or "timed out" in low:
        return "Couldn't reach YouTube. Check your internet connection and try again."
    if "429" in low or "too many requests" in low:
        return "YouTube is limiting requests from your connection right now. Wait a few minutes and try again."
    if "could not find chrome cookies database" in low:
        return (
            "macOS is blocking access to Chrome's cookie database. Grant Full Disk Access to the app running "
            "ReelCraft in System Settings > Privacy & Security > Full Disk Access, then quit and restart it. "
            "Or upload the video file instead."
        )
    if "sign in to confirm you're not a bot" in low or "sign in to confirm you’re not a bot" in low:
        return (
            "YouTube requires sign-in verification for this video. If you're signed in to YouTube in Chrome, "
            "add YTDLP_COOKIES_FROM_BROWSER=chrome to your local .env file and restart ReelCraft. "
            "Otherwise, download the video yourself and upload the file."
        )
    text = re.sub(r"^\[\w+\]\s*[\w-]+:\s*", "", text)  # drop yt-dlp's "[youtube] <id>: " prefix
    return text or type(exc).__name__


def _render_bounds(
    clip_start: float,
    clip_end: float,
    words: list,
    duration: float | None,
    range_start: float | None = None,
    range_end: float | None = None,
) -> tuple[float, float]:
    """Pad a clip slightly so its first word isn't cut and the moment can land:
    run on into the pause after the last word (a laugh, a reaction, engine
    noise), never past the video or outside a requested From/To range."""
    start = max(0.0, clip_start - 0.15)
    next_word = next((w.start for w in words if w.start >= clip_end - 0.05), None)
    tail = 1.5 if next_word is None else max(0.3, min(1.5, next_word - clip_end - 0.1))
    end = clip_end + tail
    if duration:
        end = min(end, duration)
    if range_start is not None:
        start = max(start, range_start)
    if range_end is not None:
        end = min(end, range_end)
    return round(start, 3), round(end, 3)


def _run(job_id: str, req: JobRequest) -> None:
    workdir = _job_dir(job_id)

    last = {"pct": -1.0, "msg": ""}

    def progress(pct: float, message: str) -> None:
        pct = round(min(pct, 99), 1)
        # the download hook fires many times a second; don't rewrite job.json each time
        if message == last["msg"] and abs(pct - last["pct"]) < 1:
            return
        last.update(pct=pct, msg=message)
        _update(job_id, progress=pct, message=message)

    try:
        _update(job_id, status="running")
        job_meta = _jobs[job_id]
        upload = job_meta.get("upload")
        plan = accounts.PLANS.get(job_meta.get("plan", "free"), accounts.PLANS["free"])
        max_seconds = min(accounts.server_max_minutes(), plan["minutes"]) * 60
        if upload:
            path = next(workdir.glob("source.*"))
            src = source.from_local_file(path, workdir, progress, title=Path(upload).stem,
                                         max_duration_seconds=max_seconds)
        else:
            src = source.download(req.url, workdir, progress, max_duration_seconds=max_seconds)
        _update(job_id, title=src.title, duration=src.duration, transcript_source=src.transcript_source)
        gameplay = _job_gameplay_path(workdir, job_meta) if req.layout == "gameplay" else None
        if gameplay:
            job_meta["source_video_url"] = f"/api/jobs/{job_id}/editor/source"
            transcript_path = workdir / "source_words.json"
            transcript_path.write_text(json.dumps([asdict(word) for word in src.words]), encoding="utf-8")
            if os.environ.get("APP_ENV") == "production" and not job_meta.get("source_asset"):
                job_meta.update(_upload_project_assets(job_id, src.video_path, gameplay, src.words))
                with _lock:
                    _save(job_meta)

        progress(42, "Finding the best moments")
        sentences = selector.within(selector.to_sentences(src.words), req.start_time, req.end_time)
        clips, method, warning = selector.select(
            sentences, src.title, req.clip_count, req.min_len, req.max_len, progress, prompt=req.prompt
        ) if sentences else ([], "basic", None)
        if not clips:
            ranged = req.start_time is not None or req.end_time is not None
            where = (
                f"between {_clock(req.start_time or 0)} and "
                f"{_clock(req.end_time) if req.end_time is not None else 'the end'} of this video"
                if ranged else "in this video"
            )
            raise RuntimeError(
                f"No stretch of speech between {req.min_len} and {req.max_len} seconds was found {where}."
            )
        _update(job_id, selection=method, warning=warning)

        done: list[dict] = []
        for i, clip in enumerate(clips):
            progress(45 + 54 * i / len(clips), f"Rendering clip {i + 1} of {len(clips)}")
            start, end = _render_bounds(
                clip.start, clip.end, src.words, src.duration, req.start_time, req.end_time
            )
            name = f"clip_{i + 1:02d}"
            keep = trim.plan(src.video_path, src.words, start, end) if req.trim_pauses else None
            editor_options = (
                render.default_studio_options(src.video_path, start, end, req.panel_order) if gameplay else None
            )
            clip_words = [word for word in src.words if word.end > start and word.start < end]
            info = render.render_clip(
                src.video_path, src.words, start, end, workdir, name,
                style=req.style, layout=req.layout, hook=clip.hook if req.hook else None, aspect=req.aspect,
                keep=keep, gameplay=gameplay, editor_options=editor_options, panel_order=req.panel_order,
            )
            if gameplay:
                editor_state = {
                    "start": start, "end": end, "keep": keep, "style": req.style,
                    "hook": clip.hook if req.hook else None,
                    "words": [asdict(word) for word in clip_words],
                    "gameplay_id": req.gameplay_id,
                    "panel_order": req.panel_order,
                    "options": editor_options,
                }
                (workdir / f"{name}.editor.json").write_text(json.dumps(editor_state), encoding="utf-8")
            video_path = workdir / f"{name}.mp4"
            thumb_path = workdir / f"{name}.jpg"
            if os.environ.get("APP_ENV") == "production":
                if not config.CLOUDINARY_URL:
                    raise RuntimeError("Clip storage is not configured. Set CLOUDINARY_URL.")
                import cloudinary
                import cloudinary.utils
                import cloudinary.uploader

                cloudinary.config(url=config.CLOUDINARY_URL, secure=True)
                remote = None
                thumb = None
                try:
                    remote = cloudinary.uploader.upload(
                        str(video_path), resource_type="video", type="authenticated",
                        folder=f"reelcraft/{job_id}", use_filename=True,
                    )
                    thumb = cloudinary.uploader.upload(
                        str(thumb_path), resource_type="image", type="authenticated",
                        folder=f"reelcraft/{job_id}", use_filename=True,
                    )
                    video_url = cloudinary.utils.cloudinary_url(
                        remote["public_id"], resource_type="video", type="authenticated",
                        sign_url=True, secure=True, format="mp4",
                    )[0]
                    thumb_url = cloudinary.utils.cloudinary_url(
                        thumb["public_id"], resource_type="image", type="authenticated",
                        sign_url=True, secure=True, format="jpg",
                    )[0]
                except Exception:
                    for asset, resource_type in ((remote, "video"), (thumb, "image")):
                        if asset and asset.get("public_id"):
                            cloudinary.uploader.destroy(
                                asset["public_id"], resource_type=resource_type, type="authenticated",
                                invalidate=True,
                            )
                    raise
                video_path.unlink(missing_ok=True)
                thumb_path.unlink(missing_ok=True)
            else:
                video_url, thumb_url = f"/media/{job_id}/{name}.mp4", f"/media/{job_id}/{name}.jpg"
            done.append(
                asdict(clip)
                | {
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "length": round(info.get("length", end - start), 1),
                    "video": video_url,
                    "thumb": thumb_url,
                    "cloudinary": (
                        {"video": remote["public_id"], "thumb": thumb["public_id"]}
                        if os.environ.get("APP_ENV") == "production" else None
                    ),
                    "layout": info["layout"],
                    "aspect": req.aspect,
                    "edit_ready": bool(gameplay),
                    "editor_file": f"{name}.editor.json" if gameplay else None,
                    "editor_state": editor_state if gameplay else None,
                    "gameplay_id": req.gameplay_id if gameplay else None,
                    "panel_order": req.panel_order if gameplay else None,
                    "editor_options": editor_options,
                    "editor_words": [asdict(word) for word in clip_words] if gameplay else None,
                    "project_state": ({
                        "sourceVideoUrl": job_meta.get("source_video_url"),
                        "startTime": round(start, 2),
                        "endTime": round(end, 2),
                        "facecamCrop": editor_options["facecam_crop"],
                        "gameCrop": editor_options["game_crop"],
                        "gameFitMode": editor_options["game_fit_mode"],
                        "layoutType": editor_options["layout_mode"],
                        "captionStyle": editor_options["caption_style"],
                        "captionY": editor_options["caption_y"],
                        "overlayPack": editor_options["overlay_pack"],
                    } if editor_options else None),
                }
            )
            _update(job_id, clips=list(done))

        if not gameplay:
            src.video_path.unlink(missing_ok=True)  # the source is large; clips are what matter
            for leftover in workdir.glob("source.*"):
                leftover.unlink(missing_ok=True)
        reserved = int(job_meta.get("quota_reserved", 0))
        if reserved > len(done):
            accounts.refund_quota(job_meta, reserved - len(done))
            _update(job_id, quota_refunded=True)
        _update(job_id, status="done", progress=100, message="Done")
    except Exception as exc:
        traceback.print_exc()
        job_meta = _jobs.get(job_id, {})
        if not job_meta.get("quota_refunded") and job_meta.get("quota_reserved"):
            refund = int(job_meta["quota_reserved"]) - len(job_meta.get("clips") or [])
            if refund > 0:
                try:
                    accounts.refund_quota(job_meta, refund)
                    _update(job_id, quota_refunded=True)
                except Exception:
                    traceback.print_exc()
        _update(job_id, status="error", error=friendly_error(exc)[:500])
    finally:
        if os.environ.get("APP_ENV") == "production" and not _jobs.get(job_id, {}).get("editor_enabled"):
            shutil.rmtree(workdir, ignore_errors=True)


@app.get("/api/status")
def status() -> dict:
    return {
        "ai": config.ai_provider(),
        "auth_enabled": False,
        "max_source_minutes": accounts.server_max_minutes(),
        "plans": accounts.PLANS,
        "missing": config.missing_tools(),
        "model": {
            "gemini": config.GEMINI_MODEL,
            "claude": config.CLAUDE_MODEL,
            "ollama": f"{config.OLLAMA_MODEL} (local)",
        }.get(config.ai_provider()),
        "styles": {k: v["label"] for k, v in render.STYLES.items()},
        "gameplay_presets": gameplay_presets(),
        "style_looks": {
            k: {"font": v["font"], "active": v["css"], "upper": v["upper"], "width": v["cw"],
                "reveal": bool(v.get("reveal"))} for k, v in render.STYLES.items()
        },
    }


@app.get("/health")
def health() -> dict:
    if os.environ.get("APP_ENV") == "production":
        accounts.mongo_db().command("ping")
    return {"ok": True}


def _check_options(req: JobRequest) -> None:
    if req.min_len >= req.max_len:
        raise HTTPException(400, "Minimum length must be shorter than maximum length.")
    if req.style not in render.STYLES:
        raise HTTPException(400, "Unknown caption style.")
    if req.layout not in ("auto", "fill", "fit", "split", "gameplay"):
        raise HTTPException(400, "Unknown layout.")
    if req.layout == "gameplay":
        if req.aspect != "9:16":
            raise HTTPException(400, "Split-Screen + Editor is available only in 9:16.")
        if req.panel_order not in ("gameplay-top", "facecam-top"):
            raise HTTPException(400, "Choose a valid split-screen panel order.")
        if req.gameplay_id:
            _gameplay_asset_path(req.gameplay_id)
    if req.start_time is not None and req.end_time is not None and req.end_time <= req.start_time:
        raise HTTPException(400, "The 'To' time must be after the 'From' time.")
    if req.aspect not in render.ASPECTS:
        raise HTTPException(400, "Unknown aspect ratio.")


def _plan_request(req: JobRequest, user: dict) -> tuple[JobRequest, str, int]:
    plan_key = accounts.active_plan(user)
    plan = accounts.PLANS[plan_key]
    max_minutes = min(accounts.server_max_minutes(), plan["minutes"])
    return req, plan_key, max_minutes


def _new_job(req: JobRequest, job_id: str | None = None, **extra) -> dict:
    job_id = job_id or uuid.uuid4().hex[:10]
    if req.layout == "gameplay" and req.gameplay_id:
        workdir = _job_dir(job_id)
        workdir.mkdir(parents=True, exist_ok=True)
        asset = _gameplay_asset_path(req.gameplay_id)
        target = workdir / f"gameplay{asset.suffix.lower()}"
        shutil.copyfile(asset, target)
        if re.fullmatch(r"[0-9a-f]{32}", req.gameplay_id or ""):
            asset.unlink(missing_ok=True)
    options = req.model_dump(exclude={"url"})
    if req.gameplay_id is None:
        options.pop("gameplay_id", None)
    if req.layout != "gameplay":
        options.pop("panel_order", None)
    job = {
        "id": job_id, "url": req.url.strip(), "status": "queued", "progress": 0, "message": "Waiting to start",
        "title": None, "clips": [], "error": None, "warning": None, "selection": None,
        "created": time.time(), "options": options,
        "editor_enabled": req.layout == "gameplay",
    } | extra
    with _lock:
        _jobs[job_id] = job
        _save(job)
    _pool.submit(_run, job_id, req)
    return job


@app.post("/api/jobs")
def create_job(req: JobRequest, user: dict = Depends(accounts.current_user)) -> dict:
    if not _YT.match(req.url.strip()):
        raise HTTPException(400, "That doesn't look like a YouTube link.")
    _check_options(req)
    req, plan_key, _ = _plan_request(req, user)
    reservation = accounts.reserve_quota(user, req.clip_count)
    if reservation["plan"] != plan_key:
        accounts.refund_quota(
            {"owner_id": str(user["_id"]), "plan": reservation["plan"],
             "quota_period": datetime.now(timezone.utc).strftime("%Y-%m")},
            req.clip_count,
        )
        raise HTTPException(409, "Your plan changed. Reload the page and try again.")
    period = datetime.now(timezone.utc).strftime("%Y-%m")
    job_id = uuid.uuid4().hex[:10]
    try:
        return _new_job(req, job_id, owner_id=str(user["_id"]), plan=plan_key, quota_period=period,
                        quota_reserved=req.clip_count)
    except Exception:
        _jobs.pop(job_id, None)
        if config.MONGODB_URI and str(user["_id"]) != "test-user":
            accounts.job_store().delete_one({"id": job_id, "owner_id": str(user["_id"])})
        shutil.rmtree(_job_dir(job_id), ignore_errors=True)
        accounts.refund_quota(
            {"owner_id": str(user["_id"]), "plan": plan_key, "quota_period": period}, req.clip_count
        )
        raise


_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
_MAX_UPLOAD_BYTES = 500 * 1024**2


@app.post("/api/jobs/upload")
async def upload_job(
    file: UploadFile = File(...),
    clip_count: int = Form(5),
    min_len: int = Form(30),
    max_len: int = Form(60),
    style: str = Form("yellow"),
    layout: str = Form("auto"),
    hook: bool = Form(True),
    prompt: str = Form(""),
    start_time: float | None = Form(None),
    end_time: float | None = Form(None),
    aspect: str = Form("9:16"),
    trim_pauses: bool = Form(True),
    panel_order: str = Form("gameplay-top"),
    gameplay_id: str | None = Form(None),
    user: dict = Depends(accounts.current_user),
) -> dict:
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    if ext not in _VIDEO_EXTS:
        raise HTTPException(400, "Please upload a video file: mp4, mov, mkv or webm.")
    try:
        req = JobRequest(url="", clip_count=clip_count, min_len=min_len, max_len=max_len,
                         style=style, layout=layout, hook=hook,
                         prompt=prompt, start_time=start_time, end_time=end_time, aspect=aspect,
                         trim_pauses=trim_pauses, gameplay_id=gameplay_id, panel_order=panel_order)
    except ValidationError as exc:
        raise HTTPException(422, str(exc)) from None
    _check_options(req)
    req, plan_key, _ = _plan_request(req, user)
    job_id = uuid.uuid4().hex[:10]
    d = _job_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with open(d / f"source{ext}", "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > _MAX_UPLOAD_BYTES:
                    raise HTTPException(413, f"File is too large (limit {_MAX_UPLOAD_BYTES // 1024**2} MiB).")
                out.write(chunk)
    except BaseException:  # includes a cancelled/interrupted upload
        shutil.rmtree(d, ignore_errors=True)
        raise
    try:
        reservation = accounts.reserve_quota(user, req.clip_count)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    if reservation["plan"] != plan_key:
        period = datetime.now(timezone.utc).strftime("%Y-%m")
        accounts.refund_quota(
            {"owner_id": str(user["_id"]), "plan": reservation["plan"], "quota_period": period},
            req.clip_count,
        )
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(409, "Your plan changed. Reload the page and try again.")
    period = datetime.now(timezone.utc).strftime("%Y-%m")
    try:
        return _new_job(req, job_id, upload=name, owner_id=str(user["_id"]), plan=plan_key,
                        quota_period=period, quota_reserved=req.clip_count)
    except Exception:
        _jobs.pop(job_id, None)
        if config.MONGODB_URI and str(user["_id"]) != "test-user":
            accounts.job_store().delete_one({"id": job_id, "owner_id": str(user["_id"])})
        shutil.rmtree(d, ignore_errors=True)
        accounts.refund_quota(
            {"owner_id": str(user["_id"]), "plan": plan_key, "quota_period": period}, req.clip_count
        )
        raise


@app.get("/api/jobs/{job_id}/zip")
def download_zip(job_id: str, user: dict = Depends(accounts.current_user)) -> FileResponse:
    with _lock:
        job = _jobs.get(job_id)
        if not job and config.MONGODB_URI:
            job = accounts.job_store().find_one({"id": job_id})
            if job:
                job.pop("_id", None)
                _recover_interrupted_job(job)
                if _recover_legacy_editor_metadata(job):
                    _save(job)
                _jobs[job_id] = job
        # Copy the list: a clip can be deleted while the zip is being built.
        clips = list(job.get("clips") or []) if job else []
    if not job:
        raise HTTPException(404, "Job not found.")
    accounts.user_job(user, job)
    if any(clip.get("edit_ready") for clip in clips):
        raise HTTPException(409, "Export each split-screen clip in the editor before downloading.")
    d = _job_dir(job_id)
    files = [d / Path(c["video"]).name for c in clips if str(c.get("video", "")).startswith("/media/")]
    files = [f for f in files if f.is_file()]
    if not files and clips and os.environ.get("APP_ENV") == "production":
        import requests

        fd, tmp = tempfile.mkstemp(suffix=".zip", dir=config.DATA_DIR)
        os.close(fd)
        try:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
                for i, clip in enumerate(clips, 1):
                    response = requests.get(clip["video"], stream=True, timeout=(10, 90))
                    response.raise_for_status()
                    with tempfile.NamedTemporaryFile(dir=config.DATA_DIR, suffix=".mp4") as item:
                        for chunk in response.iter_content(1024 * 1024):
                            if chunk:
                                item.write(chunk)
                        item.flush()
                        z.write(item.name, f"clip_{i:02d}.mp4")
        except Exception as exc:
            os.unlink(tmp)
            raise HTTPException(502, "Could not retrieve clips from cloud storage.") from exc
        title = re.sub(r'[\\/:*?"<>|]+', "", job.get("title") or "clips").strip()[:80] or "clips"
        return FileResponse(tmp, media_type="application/zip", filename=f"{title}.zip",
                            background=BackgroundTask(os.unlink, tmp))
    if not files:
        raise HTTPException(409, "This video has no finished clips yet.")
    # Build in a throwaway file (outside the served /media tree) and delete it once sent,
    # so a download doesn't leave a second copy of every clip on disk.
    fd, tmp = tempfile.mkstemp(suffix=".zip", dir=config.DATA_DIR)
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for f in files:
                try:
                    z.write(f, f.name)
                except FileNotFoundError:
                    continue  # deleted from another tab while zipping
    except BaseException:
        os.unlink(tmp)
        raise
    title = re.sub(r'[\\/:*?"<>|]+', "", job.get("title") or "clips").strip()[:80] or "clips"
    return FileResponse(tmp, media_type="application/zip", filename=f"{title}.zip",
                        background=BackgroundTask(os.unlink, tmp))


@app.get("/api/jobs/{job_id}/clips/{index}/download")
def download_clip(job_id: str, index: int, user: dict = Depends(accounts.current_user)) -> Response:
    with _lock:
        job = _jobs.get(job_id)
        if not job and config.MONGODB_URI:
            job = accounts.job_store().find_one({"id": job_id})
            if job:
                job.pop("_id", None)
                _recover_interrupted_job(job)
                if _recover_legacy_editor_metadata(job):
                    _save(job)
                _jobs[job_id] = job
        if not job:
            raise HTTPException(404, "Video job not found.")
        accounts.user_job(user, job)
        clips = job.get("clips") or []
        if not 0 <= index < len(clips):
            raise HTTPException(404, "Clip not found.")
        clip = clips[index]
        if clip.get("edit_ready") and not clip.get("exported"):
            raise HTTPException(409, "Export this split-screen clip in the editor before downloading.")
        video_url = str(clip.get("video") or "")
        filename = re.sub(r'[\\/:*?"<>|]+', "", str(clip.get("title") or "clip")).strip()[:80] or "clip"
        filename += ".mp4"
    if video_url.startswith("/media/"):
        path = _job_dir(job_id) / Path(video_url).name
        if not path.is_file():
            raise HTTPException(404, "Clip media not found.")
        return FileResponse(path, media_type="video/mp4", filename=filename)
    if not video_url.startswith("https://res.cloudinary.com/"):
        raise HTTPException(404, "Clip media not found.")
    import requests

    remote = None
    try:
        remote = requests.get(video_url, stream=True, timeout=(10, 90))
        remote.raise_for_status()
    except requests.RequestException as exc:
        if remote is not None:
            remote.close()
        raise HTTPException(502, "Could not retrieve this clip from cloud storage.") from exc

    def content():
        try:
            yield from remote.iter_content(chunk_size=1024 * 1024)
        finally:
            remote.close()

    headers = {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}"}
    if remote.headers.get("content-length"):
        headers["Content-Length"] = remote.headers["content-length"]
    return StreamingResponse(content(), media_type="video/mp4", headers=headers)


@app.get("/api/jobs")
def list_jobs(user: dict = Depends(accounts.current_user)) -> list[dict]:
    if config.MONGODB_URI and str(user["_id"]) != "test-user":
        saved = list(accounts.job_store().find(
            {} if user.get("role") == "admin" else {"owner_id": str(user["_id"])}
        ))
        with _lock:
            for job in saved:
                job_id = job["id"]
                if job_id in _jobs:
                    continue
                job.pop("_id", None)
                _recover_interrupted_job(job)
                _jobs[job_id] = job
    visible = [j for j in _jobs.values() if user.get("role") == "admin" or j.get("owner_id") == str(user["_id"])]
    return sorted(visible, key=lambda j: -j["created"])


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, user: dict = Depends(accounts.current_user)) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if not job and config.MONGODB_URI:
            job = accounts.job_store().find_one({"id": job_id})
            if job:
                job.pop("_id", None)
                _recover_interrupted_job(job)
                _jobs[job_id] = job
    if not job:
        raise HTTPException(404, "Job not found.")
    accounts.user_job(user, job)
    return job


def _full_editor_source(job_id: str, job: dict) -> Path:
    if job["status"] in ("queued", "running"):
        raise HTTPException(409, "Wait until clip generation has finished before editing.")
    clips = job.get("clips") or []
    if not any(clip.get("edit_ready") for clip in clips):
        raise HTTPException(404, "This clip is not available in the editor.")
    workdir = _job_dir(job_id)
    source_path = _job_source_path(workdir, job)
    try:
        return render.browser_preview(source_path, workdir, name=f"editor-source-{job_id}.mp4")
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(503, str(error)) from error


@app.get("/api/jobs/{job_id}/editor/source")
def job_editor_source(job_id: str, user: dict = Depends(accounts.current_user)) -> FileResponse:
    job = get_job(job_id, user)
    return FileResponse(_full_editor_source(job_id, job))


@app.get("/api/jobs/{job_id}/clips/{index}/editor/source")
def editor_source(job_id: str, index: int, user: dict = Depends(accounts.current_user)) -> FileResponse:
    job = get_job(job_id, user)
    clips = job.get("clips") or []
    if not 0 <= index < len(clips) or not clips[index].get("edit_ready"):
        raise HTTPException(404, "This clip is not available in the editor.")
    return FileResponse(_full_editor_source(job_id, job))


@app.post("/api/jobs/{job_id}/clips/moments")
def create_manual_moment(
    job_id: str, body: ManualMomentRequest, user: dict = Depends(accounts.current_user)
) -> dict:
    job = get_job(job_id, user)
    if job["status"] != "done" or not job.get("editor_enabled"):
        raise HTTPException(409, "Wait for generation to finish and open an editable clip first.")
    if job.get("duration") and body.end_time > float(job["duration"]):
        raise HTTPException(422, "The selected moment extends past the source video.")
    with _lock:
        if job.get("moment_creating"):
            raise HTTPException(409, "Another manual clip is already being created.")
        if any(clip.get("exporting") for clip in job.get("clips", [])):
            raise HTTPException(409, "Wait until the current clip export finishes.")
        job["moment_creating"] = True
        existing = next((clip for clip in job.get("clips", []) if clip.get("edit_ready")), None)
        if not existing:
            job.pop("moment_creating", None)
            raise HTTPException(409, "No editable clip is available to copy studio settings from.")

    workdir = _job_dir(job_id)
    existing_numbers = [
        int(match.group(1))
        for clip in job.get("clips", [])
        if (match := re.fullmatch(r"clip_([0-9]+)\.editor\.json", str(clip.get("editor_file") or "")))
    ]
    output_name = f"clip_{max(existing_numbers, default=0) + 1:02d}"
    output_video = workdir / f"{output_name}.mp4"
    output_thumb = workdir / f"{output_name}.jpg"
    remote_assets = []
    try:
        source_video = _job_source_path(workdir, job)
        current_state = existing.get("editor_state") or {}
        options = current_state.get("options") or existing.get("editor_options") or render.default_studio_options(
            source_video, body.start_time, body.end_time, existing.get("panel_order", "gameplay-top"),
        )
        gameplay_id = existing.get("gameplay_id")
        gameplay = source_video if gameplay_id is None else _job_gameplay_path(workdir, job)
        all_words = _job_source_words(workdir, job, existing.get("editor_words") or [])
        words = [
            source.Word(**word) for word in all_words
            if word["end"] > body.start_time and word["start"] < body.end_time
        ]
        keep = trim.plan(source_video, words, body.start_time, body.end_time) if job.get("options", {}).get("trim_pauses") else None
        style = current_state.get("style", job.get("options", {}).get("style", "yellow"))
        hook = current_state.get("hook")
        panel_order = existing.get("panel_order", "gameplay-top")
        info = render.render_clip(
            source_video, words, body.start_time, body.end_time, workdir, output_name,
            style=style, layout="gameplay", hook=hook, aspect="9:16", keep=keep,
            gameplay=gameplay, editor_options=options, panel_order=panel_order,
        )
        editor_state = {
            "start": body.start_time, "end": body.end_time, "keep": keep,
            "style": style, "hook": hook,
            "words": [asdict(word) for word in words],
            "gameplay_id": gameplay_id, "panel_order": panel_order, "options": options,
        }
        editor_file = f"{output_name}.editor.json"
        (workdir / editor_file).write_text(json.dumps(editor_state), encoding="utf-8")
        if os.environ.get("APP_ENV") == "production":
            if not config.CLOUDINARY_URL:
                raise HTTPException(503, "Clip storage is not configured. Set CLOUDINARY_URL.")
            import cloudinary
            import cloudinary.utils
            import cloudinary.uploader

            cloudinary.config(url=config.CLOUDINARY_URL, secure=True)
            video_asset = cloudinary.uploader.upload(
                str(output_video), resource_type="video", type="authenticated",
                folder=f"reelcraft/{job_id}", use_filename=True,
            )
            remote_assets.append((video_asset["public_id"], "video"))
            thumb_asset = cloudinary.uploader.upload(
                str(output_thumb), resource_type="image", type="authenticated",
                folder=f"reelcraft/{job_id}", use_filename=True,
            )
            remote_assets.append((thumb_asset["public_id"], "image"))
            video_url = cloudinary.utils.cloudinary_url(
                video_asset["public_id"], resource_type="video", type="authenticated",
                sign_url=True, secure=True, format="mp4",
            )[0]
            thumb_url = cloudinary.utils.cloudinary_url(
                thumb_asset["public_id"], resource_type="image", type="authenticated",
                sign_url=True, secure=True, format="jpg",
            )[0]
            output_video.unlink(missing_ok=True)
            output_thumb.unlink(missing_ok=True)
            cloudinary_data = {"video": video_asset["public_id"], "thumb": thumb_asset["public_id"]}
        else:
            video_url, thumb_url = f"/media/{job_id}/{output_name}.mp4", f"/media/{job_id}/{output_name}.jpg"
            cloudinary_data = None

        title = " ".join(word.text for word in words[:8]).strip() or "Manual clip"
        new_clip = {
            "title": title, "hook": hook, "score": 50, "reason": "Manually selected moment.",
            "description": title, "hashtags": [], "start": round(body.start_time, 2),
            "end": round(body.end_time, 2), "length": round(info.get("length", body.end_time - body.start_time), 1),
            "video": video_url, "thumb": thumb_url, "cloudinary": cloudinary_data,
            "layout": "gameplay", "aspect": _studio_aspect(options.get("layout_mode", "stacked"), source_video),
            "edit_ready": True,
            "editor_file": editor_file, "editor_state": editor_state, "gameplay_id": gameplay_id,
            "panel_order": panel_order, "editor_options": options,
            "editor_words": [asdict(word) for word in words],
            "project_state": {
                "sourceVideoUrl": job.get("source_video_url") or f"/api/jobs/{job_id}/editor/source",
                "startTime": round(body.start_time, 2), "endTime": round(body.end_time, 2),
                "facecamCrop": options["facecam_crop"], "gameCrop": options["game_crop"],
                "gameFitMode": options.get("game_fit_mode", "fill"),
                "layoutType": options["layout_mode"], "captionStyle": options["caption_style"],
                "captionY": options["caption_y"], "overlayPack": options["overlay_pack"],
            },
        }
        with _lock:
            job["clips"].append(new_clip)
            job.pop("moment_creating", None)
            _save(job)
        return {"index": len(job["clips"]) - 1, "clip": new_clip}
    except Exception:
        for public_id, resource_type in remote_assets:
            try:
                import cloudinary.uploader
                cloudinary.uploader.destroy(
                    public_id, resource_type=resource_type, type="authenticated", invalidate=True,
                )
            except Exception:
                traceback.print_exc()
        output_video.unlink(missing_ok=True)
        output_thumb.unlink(missing_ok=True)
        with _lock:
            job.pop("moment_creating", None)
            _save(job)
        raise


@app.get("/api/jobs/{job_id}/editor/words")
def editor_words(
    job_id: str, clip_index: int | None = None, user: dict = Depends(accounts.current_user)
) -> list[dict]:
    job = get_job(job_id, user)
    clips = job.get("clips") or []
    if clip_index is not None:
        if not 0 <= clip_index < len(clips) or not clips[clip_index].get("edit_ready"):
            raise HTTPException(404, "This clip is not available in the editor.")
        clip = clips[clip_index]
        state = _read_clip_editor_state(_job_dir(job_id), clip) or clip.get("editor_state") or {}
        fallback = clip.get("editor_words")
        if fallback is None:
            fallback = state.get("words", [])
    else:
        fallback = next(
            (clip.get("editor_words") or [] for clip in clips if clip.get("editor_words") is not None), []
        )
    return _job_source_words(_job_dir(job_id), job, fallback)


@app.post("/api/jobs/{job_id}/clips/{index}/editor/reframe")
def editor_auto_reframe(
    job_id: str, index: int, body: ManualMomentRequest, user: dict = Depends(accounts.current_user)
) -> dict:
    job = get_job(job_id, user)
    clips = job.get("clips") or []
    if not 0 <= index < len(clips) or not clips[index].get("edit_ready"):
        raise HTTPException(404, "This clip is not available in the editor.")
    if job.get("duration") and body.end_time > float(job["duration"]):
        raise HTTPException(422, "The selected range extends past the source video.")
    options = render.default_studio_options(
        _job_source_path(_job_dir(job_id), job), body.start_time, body.end_time,
        clips[index].get("panel_order", "gameplay-top"),
    )
    return {
        "facecamCrop": options["facecam_crop"],
        "gameCrop": options["game_crop"],
    }


@app.get("/api/jobs/{job_id}/clips/{index}/editor/gameplay")
def editor_gameplay(
    job_id: str, index: int, source_video: bool = False, user: dict = Depends(accounts.current_user)
) -> FileResponse:
    job = get_job(job_id, user)
    if job["status"] in ("queued", "running"):
        raise HTTPException(409, "Wait until clip generation has finished before editing.")
    clips = job.get("clips") or []
    if not 0 <= index < len(clips) or not clips[index].get("edit_ready"):
        raise HTTPException(404, "This clip is not available in the editor.")
    workdir = _job_dir(job_id)
    if source_video:
        path = _full_editor_source(job_id, job)
    else:
        path = _job_gameplay_path(workdir, job)
    return FileResponse(path)


@app.post("/api/jobs/{job_id}/clips/{index}/export")
def export_edited_clip(
    job_id: str, index: int, body: ClipExportRequest, user: dict = Depends(accounts.current_user)
) -> dict:
    job = get_job(job_id, user)
    if job["status"] in ("queued", "running"):
        raise HTTPException(409, "Wait until clip generation has finished before exporting.")
    with _lock:
        if job.get("moment_creating"):
            raise HTTPException(409, "Wait until the manual clip is finished.")
        clips = job.get("clips") or []
        if not 0 <= index < len(clips) or not clips[index].get("edit_ready"):
            raise HTTPException(404, "This clip is not available in the editor.")
        clip = clips[index]
        if clip.get("exporting"):
            raise HTTPException(409, "This clip is already being exported.")
        clip["exporting"] = True
        _save(job)

    workdir = _job_dir(job_id)
    output_video = None
    output_thumb = None
    new_remote = []
    new_project_remote = []
    staged_gameplay = None
    staged_asset = None
    try:
        editor_file = Path(str(clip.get("editor_file") or "")).name
        if not editor_file.endswith(".editor.json"):
            raise HTTPException(409, "Editor data is missing for this clip.")
        name = editor_file.removesuffix(".editor.json")
        if not re.fullmatch(r"clip_[0-9]{2,}", name):
            raise HTTPException(409, "Editor data is invalid for this clip.")
        output_name = f"{name}.export"
        output_video = workdir / f"{output_name}.mp4"
        output_thumb = workdir / f"{output_name}.jpg"
        editor_path = workdir / editor_file
        try:
            edit = json.loads(editor_path.read_text(encoding="utf-8")) if editor_path.is_file() else clip.get("editor_state")
        except (OSError, json.JSONDecodeError) as error:
            raise HTTPException(409, "Saved editor state could not be read.") from error
        if not isinstance(edit, dict):
            raise HTTPException(409, "Editor data is missing for this clip.")
        selected_id = body.gameplay_id if "gameplay_id" in body.model_fields_set else edit.get("gameplay_id")
        current_gameplay = _job_gameplay_path(workdir, job)
        source_video = _job_source_path(workdir, job)
        if selected_id is None:
            gameplay = source_video
        elif selected_id == edit.get("gameplay_id"):
            gameplay = current_gameplay
        else:
            asset = _gameplay_asset_path(selected_id)
            staged_asset = asset if asset.parent == _GAMEPLAY_UPLOADS else None
            staged_gameplay = workdir / f"gameplay.new{asset.suffix.lower()}"
            shutil.copyfile(asset, staged_gameplay)
            gameplay = staged_gameplay
        fallback_words = edit.get("words") or []
        all_words = _job_source_words(workdir, job, fallback_words)
        start = body.start_time if body.start_time is not None else float(edit["start"])
        end = body.end_time if body.end_time is not None else float(edit["end"])
        if end <= start or (job.get("duration") and end > float(job["duration"])):
            raise HTTPException(422, "Choose a valid source-video range for this clip.")
        words = [source.Word(**word) for word in all_words if word["end"] > start and word["start"] < end]
        keep = trim.plan(source_video, words, start, end) if job.get("options", {}).get("trim_pauses") else None
        options = body.model_dump(exclude={"gameplay_id", "start_time", "end_time"}, exclude_none=True)
        panel_order = "facecam-top" if body.layout_order == "facecam-top" else "gameplay-top"
        info = render.render_clip(
            source_video, words, start, end,
            workdir, output_name, style=edit["style"], layout="gameplay",
            hook=edit.get("hook"), aspect="9:16", keep=keep,
            gameplay=gameplay, editor_options=options, panel_order=panel_order,
        )

        if os.environ.get("APP_ENV") == "production":
            if not config.CLOUDINARY_URL:
                raise HTTPException(503, "Clip storage is not configured. Set CLOUDINARY_URL.")
            import cloudinary
            import cloudinary.utils
            import cloudinary.uploader

            cloudinary.config(url=config.CLOUDINARY_URL, secure=True)
            video_asset = cloudinary.uploader.upload(
                str(output_video), resource_type="video", type="authenticated",
                folder=f"reelcraft/{job_id}", use_filename=True,
            )
            new_remote.append((video_asset["public_id"], "video"))
            thumb_asset = cloudinary.uploader.upload(
                str(output_thumb), resource_type="image", type="authenticated",
                folder=f"reelcraft/{job_id}", use_filename=True,
            )
            new_remote.append((thumb_asset["public_id"], "image"))
            video_url = cloudinary.utils.cloudinary_url(
                video_asset["public_id"], resource_type="video", type="authenticated",
                sign_url=True, secure=True, format="mp4",
            )[0]
            thumb_url = cloudinary.utils.cloudinary_url(
                thumb_asset["public_id"], resource_type="image", type="authenticated",
                sign_url=True, secure=True, format="jpg",
            )[0]
            old_gameplay_asset = job.get("gameplay_asset")
            new_gameplay_asset = old_gameplay_asset
            if selected_id is None:
                new_gameplay_asset = None
            elif staged_gameplay:
                gameplay_asset = cloudinary.uploader.upload(
                    str(staged_gameplay), resource_type="video", type="authenticated",
                    public_id=f"reelcraft/{job_id}/project/gameplay-{uuid.uuid4().hex}",
                )
                new_gameplay_asset = {
                    "public_id": gameplay_asset["public_id"],
                    "resource_type": "video",
                    "format": gameplay_asset["format"],
                }
                new_project_remote.append((gameplay_asset["public_id"], "video"))
            if old_gameplay_asset and old_gameplay_asset != new_gameplay_asset:
                _delete_cloudinary_assets([], [old_gameplay_asset])
            _delete_cloudinary_assets([clip])
            clip.update(
                video=video_url, thumb=thumb_url,
                cloudinary={"video": video_asset["public_id"], "thumb": thumb_asset["public_id"]},
            )
            job["gameplay_asset"] = new_gameplay_asset
            if output_video:
                output_video.unlink(missing_ok=True)
            if output_thumb:
                output_thumb.unlink(missing_ok=True)
        else:
            final_video = workdir / f"{name}.mp4"
            final_thumb = workdir / f"{name}.jpg"
            output_video.replace(final_video)
            output_thumb.replace(final_thumb)
            clip.update(video=f"/media/{job_id}/{name}.mp4", thumb=f"/media/{job_id}/{name}.jpg")
            if selected_id is None:
                job["gameplay_asset"] = None

        if staged_gameplay:
            for existing_gameplay in workdir.glob("gameplay.*"):
                existing_gameplay.unlink(missing_ok=True)
            staged_gameplay.replace(workdir / f"gameplay{staged_gameplay.suffix}")
            if staged_asset:
                staged_asset.unlink(missing_ok=True)
        edit["start"] = start
        edit["end"] = end
        edit["keep"] = keep
        edit["words"] = [asdict(word) for word in words]
        edit["gameplay_id"] = selected_id
        edit["panel_order"] = panel_order
        edit["options"] = options
        editor_path.write_text(json.dumps(edit), encoding="utf-8")
        clip["editor_state"] = edit
        clip["start"] = round(start, 2)
        clip["end"] = round(end, 2)
        clip["length"] = round(info.get("length", end - start), 1)
        clip["aspect"] = _studio_aspect(options.get("layout_mode", "stacked"), source_video)
        clip["editor_words"] = [asdict(word) for word in words]
        clip["edit_ready"] = True
        clip["exported"] = True
        clip["gameplay_id"] = selected_id
        clip["panel_order"] = panel_order
        clip["editor_options"] = options
        clip["project_state"] = {
            "sourceVideoUrl": job.get("source_video_url") or f"/api/jobs/{job_id}/editor/source",
            "startTime": round(start, 2),
            "endTime": round(end, 2),
            "facecamCrop": options["facecam_crop"],
            "gameCrop": options["game_crop"],
            "gameFitMode": options["game_fit_mode"],
            "layoutType": options["layout_mode"],
            "captionStyle": options["caption_style"],
            "captionY": options["caption_y"],
            "overlayPack": options["overlay_pack"],
        }
        clip.pop("exporting", None)
        with _lock:
            job["editor_enabled"] = True
            _save(job)
        return {"ok": True}
    except Exception:
        if new_remote:
            for public_id, resource_type in new_remote:
                try:
                    import cloudinary.uploader
                    cloudinary.uploader.destroy(
                        public_id, resource_type=resource_type, type="authenticated", invalidate=True,
                    )
                except Exception:
                    traceback.print_exc()
        if new_project_remote:
            for public_id, resource_type in new_project_remote:
                try:
                    import cloudinary.uploader
                    cloudinary.uploader.destroy(
                        public_id, resource_type=resource_type, type="authenticated", invalidate=True,
                    )
                except Exception:
                    traceback.print_exc()
        if output_video:
            output_video.unlink(missing_ok=True)
        if output_thumb:
            output_thumb.unlink(missing_ok=True)
        if staged_gameplay:
            staged_gameplay.unlink(missing_ok=True)
        clip.pop("exporting", None)
        with _lock:
            _save(job)
        raise


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str, user: dict = Depends(accounts.current_user)) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        accounts.user_job(user, job)
        if job["status"] in ("queued", "running") or job.get("moment_creating") or any(
            clip.get("exporting") for clip in job.get("clips", [])
        ):
            raise HTTPException(409, "This video is still processing.")
        clips = list(job.get("clips") or [])
    _delete_cloudinary_assets(
        clips,
        [job.get(key) for key in ("source_asset", "gameplay_asset", "transcript_asset")],
    )
    with _lock:
        if _jobs.get(job_id) is not job:
            raise HTTPException(409, "This video changed while it was being deleted. Please retry.")
        del _jobs[job_id]
        if config.MONGODB_URI and str(user["_id"]) != "test-user":
            accounts.job_store().delete_one({"id": job_id, "owner_id": str(user["_id"])})
    shutil.rmtree(_job_dir(job_id), ignore_errors=True)
    return {"ok": True}


@app.delete("/api/jobs/{job_id}/clips/{index}")
def delete_clip(job_id: str, index: int, user: dict = Depends(accounts.current_user)) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        accounts.user_job(user, job)
        clips = job.get("clips") or []
        if not 0 <= index < len(clips):
            raise HTTPException(404, "Clip not found.")
        if job["status"] in ("queued", "running") or job.get("moment_creating") or clips[index].get("exporting"):
            raise HTTPException(409, "This video is still processing.")
        clip = clips[index]
    _delete_cloudinary_assets([clip])
    with _lock:
        current = _jobs.get(job_id)
        if current is not job or index >= len(job.get("clips") or []) or job["clips"][index].get("video") != clip.get("video"):
            raise HTTPException(409, "This clip changed while it was being deleted. Please retry.")
        clips = job.get("clips") or []
        clips.pop(index)
        _save(job)
    d = _job_dir(job_id)
    for url in (clip.get("video"), clip.get("thumb")):
        if url and str(url).startswith("/media/"):
            (d / Path(url).name).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/media/{job_id}/{filename}")
def media_file(job_id: str, filename: str, user: dict = Depends(accounts.current_user)) -> FileResponse:
    job = _jobs.get(job_id)
    if not job and config.MONGODB_URI:
        job = accounts.job_store().find_one({"id": job_id})
        if job:
            job.pop("_id", None)
            _recover_interrupted_job(job)
            _jobs[job_id] = job
    accounts.user_job(user, job)
    if Path(filename).name != filename:
        raise HTTPException(404, "Media not found.")
    path = _job_dir(job_id) / filename
    if not path.is_file():
        raise HTTPException(404, "Media not found.")
    return FileResponse(path)


app.mount("/fonts", StaticFiles(directory=render.FONTS_DIR), name="fonts")


@app.get("/")
def index():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/admin")
@app.get("/admin/login")
def admin_page() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "admin.html")
