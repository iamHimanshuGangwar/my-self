import pytest
from fastapi import HTTPException

from app import accounts


def test_signed_session_round_trip_and_tamper_detection(monkeypatch):
    monkeypatch.setattr(accounts.config, "SESSION_SECRET", "test-session-secret-" * 3)
    token = accounts.make_session("user-123")

    assert accounts.read_session(token) == "user-123"
    assert accounts.read_session(token + "x") is None


def test_session_signing_requires_a_strong_secret(monkeypatch):
    monkeypatch.setattr(accounts.config, "SESSION_SECRET", "too-short")

    with pytest.raises(HTTPException) as exc:
        accounts.make_session("user-123")

    assert exc.value.status_code == 503


def test_free_plan_has_unlimited_quota_and_all_features():
    assert accounts.PLANS["free"]["quota"] is None
    assert accounts.PLANS["free"]["period"] == "month"
    assert accounts.PLANS["free"]["minutes"] == 240
    assert list(accounts.PLANS) == ["free"]
    assert accounts.FREE_SETTINGS == {
        "clip_count": 15, "min_len": 10, "max_len": 180, "aspect": "9:16", "layout": "auto",
    }


def test_free_quota_is_unlimited(monkeypatch):
    user = {"_id": "mongo-user", "plan": "free"}
    reservation = accounts.reserve_quota(user, 15)
    assert reservation["quota"] is None
    assert reservation["used"] == 0
