import json

from app import main


def test_interrupted_job_is_failed_and_unused_quota_marked_refunded(tmp_path, monkeypatch):
    monkeypatch.setattr(main.config, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main.config, "MONGODB_URI", "")
    job = {
        "id": "0123456789", "status": "running", "owner_id": "test-user",
        "plan": "normal", "quota_period": "2026-11", "quota_reserved": 3,
        "clips": [{"video": "kept.mp4"}], "quota_refunded": False,
    }

    main._recover_interrupted_job(job)

    assert job["status"] == "error"
    assert "server restarted" in job["error"]
    assert job["quota_refunded"] is True
    persisted = json.loads((tmp_path / "jobs" / job["id"] / "job.json").read_text())
    assert persisted["status"] == "error"


def test_restart_clears_stale_editor_activity_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(main.config, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main.config, "MONGODB_URI", "")
    job = {
        "id": "0123456789", "status": "done",
        "moment_creating": True, "clips": [{"exporting": True}],
    }

    main._recover_interrupted_job(job)

    assert "moment_creating" not in job
    assert "exporting" not in job["clips"][0]
    persisted = json.loads((tmp_path / "jobs" / job["id"] / "job.json").read_text())
    assert "exporting" not in persisted["clips"][0]


def test_legacy_saved_editor_file_restores_editable_clip(tmp_path, monkeypatch):
    monkeypatch.setattr(main.config, "JOBS_DIR", tmp_path / "jobs")
    job = {
        "id": "0123456789",
        "status": "done",
        "clips": [{
            "start": 2, "end": 5, "edit_ready": False,
            "editor_file": "clip_01.editor.json",
            "editor_options": {"facecam_crop": {"x": 0, "y": 0, "w": .5, "h": 1}},
        }],
    }
    job_dir = main._job_dir(job["id"])
    job_dir.mkdir(parents=True)
    (job_dir / "source.mp4").write_bytes(b"source")
    (job_dir / "clip_01.editor.json").write_text(json.dumps({
        "start": 2, "end": 5, "words": [{"text": "saved", "start": 2, "end": 3}],
        "options": job["clips"][0]["editor_options"],
    }))

    assert main._recover_legacy_editor_metadata(job) is True
    assert job["clips"][0]["edit_ready"] is True
    assert job["clips"][0]["editor_words"] == [{"text": "saved", "start": 2, "end": 3}]
    assert job["clips"][0]["project_state"]["startTime"] == 2
