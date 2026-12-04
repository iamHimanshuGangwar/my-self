import json

import pytest
from fastapi.testclient import TestClient

from app import accounts, main

YT = "https://www.youtube.com/watch?v=abc123"


@pytest.fixture
def client(monkeypatch):
    submitted = []
    monkeypatch.setattr(main._pool, "submit", lambda fn, *a: submitted.append(a))  # never run the pipeline
    monkeypatch.setattr(main, "_jobs", {})
    c = TestClient(main.app)
    c.submitted = submitted
    return c


def test_status_reports_styles(client):
    data = client.get("/api/status").json()
    assert set(data["styles"]) == {"yellow", "green", "beast", "anton", "bebas", "clean", "reveal"}
    look = data["style_looks"]["yellow"]
    assert look["font"] == "Arial Black" and look["upper"] is True and look["active"].startswith("#")
    assert "missing" in data
    assert data["auth_enabled"] is False
    assert data["max_source_minutes"] >= 240
    assert list(data["plans"]) == ["free"]


def test_payments_are_removed(client):
    assert client.post("/api/payments/order", json={"plan": "gold", "billing": "monthly"}).status_code == 404
    assert client.post("/api/payments/verify", json={
        "razorpay_order_id": "order_abc", "razorpay_payment_id": "pay_abc",
        "razorpay_signature": "a" * 64,
    }).status_code == 404


def test_create_job_queues_it(client):
    res = client.post("/api/jobs", json={"url": YT, "clip_count": 3})
    assert res.status_code == 200
    job = res.json()
    assert job["status"] == "queued" and job["options"]["clip_count"] == 3
    assert len(client.submitted) == 1
    assert client.get(f"/api/jobs/{job['id']}").json()["id"] == job["id"]


def test_all_features_are_preserved_on_the_server(client):
    response = client.post("/api/jobs", json={
        "url": YT, "clip_count": 8, "min_len": 15, "max_len": 30, "style": "green",
        "layout": "fit", "hook": False, "prompt": "premium feature", "start_time": 10,
        "end_time": 30, "aspect": "16:9", "trim_pauses": False,
    })

    assert response.status_code == 200
    options = response.json()["options"]
    assert options == {
        "clip_count": 8, "min_len": 15, "max_len": 30, "style": "green",
        "layout": "fit", "hook": False, "prompt": "premium feature", "start_time": 10,
        "end_time": 30, "aspect": "16:9", "trim_pauses": False,
    }


@pytest.mark.parametrize("body, message", [
    ({"url": "https://example.com/video"}, "YouTube"),
    ({"url": YT, "min_len": 60, "max_len": 30}, "shorter"),
    ({"url": YT, "style": "rainbow"}, "caption style"),
    ({"url": YT, "layout": "zoom"}, "layout"),
])
def test_create_job_rejects_bad_input(client, body, message):
    res = client.post("/api/jobs", json=body)
    assert res.status_code == 400
    assert message in res.json()["detail"]
    assert client.submitted == []


def test_clip_count_is_bounded(client):
    assert client.post("/api/jobs", json={"url": YT, "clip_count": 99}).status_code == 422


def test_short_links_are_accepted(client):
    assert client.post("/api/jobs", json={"url": "https://youtu.be/abc123"}).status_code == 200


def test_gameplay_layout_can_use_source_as_gameplay(client):
    response = client.post("/api/jobs", json={"url": YT, "layout": "gameplay"})
    assert response.status_code == 200
    assert response.json()["editor_enabled"] is True
    assert response.json()["options"]["layout"] == "gameplay"
    assert len(client.submitted) == 1


def test_gameplay_upload_is_available_to_editor(client):
    response = client.post(
        "/api/gameplay-assets",
        files={"file": ("background.mp4", b"video-data", "video/mp4")},
    )
    assert response.status_code == 200
    asset_id = response.json()["id"]
    try:
        served = client.get(f"/api/gameplay-assets/{asset_id}")
        assert served.status_code == 200
        assert served.content == b"video-data"
    finally:
        main._gameplay_asset_path(asset_id).unlink(missing_ok=True)


def test_gameplay_job_moves_uploaded_asset_into_its_workdir(client):
    uploaded = client.post(
        "/api/gameplay-assets",
        files={"file": ("background.mp4", b"video-data", "video/mp4")},
    ).json()
    job = client.post("/api/jobs", json={
        "url": YT, "layout": "gameplay", "gameplay_id": uploaded["id"], "panel_order": "facecam-top",
    })
    assert job.status_code == 200
    workdir = main._job_dir(job.json()["id"])
    try:
        assert main._job_gameplay_path(workdir).read_bytes() == b"video-data"
        assert not list(main._GAMEPLAY_UPLOADS.glob(f"{uploaded['id']}.*"))
        assert job.json()["editor_enabled"] is True
        assert job.json()["options"]["panel_order"] == "facecam-top"
    finally:
        main._jobs.pop(job.json()["id"], None)
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


def test_editor_export_rejects_out_of_range_controls(client):
    payload = {
        "facecamCrop": {"x": 0.8, "y": 0.2, "w": 0.4, "h": 0.4},
        "gameCrop": {"x": 0.2, "y": 0, "w": 0.6, "h": 1},
    }
    response = client.post("/api/jobs/00000000aa/clips/0/export", json=payload)
    assert response.status_code == 422


def test_editor_source_uses_browser_compatible_preview(client, monkeypatch):
    job = client.post("/api/jobs", json={"url": YT}).json()
    job_id = job["id"]
    workdir = main._job_dir(job_id)
    workdir.mkdir(parents=True, exist_ok=True)
    source_path = workdir / "source.mp4"
    preview_path = workdir / "editor-source.mp4"
    source_path.write_bytes(b"source")
    preview_path.write_bytes(b"browser preview")
    main._jobs[job_id].update(status="done", clips=[{"edit_ready": True, "start": 1.5, "end": 4}])
    passed = {}

    def fake_preview(source, output_dir, start=None, end=None, name="editor-source.mp4"):
        passed["source"] = source
        passed["output_dir"] = output_dir
        passed["range"] = (start, end)
        passed["name"] = name
        return preview_path

    monkeypatch.setattr(main.render, "browser_preview", fake_preview)
    try:
        response = client.get(f"/api/jobs/{job_id}/clips/0/editor/source")
        assert response.status_code == 200
        assert response.content == b"browser preview"
        assert passed == {
            "source": source_path, "output_dir": workdir, "range": (None, None),
            "name": f"editor-source-{job_id}.mp4",
        }
    finally:
        main._jobs.pop(job_id, None)
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


def test_editor_export_passes_controls_and_retains_editable_source(client, monkeypatch):
    job = client.post("/api/jobs", json={"url": YT}).json()
    job_id = job["id"]
    workdir = main._job_dir(job_id)
    workdir.mkdir(parents=True, exist_ok=True)
    source_path = workdir / "source.mp4"
    gameplay_path = workdir / "gameplay.mp4"
    source_path.write_bytes(b"source")
    gameplay_path.write_bytes(b"gameplay")
    (workdir / "clip_01.mp4").write_bytes(b"draft")
    (workdir / "clip_01.editor.json").write_text(
        '{"start":0,"end":2,"keep":null,"style":"yellow","hook":null,"words":[],'
        '"gameplay_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}',
        encoding="utf-8",
    )
    main._jobs[job_id].update(
        status="done", editor_enabled=True,
        clips=[{
            "title": "clip", "video": f"/media/{job_id}/clip_01.mp4",
            "thumb": f"/media/{job_id}/clip_01.jpg", "edit_ready": True,
            "editor_file": "clip_01.editor.json",
            "gameplay_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        }],
    )
    passed = {}

    def fake_render(*args, **kwargs):
        passed.update(kwargs["editor_options"])
        (args[4] / f"{args[5]}.mp4").write_bytes(b"final")
        (args[4] / f"{args[5]}.jpg").write_bytes(b"thumb")
        return {"layout": "gameplay", "length": 2}

    monkeypatch.setattr(main.render, "render_clip", fake_render)
    payload = {
        "facecamCrop": {"x": 0.05, "y": 0.45, "w": 0.34, "h": 0.54},
        "gameCrop": {"x": 0.18, "y": 0, "w": 0.64, "h": 1},
        "gameFitMode": "fit",
        "layoutOrder": "facecam-top",
        "layoutMode": "stacked",
        "captionStyle": "glow",
        "captionY": 0.44,
        "showCaptions": True,
        "captionSize": 110,
        "captionColor": "#00ff88",
        "progressBarEnabled": False,
        "progressBarColor": "#123abc",
        "lockCropRatio": False,
        "overlayPack": "neon",
        "startTime": 0.25,
        "endTime": 1.75,
        "viewMarkers": [{
            "time": 1, "facecamCrop": {"x": 0.1, "y": 0.4, "w": 0.3, "h": 0.5},
            "gameCrop": {"x": 0.4, "y": 0, "w": 0.6, "h": 1},
            "layoutOrder": "facecam-top",
        }],
        "autoViews": True,
        "gameplayId": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    }

    response = client.post(f"/api/jobs/{job_id}/clips/0/export", json=payload)

    assert response.status_code == 200
    assert passed == {
        "facecam_crop": payload["facecamCrop"],
        "game_crop": payload["gameCrop"],
        "game_fit_mode": "fit",
        "layout_order": "facecam-top",
        "layout_mode": "stacked",
        "caption_style": "glow",
        "caption_y": 0.44,
        "show_captions": True,
        "caption_size": 110,
        "caption_color": "#00ff88",
        "progress_bar_enabled": False,
        "progress_bar_color": "#123abc",
        "lock_crop_ratio": False,
        "overlay_pack": "neon",
        "view_markers": [{
            "time": 1, "facecam_crop": {"x": 0.1, "y": 0.4, "w": 0.3, "h": 0.5},
            "game_crop": {"x": 0.4, "y": 0, "w": 0.6, "h": 1},
            "layout_order": "facecam-top",
        }],
        "auto_views": True,
    }
    assert (workdir / "clip_01.mp4").read_bytes() == b"final"
    assert source_path.exists() and gameplay_path.exists()
    assert main._jobs[job_id]["clips"][0]["edit_ready"] is True
    assert main._jobs[job_id]["clips"][0]["exported"] is True
    assert main._jobs[job_id]["clips"][0]["start"] == 0.25
    assert main._jobs[job_id]["clips"][0]["end"] == 1.75


def test_editor_export_can_switch_back_to_the_source_video(client, monkeypatch):
    job = client.post("/api/jobs", json={"url": YT}).json()
    job_id = job["id"]
    workdir = main._job_dir(job_id)
    workdir.mkdir(parents=True, exist_ok=True)
    source_path = workdir / "source.mp4"
    source_path.write_bytes(b"source")
    (workdir / "gameplay.mp4").write_bytes(b"uploaded gameplay")
    (workdir / "clip_01.mp4").write_bytes(b"draft")
    (workdir / "clip_01.editor.json").write_text(
        '{"start":0,"end":2,"keep":null,"style":"yellow","hook":null,"words":[],'
        '"gameplay_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}',
        encoding="utf-8",
    )
    main._jobs[job_id].update(
        status="done", editor_enabled=True,
        clips=[{
            "title": "clip", "video": f"/media/{job_id}/clip_01.mp4",
            "thumb": f"/media/{job_id}/clip_01.jpg", "edit_ready": True,
            "editor_file": "clip_01.editor.json",
            "gameplay_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        }],
    )
    passed = {}

    def fake_render(*args, **kwargs):
        passed["gameplay"] = kwargs["gameplay"]
        (args[4] / f"{args[5]}.mp4").write_bytes(b"final")
        (args[4] / f"{args[5]}.jpg").write_bytes(b"thumb")
        return {"layout": "gameplay", "length": 2}

    monkeypatch.setattr(main.render, "render_clip", fake_render)
    response = client.post(
        f"/api/jobs/{job_id}/clips/0/export",
        json={
            "facecamCrop": {"x": 0.05, "y": 0.45, "w": 0.34, "h": 0.54},
            "gameCrop": {"x": 0.18, "y": 0, "w": 0.64, "h": 1},
            "gameplayId": None,
        },
    )

    assert response.status_code == 200
    assert passed["gameplay"] == source_path
    assert main._jobs[job_id]["clips"][0]["gameplay_id"] is None


def test_editor_words_uses_the_selected_legacy_clip_when_full_transcript_is_missing(
    client, tmp_path, monkeypatch,
):
    monkeypatch.setattr(main.config, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main.config, "MONGODB_URI", "")
    job = client.post("/api/jobs", json={"url": YT}).json()
    job_id = job["id"]
    workdir = main._job_dir(job_id)
    workdir.mkdir(parents=True, exist_ok=True)
    clips = []
    expected = []
    for index in range(2):
        words = [{"text": f"clip{index}", "start": index, "end": index + .5}]
        editor_file = f"clip_{index + 1:02d}.editor.json"
        (workdir / editor_file).write_text(json.dumps({"words": words}))
        clips.append({
            "edit_ready": True, "editor_file": editor_file, "editor_words": None,
        })
        expected.append(words)
    main._jobs[job_id].update(status="done", clips=clips)

    response = client.get(f"/api/jobs/{job_id}/editor/words?clip_index=1")

    assert response.status_code == 200
    assert response.json() == expected[1]


def test_manual_moment_creates_a_persisted_editable_clip(client, monkeypatch):
    job = client.post("/api/jobs", json={"url": YT}).json()
    job_id = job["id"]
    workdir = main._job_dir(job_id)
    workdir.mkdir(parents=True, exist_ok=True)
    source_path = workdir / "source.mp4"
    source_path.write_bytes(b"source")
    options = {
        "facecam_crop": {"x": 0.1, "y": 0.4, "w": 0.3, "h": 0.5},
        "game_crop": {"x": 0.4, "y": 0, "w": 0.6, "h": 1},
        "layout_mode": "stacked", "layout_order": "game-top",
        "caption_style": "karaoke", "caption_y": .625, "caption_size": 92,
        "caption_color": "#FFF600", "show_captions": True,
        "lock_crop_ratio": False, "overlay_pack": "none",
    }
    main._jobs[job_id].update(
        status="done", duration=20, editor_enabled=True, options={"trim_pauses": False},
        clips=[{
            "title": "Original", "start": 0, "end": 2, "edit_ready": True,
            "editor_file": "clip_01.editor.json",
            "gameplay_id": None, "panel_order": "gameplay-top", "editor_options": options,
            "editor_words": [],
            "editor_state": {"start": 0, "end": 2, "words": [], "style": "yellow",
                             "hook": None, "gameplay_id": None, "options": options},
        }],
    )

    def fake_render(*args, **kwargs):
        (args[4] / f"{args[5]}.mp4").write_bytes(b"moment")
        (args[4] / f"{args[5]}.jpg").write_bytes(b"thumb")
        return {"layout": "gameplay", "length": 5}

    monkeypatch.setattr(main.render, "render_clip", fake_render)
    response = client.post(
        f"/api/jobs/{job_id}/clips/moments", json={"startTime": 5, "endTime": 10}
    )

    assert response.status_code == 200
    assert response.json()["index"] == 1
    new_clip = main._jobs[job_id]["clips"][1]
    assert new_clip["start"] == 5 and new_clip["end"] == 10
    assert new_clip["edit_ready"] is True
    assert new_clip["editor_state"]["options"] == options
    assert (workdir / "clip_02.mp4").read_bytes() == b"moment"


def test_auto_reframe_uses_the_selected_source_range(client, monkeypatch):
    job = client.post("/api/jobs", json={"url": YT}).json()
    job_id = job["id"]
    workdir = main._job_dir(job_id)
    workdir.mkdir(parents=True, exist_ok=True)
    source_path = workdir / "source.mp4"
    source_path.write_bytes(b"source")
    main._jobs[job_id].update(
        status="done", duration=20,
        clips=[{"edit_ready": True, "panel_order": "facecam-top"}],
    )
    passed = {}

    def fake_defaults(video, start, end, order):
        passed.update(video=video, start=start, end=end, order=order)
        return {
            "facecam_crop": {"x": .1, "y": .4, "w": .3, "h": .5},
            "game_crop": {"x": .4, "y": 0, "w": .6, "h": 1},
        }

    monkeypatch.setattr(main.render, "default_studio_options", fake_defaults)
    response = client.post(
        f"/api/jobs/{job_id}/clips/0/editor/reframe",
        json={"startTime": 3, "endTime": 12},
    )
    assert response.status_code == 200
    assert passed == {"video": source_path, "start": 3, "end": 12, "order": "facecam-top"}


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/nope").status_code == 404


def test_cannot_delete_running_job(client):
    job = client.post("/api/jobs", json={"url": YT}).json()
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 409


def test_delete_finished_job(client):
    job = client.post("/api/jobs", json={"url": YT}).json()
    main._jobs[job["id"]]["status"] = "done"
    assert client.delete(f"/api/jobs/{job['id']}").json() == {"ok": True}
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404


def _finished_job_with_clips(client, n=3):
    job = client.post("/api/jobs", json={"url": YT}).json()
    d = main._job_dir(job["id"])
    d.mkdir(parents=True, exist_ok=True)
    clips = []
    for i in range(n):
        name = f"clip_{i + 1:02d}"
        (d / f"{name}.mp4").write_bytes(b"v")
        (d / f"{name}.jpg").write_bytes(b"j")
        clips.append({"title": name, "video": f"/media/{job['id']}/{name}.mp4", "thumb": f"/media/{job['id']}/{name}.jpg"})
    main._jobs[job["id"]].update(status="done", clips=clips)
    return job["id"], d


def test_delete_one_clip_removes_it_and_its_files(client):
    job_id, d = _finished_job_with_clips(client)
    assert client.delete(f"/api/jobs/{job_id}/clips/1").json() == {"ok": True}
    titles = [c["title"] for c in client.get(f"/api/jobs/{job_id}").json()["clips"]]
    assert titles == ["clip_01", "clip_03"]
    assert not (d / "clip_02.mp4").exists() and not (d / "clip_02.jpg").exists()
    assert (d / "clip_01.mp4").exists()


def test_clip_download_uses_an_owned_attachment_response(client):
    job_id, _ = _finished_job_with_clips(client, 1)

    response = client.get(f"/api/jobs/{job_id}/clips/0/download")

    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["content-disposition"].startswith("attachment;")
    assert response.content == b"v"


def test_exported_editor_clip_can_be_downloaded(client):
    job_id, _ = _finished_job_with_clips(client, 1)
    main._jobs[job_id]["clips"][0].update(edit_ready=True, exported=True)

    response = client.get(f"/api/jobs/{job_id}/clips/0/download")

    assert response.status_code == 200
    assert response.content == b"v"


def test_editor_clip_cannot_be_downloaded_before_export(client):
    job_id, _ = _finished_job_with_clips(client, 1)
    main._jobs[job_id]["clips"][0]["edit_ready"] = True

    response = client.get(f"/api/jobs/{job_id}/clips/0/download")

    assert response.status_code == 409


def test_delete_clip_out_of_range_is_404(client):
    job_id, _ = _finished_job_with_clips(client, 1)
    assert client.delete(f"/api/jobs/{job_id}/clips/5").status_code == 404


def test_cannot_delete_clip_while_job_runs(client):
    job_id, _ = _finished_job_with_clips(client)
    main._jobs[job_id]["status"] = "running"
    assert client.delete(f"/api/jobs/{job_id}/clips/0").status_code == 409
