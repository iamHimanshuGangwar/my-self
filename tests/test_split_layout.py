"""Gaming / stream layout: facecam on top, gameplay below."""
import random
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from app import main, render
from app.source import Word

# Measured on a real 1920x1080 stream recording: cut-out facecam bottom-left.
STREAM_CAM = (0.153, 0.676, 0.123, 0.219)


def _samples(box, n=90, hit_rate=0.5, jitter=0.02, seed=1):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        if rnd.random() < hit_rate:
            cx, cy, w, h = box
            out.append((i / 3, (cx + rnd.uniform(-jitter, jitter), cy + rnd.uniform(-jitter, jitter), w, h)))
        else:
            out.append((i / 3, None))
    return out


# ---------- detecting a facecam ----------

def test_steady_face_in_a_corner_is_a_facecam():
    cam = render.facecam_from_faces(_samples(STREAM_CAM, hit_rate=0.45))
    assert cam is not None
    assert abs(cam[0] - 0.153) < 0.02 and abs(cam[1] - 0.676) < 0.02


def test_centred_talking_head_is_not_a_facecam():
    assert render.facecam_from_faces(_samples((0.5, 0.4, 0.2, 0.35), hit_rate=0.9)) is None


def test_rare_face_is_not_a_facecam():
    assert render.facecam_from_faces(_samples(STREAM_CAM, hit_rate=0.1)) is None


def test_face_moving_around_is_not_a_facecam():
    assert render.facecam_from_faces(_samples(STREAM_CAM, hit_rate=0.9, jitter=0.25)) is None


def test_big_face_is_not_a_facecam():
    assert render.facecam_from_faces(_samples((0.2, 0.5, 0.35, 0.6), hit_rate=0.9)) is None


def test_track_samples_from_boxes_keep_the_size_filter():
    boxes = [(0.0, (0.5, 0.5, 0.2, 0.3)), (0.3, (0.1, 0.9, 0.03, 0.05)), (0.6, None)]
    assert render.track_samples(boxes) == [(0.0, 0.5), (0.3, None), (0.6, None)]


def test_track_samples_follow_the_largest_of_several_faces():
    frame = [(0.2, 0.7, 0.10, 0.2), (0.6, 0.4, 0.25, 0.4)]
    assert render.track_samples([(0.0, frame), (0.3, [])]) == [(0.0, 0.6), (0.3, None)]


def test_facecam_found_even_when_a_bigger_face_is_on_screen():
    """Reaction/gameplay streams: a big face in the content (a character, a
    video being watched) moves around while the small facecam stays put."""
    rnd = random.Random(7)
    frames = []
    for i in range(90):
        faces = [(rnd.uniform(0.35, 0.8), rnd.uniform(0.2, 0.6), 0.25, 0.4)]  # big, wandering
        if rnd.random() < 0.5:
            faces.append((0.153 + rnd.uniform(-0.01, 0.01), 0.676 + rnd.uniform(-0.01, 0.01), 0.123, 0.219))
        frames.append((i / 3, faces))
    cam = render.facecam_from_faces(frames)
    assert cam is not None
    assert abs(cam[0] - 0.153) < 0.02 and abs(cam[1] - 0.676) < 0.02


# ---------- split geometry ----------

def _check_rect(rect, src_w, src_h):
    x, y, w, h = rect
    assert all(v % 2 == 0 for v in rect), rect
    assert x >= 0 and y >= 0 and w > 0 and h > 0
    assert x + w <= src_w and y + h <= src_h


def test_split_geometry_for_stream_recording():
    g = render.split_layout(1920, 1080, STREAM_CAM, 1080, 1920)
    _check_rect(g["cam"], 1920, 1080)
    _check_rect(g["game"], 1920, 1080)
    assert g["top_h"] + g["bottom_h"] == 1920
    assert g["top_h"] % 2 == 0 and g["bottom_h"] % 2 == 0
    # crops have the same shape as the panels they fill, so nothing is stretched
    cx, cy, cw, ch = g["cam"]
    assert abs(cw / ch - 1080 / g["top_h"]) < 0.02
    gx, gy, gw, gh = g["game"]
    assert abs(gw / gh - 1080 / g["bottom_h"]) < 0.02
    # the facecam itself is inside the top crop
    face_x, face_y = 0.153 * 1920, 0.676 * 1080
    assert cx <= face_x <= cx + cw and cy <= face_y <= cy + ch
    # gameplay crop is pushed past the facecam instead of showing it twice
    assert gx >= 0.153 * 1920


def test_split_geometry_with_facecam_on_the_right():
    g = render.split_layout(1920, 1080, (0.85, 0.7, 0.12, 0.22), 1080, 1920)
    _check_rect(g["cam"], 1920, 1080)
    gx, _, gw, _ = g["game"]
    assert gx + gw <= 0.85 * 1920  # gameplay ends before the facecam


def test_no_split_when_gameplay_crop_cannot_avoid_the_facecam():
    # 4:3 source, facecam too far inward: any gameplay crop would show it again
    assert render.split_layout(1440, 1080, (0.29, 0.5, 0.2, 0.3), 1080, 1920) is None


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_seam_progress_render_preserves_pause_trimmed_audio(tmp_path):
    source = tmp_path / "source-with-audio.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=c=black:s=640x360:r=24:d=2", "-f", "lavfi", "-i",
        "sine=frequency=440:duration=2", "-shortest", "-c:v", "libx264",
        "-preset", "ultrafast", "-c:a", "aac", str(source),
    ], check=True)
    options = {
        "facecam_crop": {"x": 0, "y": 0, "w": .84375, "h": 1},
        "game_crop": {"x": .49375, "y": 0, "w": .50625, "h": 1},
        "layout_mode": "stacked", "layout_order": "game-top",
        "show_captions": False, "lock_crop_ratio": True,
        "progress_bar_enabled": True, "progress_bar_color": "#00ff00",
    }

    render.render_clip(
        source, [], 0, 2, tmp_path, "trimmed-progress", layout="gameplay",
        gameplay=source, editor_options=options, keep=[(0, .7), (1, 2)],
    )

    streams = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
        "-of", "csv=p=0", str(tmp_path / "trimmed-progress.mp4"),
    ], capture_output=True, text=True, check=True).stdout.splitlines()
    assert streams == ["video", "audio"]


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_render_falls_back_when_split_is_impossible(tmp_path):
    src = tmp_path / "narrow.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=960x720:rate=30",
                    "-c:v", "libx264", "-preset", "ultrafast", str(src)], check=True)
    info = render.render_clip(src, [], 0, 2, tmp_path, "clip", layout="split", facecam=(0.29, 0.5, 0.2, 0.3))
    assert info["layout"] != "split"


def test_split_geometry_small_source():
    g = render.split_layout(854, 480, STREAM_CAM, 1080, 1920)
    _check_rect(g["cam"], 854, 480)
    _check_rect(g["game"], 854, 480)


def test_hook_can_be_placed_on_the_seam_instead_of_over_the_face():
    ass = render.build_ass([], 0, 10, "yellow", hook="Watch this", hook_top=768)
    hook_style = next(ln for ln in ass.splitlines() if ln.startswith("Style: Hook"))
    margin_v = int(hook_style.split(",")[-2])
    assert 680 <= margin_v <= 768  # the banner straddles the line between facecam and gameplay


def test_hook_position_unchanged_by_default():
    hook_style = next(ln for ln in render.build_ass([], 0, 10, "yellow", hook="x").splitlines()
                      if ln.startswith("Style: Hook"))
    assert hook_style.endswith(",90,90,230,1")


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_default_editor_boxes_match_720_and_1200_pixel_panels(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=c=black:s=640x360:r=24:d=1", "-c:v", "libx264", "-preset", "ultrafast",
        str(source),
    ], check=True)
    monkeypatch.setattr(render, "detect_faces", lambda *args: [])
    options = render.default_studio_options(source, 0, 1)
    face = render._normalized_crop_rect(640, 360, options["facecam_crop"])
    assert abs(face[2] / face[3] - 1080 / 720) < .02
    assert options["game_crop"] == {"x": 0.05, "y": 0.0, "w": 0.9, "h": 1.0}
    assert options["game_fit_mode"] == "fit"


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_wide_game_crop_fits_full_width_over_blurred_background(tmp_path):
    source = tmp_path / "wide-game.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=red:s=640x720:r=24:d=1",
        "-f", "lavfi", "-i", "color=c=blue:s=640x720:r=24:d=1",
        "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]",
        "-c:v", "libx264", "-preset", "ultrafast", str(source),
    ], check=True)
    render.render_clip(
        source, [], 0, 1, tmp_path, "wide-fit", layout="gameplay", gameplay=source,
        editor_options={
            "facecam_crop": {"x": 0, "y": 0, "w": .84375, "h": 1},
            "game_crop": {"x": .05, "y": 0, "w": .9, "h": 1},
            "game_fit_mode": "fit",
            "layout_mode": "stacked", "layout_order": "game-top",
            "lock_crop_ratio": True, "show_captions": False,
            "progress_bar_enabled": False,
        },
    )
    output = tmp_path / "wide-fit.mp4"
    assert render._probe_size(output) == (1080, 1920)

    def rgb_at(x, y):
        frame = subprocess.run([
            "ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(output),
            "-frames:v", "1", "-vf", f"crop=2:2:{x}:{y}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], capture_output=True, check=True).stdout
        return tuple(frame[:3])

    red = rgb_at(200, 500)
    blue = rgb_at(880, 500)
    blurred_background = rgb_at(100, 100)
    assert red[0] > red[2] * 2
    assert blue[2] > blue[0] * 2
    assert max(blurred_background) > 80


# ---------- API ----------

def test_api_accepts_split_layout(monkeypatch):
    monkeypatch.setattr(main._pool, "submit", lambda *a: None)
    monkeypatch.setattr(main, "_jobs", {})
    res = TestClient(main.app).post("/api/jobs", json={"url": "https://youtu.be/x", "layout": "split"})
    assert res.status_code == 200 and res.json()["options"]["layout"] == "split"


# ---------- real render ----------

@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_real_split_render_is_vertical(tmp_path):
    src = tmp_path / "stream.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=3:size=1280x720:rate=30",
                    "-f", "lavfi", "-i", "sine=duration=3", "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
                    str(src)], check=True)
    info = render.render_clip(src, [], 0, 3, tmp_path, "clip", layout="split", facecam=STREAM_CAM)
    assert info["layout"] == "split"
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", str(tmp_path / "clip.mp4")], capture_output=True, text=True).stdout.strip()
    assert out == "1080,1920"


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_gameplay_editor_render_is_1080x1920_and_keeps_source_audio(tmp_path):
    src = tmp_path / "source.mp4"
    gameplay = tmp_path / "gameplay.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=640x480:r=24:d=2",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest", "-c:v", "libx264",
        "-preset", "ultrafast", "-c:a", "aac", str(src),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=blue:s=640x480:r=24:d=1",
        "-c:v", "libx264", "-preset", "ultrafast", str(gameplay),
    ], check=True)

    info = render.render_clip(
        src, [Word("hello", 0.1, 0.8)], 0, 1.5, tmp_path, "edited",
        layout="gameplay", gameplay=gameplay,
        editor_options={
            "facecam_crop": {"x": 0, "y": 0.167, "w": 0.75, "h": 0.666},
            "game_crop": {"x": 0.1625, "y": 0, "w": 0.675, "h": 1},
            "layout_mode": "stacked", "layout_order": "game-top",
            "caption_y": 0.5, "caption_size": 92, "caption_color": "#00ff00",
            "caption_style": "outline", "show_captions": False,
        },
    )
    output = tmp_path / "edited.mp4"
    audio = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
         "-of", "csv=p=0", str(output)], capture_output=True, text=True, check=True,
    ).stdout.split()
    assert info["layout"] == "gameplay"
    assert render._probe_size(output) == (1080, 1920)
    assert len(audio) == 1
    frame = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(output), "-frames:v", "1",
         "-vf", "scale=108:192", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    row_bytes = 108 * 3
    top = frame[:row_bytes * 96]
    bottom = frame[row_bytes * 96:]
    avg = lambda panel, channel: sum(panel[channel::3]) / (len(panel) / 3)
    assert avg(top, 2) > avg(top, 0)
    assert avg(bottom, 0) > avg(bottom, 2)

    reverse = render.render_clip(
        src, [], 0, 1, tmp_path, "reversed",
        layout="gameplay", gameplay=gameplay, panel_order="facecam-top",
    )
    assert reverse["layout"] == "gameplay"
    reversed_frame = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(tmp_path / "reversed.mp4"),
         "-frames:v", "1", "-vf", "scale=108:192", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    reversed_top = reversed_frame[:row_bytes * 96]
    reversed_bottom = reversed_frame[row_bytes * 96:]
    assert avg(reversed_top, 0) > avg(reversed_top, 2)
    assert avg(reversed_bottom, 2) > avg(reversed_bottom, 0)

    source_only = render.render_clip(
        src, [], 0, 1, tmp_path, "source_only",
        layout="gameplay", gameplay=src,
    )
    assert source_only["layout"] == "gameplay"
    assert render._probe_size(tmp_path / "source_only.mp4") == (1080, 1920)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_studio_uses_two_distinct_crops_from_the_same_source(tmp_path):
    source = tmp_path / "two-regions.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=red:s=320x360:r=24:d=1",
        "-f", "lavfi", "-i", "color=c=blue:s=320x360:r=24:d=1",
        "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]",
        "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", str(source),
    ], check=True)
    options = {
        "facecam_crop": {"x": 0, "y": 0, "w": 0.84375, "h": 1},
        "game_crop": {"x": 0.49375, "y": 0, "w": 0.50625, "h": 1},
        "layout_mode": "stacked",
        "layout_order": "facecam-top",
        "show_captions": False,
    }

    render.render_clip(
        source, [], 0, 1, tmp_path, "same-source",
        layout="gameplay", gameplay=source, editor_options=options,
    )
    frame = subprocess.run([
        "ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(tmp_path / "same-source.mp4"),
        "-frames:v", "1", "-vf", "scale=108:192", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], capture_output=True, check=True).stdout

    row_bytes = 108 * 3
    top, bottom = frame[:row_bytes * 96], frame[row_bytes * 96:]
    avg = lambda panel, channel: sum(panel[channel::3]) / (len(panel) / 3)
    assert abs(avg(top, 0) - avg(bottom, 0)) > 20
    assert abs(avg(top, 2) - avg(bottom, 2)) > 20


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_studio_layout_presets_render_their_expected_canvas_sizes(tmp_path):
    source = tmp_path / "source.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
        "testsrc=duration=1:size=640x360:rate=24", "-c:v", "libx264", "-preset", "ultrafast",
        str(source),
    ], check=True)
    expected_sizes = {
        "stacked": (1080, 1920),
        "big-facecam": (1080, 1920),
        "full-game": (1080, 1920),
        "blurred-game": (1080, 1920),
        "square-game": (1080, 1080),
        "original": (640, 360),
    }
    for mode, expected in expected_sizes.items():
        options = {
            "facecam_crop": {"x": 0, "y": 0, "w": .5, "h": 1},
            "game_crop": {"x": .5, "y": 0, "w": .5, "h": 1},
            "layout_mode": mode, "layout_order": "facecam-top",
            "lock_crop_ratio": False, "show_captions": False,
        }
        name = f"preset-{mode}"
        render.render_clip(source, [], 0, 1, tmp_path, name, layout="gameplay",
                           gameplay=source, editor_options=options)
        assert render._probe_size(tmp_path / f"{name}.mp4") == expected


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_view_markers_are_applied_as_time_based_crop_positions(tmp_path):
    source = tmp_path / "source.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
        "testsrc=duration=2:size=640x360:rate=24", "-c:v", "libx264", "-preset", "ultrafast",
        str(source),
    ], check=True)
    options = {
        "facecam_crop": {"x": 0, "y": 0, "w": .5, "h": 1},
        "game_crop": {"x": .5, "y": 0, "w": .5, "h": 1},
        "layout_mode": "stacked", "layout_order": "game-top",
        "lock_crop_ratio": False, "show_captions": False,
        "view_markers": [{
            "time": 1, "facecam_crop": {"x": .5, "y": 0, "w": .5, "h": 1},
            "game_crop": {"x": 0, "y": 0, "w": .5, "h": 1},
            "layout_order": "game-top",
        }],
    }
    render.render_clip(source, [], 0, 2, tmp_path, "marker", layout="gameplay",
                       gameplay=source, editor_options=options)
    assert render._probe_size(tmp_path / "marker.mp4") == (1080, 1920)


def test_auto_views_interpolates_between_crop_markers():
    crop = {"x": 0, "y": 0, "w": .5, "h": 1}
    markers = [{"time": 1, "game_crop": {"x": .5, "y": 0, "w": .5, "h": 1}}]

    stepped = render._view_crop_axis(crop, markers, "game_crop", "x", 640, 0, 2, False)
    interpolated = render._view_crop_axis(crop, markers, "game_crop", "x", 640, 0, 2, True)

    assert stepped == "if(lt(t,1.000),2,320)"
    assert interpolated == "if(lt(t,1.000),2+(320-2)*(t-0.000)/1.000,320)"


def test_seam_progress_filter_uses_layout_seam_and_toggle():
    options = {"layout_order": "facecam-top", "progress_bar_color": "#12aBcF"}

    facecam_top = render._seam_progress_config(options, "stacked")
    options["layout_order"] = "game-top"
    game_top = render._seam_progress_config(options, "stacked")
    disabled = render._seam_progress_config(options | {"progress_bar_enabled": False}, "stacked")

    assert facecam_top == ("12ABCF", 720)
    assert game_top == ("12ABCF", 1200)
    assert disabled is None


def test_captioned_export_uses_homebrew_ffmpeg_full_when_default_lacks_ass(tmp_path, monkeypatch):
    full_ffmpeg = tmp_path / "bin" / "ffmpeg"
    full_ffmpeg.parent.mkdir()
    full_ffmpeg.write_text("")
    monkeypatch.setattr(render.sys, "platform", "darwin")
    monkeypatch.setattr(
        render.shutil, "which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else "/opt/homebrew/bin/brew",
    )

    def fake_run(command, **kwargs):
        if command[0] == "/opt/homebrew/bin/brew":
            stdout = str(tmp_path)
        elif command[0] == "/usr/bin/ffmpeg":
            stdout = " T. drawbox V->V Draw a colored box.\n"
        else:
            stdout = " .. ass V->V Render ASS subtitles.\n"
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(render.subprocess, "run", fake_run)

    assert render._ffmpeg_with_libass() == str(full_ffmpeg)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_seam_progress_bar_fills_during_final_render(tmp_path):
    source = tmp_path / "source.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=c=black:s=640x360:r=24:d=2", "-c:v", "libx264", "-preset", "ultrafast",
        str(source),
    ], check=True)
    base_options = {
        "facecam_crop": {"x": 0, "y": 0, "w": .84375, "h": 1},
        "game_crop": {"x": .49375, "y": 0, "w": .50625, "h": 1},
        "layout_mode": "stacked", "layout_order": "facecam-top",
        "show_captions": False, "lock_crop_ratio": True,
        "progress_bar_enabled": True, "progress_bar_color": "#00ff00",
    }

    def render_layout(name, order):
        render.render_clip(
            source, [], 0, 2, tmp_path, name, layout="gameplay", gameplay=source,
            editor_options=base_options | {"layout_order": order},
        )

    render_layout("progress-facecam-top", "facecam-top")
    render_layout("progress-game-top", "game-top")

    def pixel_at(path, time, x, y):
        frame = subprocess.run([
            "ffmpeg", "-v", "error", "-ss", str(time), "-i", str(path),
            "-frames:v", "1", "-vf", f"crop=2:2:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], capture_output=True, check=True).stdout
        return tuple(frame[:3])

    def green_at(path, time, x, y):
        red, green, _ = pixel_at(path, time, x, y)
        return green > red + 30

    face_top = tmp_path / "progress-facecam-top.mp4"
    assert not green_at(face_top, 0, 20, 720)
    assert green_at(face_top, .5, 100, 720)
    assert not green_at(face_top, .5, 900, 720)
    assert green_at(face_top, 1.75, 900, 720)

    # The 14px tip remains dark inside its crisp white rim and tracks the bar at 30fps.
    red, green, blue = pixel_at(face_top, .5, 272, 720)
    assert max(red, green, blue) < 80
    red, green, blue = pixel_at(face_top, .5, 267, 720)
    assert min(red, green, blue) > 160
    red, green, blue = pixel_at(face_top, 1.75, 949, 720)
    assert max(red, green, blue) < 80

    game_top = tmp_path / "progress-game-top.mp4"
    assert green_at(game_top, .5, 100, 1200)
    red, green, blue = pixel_at(game_top, .5, 272, 1200)
    assert max(red, green, blue) < 80
