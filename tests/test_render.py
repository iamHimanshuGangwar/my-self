import shutil
import subprocess

import pytest

from app import render
from app.source import Word


def test_camera_holds_still_while_face_stays_in_deadzone():
    samples = [(i / 3, 0.5 + (0.02 if i % 2 else -0.02)) for i in range(30)]
    assert len(render.camera_path(samples)) == 1


def test_camera_moves_when_face_clearly_leaves():
    samples = [(i / 3, 0.3) for i in range(15)] + [(5 + i / 3, 0.75) for i in range(15)]
    keys = render.camera_path(samples)
    assert len(keys) == 2
    assert abs(keys[-1][1] - 0.75) < 0.01


def test_camera_ignores_one_frame_flicker():
    samples = [(i / 3, 0.5) for i in range(30)]
    samples[10] = (10 / 3, 0.9)
    assert len(render.camera_path(samples)) == 1


def test_camera_gives_up_when_faces_are_rare():
    samples = [(i / 3, None) for i in range(30)]
    samples[0] = (0, 0.5)
    assert render.camera_path(samples) is None


def test_crop_expression_is_clamped_to_frame():
    expr = render._crop_x_expr([(0.0, 0.0), (2.0, 1.0)], src_w=1920, crop_w=608)
    assert expr == "if(lt(t,2.00),0,1312)"


def test_editor_crop_is_even_and_stays_inside_source():
    x, y, w, h = render._crop_rect(1920, 1080, 1080, 960, 0.95, 0.9, 2.0)
    assert (x % 2, y % 2, w % 2, h % 2) == (0, 0, 0, 0)
    assert x + w <= 1920 and y + h <= 1080


def test_studio_crop_must_match_output_panel_aspect():
    render._validate_crop_aspect((0, 0, 1124, 1000), 1.125)
    with pytest.raises(ValueError, match="aspect ratio"):
        render._validate_crop_aspect((0, 0, 1000, 1000), 1.125)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_browser_preview_transcodes_av1_to_cached_h264(tmp_path):
    encoders = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True,
    ).stdout
    if "libaom-av1" not in encoders:
        pytest.skip("needs libaom-av1 encoder")
    source = tmp_path / "av1-source.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
        "-i", "color=c=red:s=320x180:r=24:d=1", "-f", "lavfi",
        "-i", "sine=frequency=440:duration=1", "-shortest", "-c:v", "libaom-av1",
        "-cpu-used", "8", "-crf", "45", "-b:v", "0", str(source),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
        "-map", "0:v:0", "-c:v", "libx264", "-an", str(tmp_path / "editor-preview.mp4"),
    ], check=True)

    preview = render.browser_preview(source, tmp_path, 0, 1)
    codec = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name", "-of", "csv=p=0", str(preview)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    audio_codec = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name", "-of", "csv=p=0", str(preview)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    assert preview.name == "editor-preview.mp4"
    assert codec == "h264"
    assert audio_codec == "aac"
    assert render._probe_size(preview) == (320, 180)
    assert render.browser_preview(source, tmp_path, 0, 1) == preview


def test_ass_highlights_one_word_at_a_time():
    words = [Word("hello", 10.0, 10.4), Word("there", 10.4, 10.8), Word("friend", 10.8, 11.2)]
    ass = render.build_ass(words, clip_start=10.0, clip_len=5.0, style_key="yellow", hook=None)
    lines = [ln for ln in ass.splitlines() if ln.startswith("Dialogue")]
    assert len(lines) == 3
    assert lines[0].startswith("Dialogue: 0,0:00:00.00,0:00:00.40,Cap")
    assert "HELLO" in lines[0] and "THERE" in lines[0]  # yellow style is upper-case


def test_ass_editor_places_caption_and_uses_highlight_color():
    ass = render.build_ass(
        [Word("hello", 0, 0.5)], 0, 1, "clean", None,
        caption_y=0.5, caption_size=92, caption_color="#00FF00",
    )
    assert "{\\pos(540,960)}" in ass
    assert "\\c&H0000FF00&" in ass


def test_ass_can_disable_word_captions():
    ass = render.build_ass(
        [Word("hello", 0, 0.5)], 0, 1, "clean", None, captions_enabled=False,
    )
    assert not any(line.startswith("Dialogue: 0,") for line in ass.splitlines())


def test_ass_adds_hook_banner():
    ass = render.build_ass([Word("hi", 0, 0.5)], 0, 10, "clean", hook="Watch this")
    assert "Hook,,0,0,0,,{\\fad(120,250)}WATCH THIS" in ass


def test_ass_escapes_override_braces():
    ass = render.build_ass([Word("{evil}", 0, 0.5)], 0, 10, "clean", hook=None)
    assert "{evil}" not in ass


def test_caption_groups_split_on_pause_and_punctuation():
    words = [Word("one", 0, 0.3), Word("two.", 0.3, 0.6), Word("three", 0.6, 0.9), Word("four", 2.0, 2.3)]
    groups = render._groups(words)
    assert [[w.text for w in g] for g in groups] == [["one", "two."], ["three"], ["four"]]
