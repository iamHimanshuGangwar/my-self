"""Turn a time range of the source video into a finished vertical clip:
reframe to 9:16 around the speaker, burn in animated captions, encode."""
from __future__ import annotations

import shutil
import statistics
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from . import config
from .source import Word

W, H = config.OUT_W, config.OUT_H

# Output sizes per aspect ratio; 9:16 is the default (Shorts / TikTok / Reels).
ASPECTS = {"9:16": (1080, 1920), "1:1": (1080, 1080), "16:9": (1920, 1080)}
DEFAULT_ASPECT = "9:16"

FONTS_DIR = config.ROOT / "fonts"
_PREVIEW_LOCK = threading.Lock()


def _supports_ffmpeg_filter(executable: str, filter_name: str) -> bool:
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-filters"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and any(
        len(columns := line.split(maxsplit=2)) >= 2 and columns[1] == filter_name
        for line in result.stdout.splitlines()
    )


def _ffmpeg_with_libass() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and _supports_ffmpeg_filter(ffmpeg, "ass"):
        return ffmpeg

    if sys.platform == "darwin":
        brew = shutil.which("brew")
        if brew:
            try:
                prefix = subprocess.run(
                    [brew, "--prefix", "ffmpeg-full"],
                    capture_output=True, text=True, timeout=10,
                )
            except (OSError, subprocess.TimeoutExpired):
                prefix = None
            if prefix and prefix.returncode == 0:
                full_ffmpeg = Path(prefix.stdout.strip()) / "bin" / "ffmpeg"
                if full_ffmpeg.is_file() and _supports_ffmpeg_filter(str(full_ffmpeg), "ass"):
                    return str(full_ffmpeg)

    raise RuntimeError(
        "Caption rendering requires FFmpeg with the libass 'ass' filter. "
        "On macOS, install it with `brew install ffmpeg-full`."
    )


# ASS colours are &HBBGGRR&. Fonts ship in fonts/ (SIL OFL) so captions look the
# same on every computer and work offline. "cw": average character width
# (spaces included) as a fraction of the font size, measured by rendering a
# sentence with libass; only used to size the web page preview.
# "css": colours for the web page preview (keep in step with "active").
STYLES = {
    "yellow": {"label": "Bold Yellow", "font": "Arial Black", "file": None, "size": 92,
               "active": "&H00F6FF&", "css": "#FFF600", "upper": True, "cw": 0.455, "outline": 7},
    "green": {"label": "Green Pop", "font": "Arial Black", "file": None, "size": 92,
              "active": "&H5CFF4D&", "css": "#4DFF5C", "upper": True, "cw": 0.455, "outline": 7},
    "beast": {"label": "Comic", "font": "Bangers", "file": "Bangers-Regular.ttf", "size": 150,
              "active": "&H00F6FF&", "css": "#FFF600", "upper": True, "cw": 0.2, "outline": 9},
    "anton": {"label": "Impact", "font": "Anton", "file": "Anton-Regular.ttf", "size": 140,
              "active": "&H3B3BFF&", "css": "#FF3B3B", "upper": True, "cw": 0.23, "outline": 7},
    "bebas": {"label": "Tall", "font": "Bebas Neue", "file": "BebasNeue-Regular.ttf", "size": 148,
              "active": "&HFFE600&", "css": "#00E6FF", "upper": True, "cw": 0.25, "outline": 6},
    "clean": {"label": "Clean White", "font": "Arial", "file": None, "size": 84,
              "active": "&HFFD27A&", "css": "#7AD2FF", "upper": False, "cw": 0.36, "outline": 7},
    # Modelled on OpusClip's own Shorts (studied frame by frame): words appear one
    # by one as they are spoken instead of the whole group at once, sentence case,
    # light outline, sitting at chest height rather than near the bottom.
    "reveal": {"label": "Build-up", "font": "Poppins ExtraBold", "file": "Poppins-ExtraBold.ttf", "size": 112,
               "active": "&H00E1FF&", "css": "#FFE100", "upper": False, "cw": 0.28, "outline": 4,
               "reveal": True, "v": 0.40},
}


# ---------- reframing ----------

Box = tuple[float, float, float, float]  # centre x, centre y, width, height; all 0..1 of the frame


def detect_faces(video: Path, start: float, end: float, fps: float = 3.0) -> list[tuple[float, list[Box]]]:
    """Sample the clip and return (time_in_clip, every face box found in that frame)."""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    src_w, src_h = _probe_size(video)
    fw_px = 480
    fh_px = int(src_h * fw_px / src_w) // 2 * 2
    # One ffmpeg pass piping small grey frames is far faster than seeking per sample.
    proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(video),
         "-an", "-vf", f"fps={fps},scale={fw_px}:{fh_px}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    samples: list[tuple[float, list[Box]]] = []
    frame_bytes = fw_px * fh_px
    i = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            img = np.frombuffer(buf, dtype=np.uint8).reshape(fh_px, fw_px)
            faces = cascade.detectMultiScale(img, scaleFactor=1.15, minNeighbors=6, minSize=(24, 24))
            samples.append((i / fps, [
                ((x + fw / 2) / fw_px, (y + fh / 2) / fh_px, fw / fw_px, fh / fh_px) for x, y, fw, fh in faces
            ]))
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()
    return samples


def _faces(entry) -> list[Box]:
    """A frame's faces as a list, whether given as a list, a single box or None."""
    if not entry:
        return []
    return [entry] if isinstance(entry[0], (int, float)) else list(entry)


def track_samples(boxes: list[tuple[float, list[Box] | Box | None]]) -> list[tuple[float, float | None]]:
    """Face boxes -> centre-x of the largest face per frame, for camera_path.
    A face under ~7% of frame width is a wide shot (stage, audience);
    following it gives a jumpy crop."""
    out = []
    for t, entry in boxes:
        big = [b for b in _faces(entry) if b[2] >= 0.07]
        out.append((t, max(big, key=lambda b: b[2] * b[3])[0] if big else None))
    return out


def track_faces(video: Path, start: float, end: float, fps: float = 3.0) -> list[tuple[float, float | None]]:
    """Sample the clip and return (time_in_clip, face_centre_x as 0..1 or None)."""
    return track_samples(detect_faces(video, start, end, fps))


def facecam_from_faces(boxes: list[tuple[float, list[Box] | Box | None]]) -> Box | None:
    """A streamer's facecam: a small face that stays put away from the middle of
    the frame. Every face in every frame is a candidate, so a bigger face in the
    content (a game character, a video being reacted to) can't hide it. People
    look away from the camera a lot, so a face in a quarter of the frames is
    enough. Returns the median box, or None for anything else (talking heads,
    moving people, rare detections)."""
    # small, off-centre faces only; a big or centred face is the main subject
    cands = [(i, b) for i, (_, entry) in enumerate(boxes) for b in _faces(entry)
             if b[2] <= 0.22 and not 0.3 <= b[0] <= 0.7]
    if not cands:
        return None

    def near(a: Box, b: Box, r: float) -> bool:
        return abs(a[0] - b[0]) <= r and abs(a[1] - b[1]) <= r

    # the spot where a face shows up most often...
    anchor = max((b for _, b in cands), key=lambda a: len({i for i, b in cands if near(a, b, 0.06)}))
    # ...and the one face per frame that sits there
    spot: dict[int, Box] = {}
    for i, b in cands:
        if near(anchor, b, 0.08) and i not in spot:
            spot[i] = b
    seen = list(spot.values())
    if len(seen) < max(3, 0.25 * len(boxes)):
        return None
    if statistics.pstdev([b[0] for b in seen]) > 0.06 or statistics.pstdev([b[1] for b in seen]) > 0.06:
        return None  # it moves around: a person in the scene, not a fixed camera overlay
    return tuple(statistics.median(b[k] for b in seen) for k in range(4))


def _even(v: float) -> int:
    return max(2, int(v) // 2 * 2)


def split_layout(
    src_w: int, src_h: int, cam: Box, out_w: int, out_h: int, cam_share: float = 0.4
) -> dict | None:
    """Crops for a stacked frame: facecam on top (cam_share of the height),
    gameplay below. Each crop has its panel's shape, so nothing is stretched.
    None when no gameplay crop can leave the facecam out (it would show twice)."""
    top_h = _even(out_h * cam_share)
    bottom_h = out_h - top_h
    cx, cy, fw, fh = cam

    # Facecam: about 2.2 face-heights tall, a little below the face to show
    # the shoulders, shaped like the top panel.
    ch = min(src_h, fh * src_h * 2.2)
    cw = ch * out_w / top_h
    if cw > src_w:
        cw, ch = src_w, src_w * top_h / out_w
    cam_x = min(max(0, cx * src_w - cw / 2), src_w - cw)
    cam_y = min(max(0, cy * src_h - ch * 0.4), src_h - ch)

    # Gameplay: full height, from the middle of the frame, pushed past the
    # facecam (with a margin) when it would otherwise show it a second time.
    gh = src_h
    gw = gh * out_w / bottom_h
    if gw > src_w:
        gw, gh = src_w, src_w * bottom_h / out_w
    gx = (src_w - gw) / 2
    margin = 1.2 * fw * src_w
    face_left, face_right = cx * src_w - margin, cx * src_w + margin
    if cx < 0.5 and gx < face_right:
        gx = min(face_right, src_w - gw)
    elif cx >= 0.5 and gx + gw > face_left:
        gx = max(0, face_left - gw)
    gy = (src_h - gh) / 2
    if gx < (cx + fw / 2) * src_w and gx + gw > (cx - fw / 2) * src_w:
        return None  # the face itself would still be in the gameplay panel

    def rect(x, y, w, h):  # even sizes and offsets (yuv420p), kept inside the frame
        w, h = _even(min(w, src_w)), _even(min(h, src_h))
        x = int(min(max(0, x), src_w - w)) // 2 * 2
        y = int(min(max(0, y), src_h - h)) // 2 * 2
        return (x, y, w, h)

    return {"cam": rect(cam_x, cam_y, cw, ch), "game": rect(gx, gy, gw, gh), "top_h": top_h, "bottom_h": bottom_h}


def camera_path(samples: list[tuple[float, float | None]], deadzone: float = 0.09) -> list[tuple[float, float]] | None:
    """Convert face samples into a steady camera: hold position, and only move
    when the face has clearly left the current framing. Returns step keyframes
    (time, centre_x), or None when faces are too rare to trust."""
    seen = [x for _, x in samples if x is not None]
    if len(seen) < max(3, 0.5 * len(samples)):  # mostly wide shots: use the blurred "fit" layout instead
        return None

    cam = statistics.median(seen[: max(3, len(seen) // 10)])
    keys = [(0.0, cam)]
    pending: list[float] = []
    for t, x in samples:
        if x is None:
            continue
        if abs(x - cam) > deadzone:
            pending.append(x)
            if len(pending) >= 3:  # a full second off-centre: a real move, not a flicker
                cam = statistics.median(pending)
                keys.append((max(0.0, t - 0.6), float(cam)))
                pending = []
        else:
            pending = []
    return keys[:60]


def crop_width(src_w: int, src_h: int, out_w: int, out_h: int) -> int:
    """Width of the full-height source crop that matches the output ratio,
    rounded to even and clamped to the source width."""
    return min(int(src_h * out_w / out_h) // 2 * 2, src_w)


def _crop_x_expr(keys: list[tuple[float, float]], src_w: int, crop_w: int) -> str:
    def px(cx: float) -> int:
        return int(max(0, min(src_w - crop_w, cx * src_w - crop_w / 2)))

    expr = str(px(keys[-1][1]))
    for i in range(len(keys) - 2, -1, -1):
        expr = f"if(lt(t,{keys[i + 1][0]:.2f}),{px(keys[i][1])},{expr})"
    return expr


# ---------- captions ----------

def _ass_time(t: float) -> str:
    t = max(t, 0)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _esc(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def _groups(words: list[Word], max_words: int = 3, max_chars: int = 18) -> list[list[Word]]:
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        chars = sum(len(x.text) for x in cur) + len(cur)
        gap = (w.start - cur[-1].end) if cur else 0
        if cur and (len(cur) >= max_words or chars + len(w.text) > max_chars or gap > 0.6):
            groups.append(cur)
            cur = []
        cur.append(w)
        if w.text[-1:] in ".?!,":
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def _crop_rect(
    src_w: int, src_h: int, pane_w: int, pane_h: int, center_x: float, center_y: float, zoom: float
) -> tuple[int, int, int, int]:
    """Return an even, in-frame crop matching a panel's aspect ratio."""
    ratio = pane_w / pane_h
    if src_w / src_h >= ratio:
        base_h, base_w = src_h, src_h * ratio
    else:
        base_w, base_h = src_w, src_w / ratio
    crop_w = max(2, int(base_w / zoom) // 2 * 2)
    crop_h = max(2, int(base_h / zoom) // 2 * 2)
    x = int(max(0, min(src_w - crop_w, center_x * src_w - crop_w / 2))) // 2 * 2
    y = int(max(0, min(src_h - crop_h, center_y * src_h - crop_h / 2))) // 2 * 2
    return x, y, crop_w, crop_h


def _normalized_crop_rect(src_w: int, src_h: int, crop: dict) -> tuple[int, int, int, int]:
    x, y, w, h = (float(crop[key]) for key in ("x", "y", "w", "h"))
    crop_w, crop_h = min(src_w, _even(round(w * src_w))), min(src_h, _even(round(h * src_h)))
    x_px = min(src_w - crop_w, _even(round(x * src_w)))
    y_px = min(src_h - crop_h, _even(round(y * src_h)))
    return x_px, y_px, crop_w, crop_h


def _validate_crop_aspect(rect: tuple[int, int, int, int], ratio: float) -> None:
    _, _, width, height = rect
    if abs(width / height / ratio - 1) > 0.025:
        raise ValueError("Crop box aspect ratio must match its output panel.")


def _default_crop_box(src_w: int, src_h: int, pane_ratio: float, center_x: float, center_y: float) -> dict:
    norm_ratio = pane_ratio / (src_w / src_h)
    if norm_ratio <= 1:
        width, height = min(0.34, norm_ratio), min(1.0, 0.34 / norm_ratio)
    else:
        height, width = min(0.34, 1 / norm_ratio), min(1.0, 0.34 * norm_ratio)
    x = min(1 - width, max(0.0, center_x - width / 2))
    y = min(1 - height, max(0.0, center_y - height / 2))
    return {"x": x, "y": y, "w": width, "h": height}


def _view_crop_axis(
    crop: dict, markers: list[dict], crop_key: str, axis: str, source_size: int,
    start: float, end: float, auto_views: bool,
) -> str:
    limit = 1 - float(crop["w" if axis == "x" else "h"])
    points = [(0.0, float(crop[axis]))]
    for marker in sorted(markers, key=lambda item: float(item["time"])):
        time = float(marker["time"])
        marker_crop = marker.get(crop_key)
        if not isinstance(marker_crop, dict):
            continue
        value = min(limit, max(0.0, float(marker_crop[axis])))
        if time <= start:
            points[0] = (0.0, value)
        elif time < end:
            point = (time - start, value)
            if points[-1][0] == point[0]:
                points[-1] = point
            else:
                points.append(point)
    if len(points) == 1:
        return str(_even(round(points[0][1] * source_size)))
    expression = str(_even(round(points[-1][1] * source_size)))
    for index in range(len(points) - 2, -1, -1):
        t0, p0 = points[index]
        t1, p1 = points[index + 1]
        start_px, end_px = _even(round(p0 * source_size)), _even(round(p1 * source_size))
        interp = (
            f"{start_px}+({end_px}-{start_px})*(t-{t0:.3f})/{t1 - t0:.3f}"
            if auto_views else str(start_px)
        )
        expression = f"if(lt(t,{t1:.3f}),{interp},{expression})"
    return expression


def default_studio_options(
    video: Path, start: float, end: float, panel_order: str = "gameplay-top"
) -> dict:
    """Choose distinct source regions for the default facecam and gameplay panels."""
    src_w, src_h = _probe_size(video)
    face = facecam_from_faces(detect_faces(video, start, end))
    center_x, center_y = (face[0], face[1]) if face else (0.16, 0.78)
    face_crop = _default_crop_box(src_w, src_h, 1080 / 720, center_x, center_y)
    game_crop = {"x": 0.05, "y": 0.0, "w": 0.9, "h": 1.0}
    return {
        "facecam_crop": face_crop,
        "game_crop": game_crop,
        "game_fit_mode": "fit",
        "layout_order": "facecam-top" if panel_order == "facecam-top" else "game-top",
        "layout_mode": "stacked",
        "caption_style": "karaoke",
        "caption_y": 0.375 if panel_order == "facecam-top" else 0.625,
        "show_captions": True,
        "lock_crop_ratio": True,
        "overlay_pack": "none",
        "progress_bar_enabled": True,
        "progress_bar_color": "#00F5FF",
    }


def _seam_progress_config(options: dict, layout_mode: str) -> tuple[str, int] | None:
    if layout_mode not in ("stacked", "big-facecam") or not options.get("progress_bar_enabled", True):
        return None
    color = str(options.get("progress_bar_color", "#00F5FF")).removeprefix("#")
    if len(color) != 6 or any(char not in "0123456789abcdefABCDEF" for char in color):
        raise ValueError("Invalid seam progress bar color.")
    face_on_top = options.get("layout_order", "game-top") in ("facecam-top", "facecam")
    face_height = 1200 if layout_mode == "big-facecam" else 720
    return color.upper(), face_height if face_on_top else H - face_height


def _ass_color(value: str) -> str:
    rgb = value.removeprefix("#")
    return f"&H00{rgb[4:6]}{rgb[2:4]}{rgb[:2]}&"


def build_ass(
    words: list[Word], clip_start: float, clip_len: float, style_key: str, hook: str | None,
    size: tuple[int, int] = (W, H),
    hook_top: int | None = None,
    caption_y: float | None = None,
    caption_size: int | None = None,
    caption_color: str | None = None,
    caption_style: str | None = None,
    captions_enabled: bool = True,
) -> str:
    """`hook_top`: y of a panel seam to centre the hook banner on (split layout),
    instead of its usual place near the top of the frame."""
    st = STYLES.get(style_key, STYLES["yellow"])
    w, h = size
    # Margins are proportional to the frame (they reproduce the 9:16 values exactly);
    # in square/landscape frames the text is a little smaller so lines still fit.
    k = min(w, h) / 1080 * (1.0 if h > w else 0.85)
    cap_size = round((caption_size if caption_size is not None else st["size"]) * k)
    hook_size = round(64 * k)
    cap_lr, cap_v = round(w * 0.065), round(h * st.get("v", 0.245))
    active_color = _ass_color(caption_color) if caption_color else st["active"]
    border_style, outline, shadow = 1, st["outline"], 3
    back_color, outline_color = "&H96000000", "&H00000000"
    if caption_style == "box":
        border_style, outline, shadow = 3, 14, 0
        back_color = "&HAA101010"
    elif caption_style == "outline":
        outline, shadow = 5, 0
    elif caption_style == "glow":
        outline, shadow, outline_color = 2, 6, active_color
    elif caption_style == "minimal":
        outline, shadow, back_color = 1, 0, "&HFF000000&"
    elif caption_style == "behind-you":
        border_style, outline, shadow = 3, 10, 0
        back_color = "&HAA101010"
    elif caption_style == "giant-word":
        cap_size = round(cap_size * 1.4)
        outline, shadow = 4, 1
    elif caption_style == "hollow":
        outline, shadow, outline_color = 3, 0, active_color
    hook_lr, hook_v = round(w * 0.0834), round(h * 0.12)
    if hook_top is not None:
        hook_v = max(0, hook_top - round(hook_size * 0.6))  # straddle the seam, clear of the face
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{st['font']},{cap_size},&H00FFFFFF,&H00FFFFFF,{outline_color},{back_color},-1,0,0,0,100,100,0,0,{border_style},{outline},{shadow},2,{cap_lr},{cap_lr},{cap_v},1
Style: Hook,Arial Black,{hook_size},&H00101010,&H00101010,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,3,18,0,8,{hook_lr},{hook_lr},{hook_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = []
    if hook:
        text = _esc(hook.upper())
        lines.append(
            f"Dialogue: 1,{_ass_time(0)},{_ass_time(min(3.5, clip_len))},Hook,,0,0,0,,"
            f"{{\\fad(120,250)}}{text}"
        )

    for group in _groups(words) if captions_enabled else []:
        for i, w in enumerate(group):
            s = w.start - clip_start
            e = (group[i + 1].start if i + 1 < len(group) else w.end) - clip_start
            e = min(e, clip_len)
            if e <= 0 or s >= clip_len or e - s < 0.02:
                continue
            parts = []
            for j, x in enumerate(group):
                if st.get("reveal") and j > i:
                    break  # build-up style: words not spoken yet aren't shown
                if caption_style == "giant-word" and j != i:
                    continue
                tok = _esc(x.text.upper() if st["upper"] else x.text)
                if j == i:
                    if caption_style == "hollow":
                        parts.append(f"{{\\c&HFFFFFF&\\1a&HFF&\\3c{active_color}}}{tok}{{\\1a&H00&\\3c&H000000&}}")
                    else:
                        parts.append(f"{{\\c{active_color}\\fscx108\\fscy108}}{tok}{{\\c&HFFFFFF&\\fscx100\\fscy100}}")
                else:
                    parts.append(tok)
            pop = "{\\fscx86\\fscy86\\t(0,90,\\fscx100\\fscy100)}" if i == 0 else ""
            position = f"{{\\pos({size[0] // 2},{round(size[1] * caption_y)})}}" if caption_y is not None else ""
            lines.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},Cap,,0,0,0,,{position}{pop}{' '.join(parts)}")
    return head + "\n".join(lines) + "\n"


# ---------- encode ----------

def _audio_tracks(video: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    ).stdout.split()
    return len(out)


def _probe_size(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0:s=x", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    w, h = out.split("x")[:2]
    return int(w), int(h)


def browser_preview(
    video: Path, out_dir: Path, start: float | None = None, end: float | None = None,
    name: str = "editor-preview.mp4",
) -> Path:
    """Return a cached H.264 editor preview, optionally limited to a clip's source time range."""
    if start is not None and start < 0:
        raise ValueError("Preview start time cannot be negative.")
    if end is not None and (start is None or end <= start):
        raise ValueError("Preview end time must be after its start time.")
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,pix_fmt", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except subprocess.CalledProcessError as error:
        raise ValueError("The source video could not be inspected for editor preview.") from error
    details = probe.split(",", 1)
    if not details[0]:
        raise ValueError("The source video has no playable video stream.")
    if start is None and end is None and video.suffix.lower() == ".mp4" and details[0] == "h264" and len(details) == 2:
        return video
    try:
        source_audio = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=codec_name", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except subprocess.CalledProcessError as error:
        raise ValueError("The source audio could not be inspected for editor preview.") from error

    out_dir.mkdir(parents=True, exist_ok=True)
    preview = out_dir / name
    def cached_preview_is_valid() -> bool:
        if not preview.is_file() or preview.stat().st_mtime_ns < video.stat().st_mtime_ns:
            return False
        if not source_audio:
            return True
        try:
            cached_audio = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                 "stream=codec_name", "-of", "csv=p=0", str(preview)],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except subprocess.CalledProcessError:
            return False
        return bool(cached_audio)

    if cached_preview_is_valid():
        return preview
    with _PREVIEW_LOCK:
        if cached_preview_is_valid():
            return preview
        temporary = preview.with_name(f"{preview.stem}.tmp{preview.suffix}")
        seek_args = ["-ss", f"{start:.3f}"] if start is not None else []
        duration_args = ["-t", f"{end - start:.3f}"] if end is not None and start is not None else []
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", *seek_args, "-i", str(video),
                     *duration_args, "-map", "0:v:0", "-map", "0:a?",
                     "-vf", "scale='trunc(iw/2)*2':'trunc(ih/2)*2'", "-c:v", "libx264",
                     "-preset", "fast", "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p",
                     "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-movflags", "+faststart", str(temporary)],
                capture_output=True, text=True, check=True,
            )
            temporary.replace(preview)
        except subprocess.CalledProcessError as error:
            detail = (error.stderr or "").strip().splitlines()
            message = detail[-1] if detail else "unknown FFmpeg error"
            raise RuntimeError(f"Could not prepare the source video for editor preview: {message}") from error
        finally:
            temporary.unlink(missing_ok=True)
    return preview


def render_clip(
    video: Path,
    words: list[Word],
    start: float,
    end: float,
    out_dir: Path,
    name: str,
    style: str = "yellow",
    layout: str = "auto",
    hook: str | None = None,
    aspect: str = DEFAULT_ASPECT,
    facecam: Box | None = None,
    keep: list[tuple[float, float]] | None = None,
    gameplay: Path | None = None,
    editor_options: dict | None = None,
    panel_order: str = "gameplay-top",
) -> dict:
    """Writes <name>.mp4 and <name>.jpg into out_dir. Returns what layout was used.
    `facecam` skips detection (used by tests and by a forced split).
    `keep`: parts of the clip to keep, in seconds from its start (see trim.py);
    everything else (pauses, fillers) is cut and the captions re-timed."""
    clip_len = end - start
    W, H = ASPECTS.get(aspect, ASPECTS[DEFAULT_ASPECT])
    editor_options = editor_options or {}
    gameplay_layout = layout == "gameplay"
    if gameplay_layout and (aspect != "9:16" or gameplay is None):
        raise ValueError("Split-Screen + Editor needs a gameplay video and 9:16 aspect ratio.")
    if panel_order not in ("gameplay-top", "facecam-top"):
        raise ValueError("Unknown split-screen panel order.")
    studio_mode = editor_options.get("layout_mode", "stacked")
    if gameplay_layout and studio_mode == "original":
        W, H = _probe_size(video)
    elif gameplay_layout and studio_mode == "square-game":
        W = H = 1080
    same_source_gameplay = bool(gameplay_layout and gameplay and video.resolve() == gameplay.resolve())
    uses_external_game = gameplay_layout and not same_source_gameplay
    clip_words = [w for w in words if w.end > start and w.start < end]
    ass_name = f"{name}.ass"
    src_w, src_h = _probe_size(video)
    src_r, out_r = src_w / src_h, W / H
    # Source already (close to) the target shape: just scale and trim the edges.
    # For 9:16 anything at or narrower than 0.6 qualifies, as before.
    vertical_already = src_r <= 0.6 if out_r < 0.6 else abs(src_r / out_r - 1) <= 0.07
    used = layout
    if src_r < out_r and not vertical_already:
        used = layout = "fit"  # source narrower than the output: a side crop can't fill it
    keys = None
    split = None
    tall = out_r < 1  # stacking two panels only makes sense in a tall frame
    if layout in ("auto", "fill", "split") and not vertical_already:
        boxes = detect_faces(video, start, end) if facecam is None else []
        if layout in ("auto", "split") and tall:
            cam = facecam or facecam_from_faces(boxes)
            split = split_layout(src_w, src_h, cam, W, H) if cam else None
            if split:
                used = "split"
        if split is None:
            if layout == "split":
                layout = "auto"  # asked for split but no facecam found: pick the next best layout
            keys = camera_path(track_samples(boxes)) if layout in ("auto", "fill") else None
            if layout == "auto":
                used = "fill" if keys else "fit"
            elif keys is None:
                keys = [(0.0, 0.5)]  # forced fill with no face: centre crop

    from . import trim

    if keep:
        out_len = sum(e - s for s, e in keep)
        cap_words, cap_start = trim.remap_words(clip_words, start, keep), 0.0
    else:
        out_len, cap_words, cap_start = clip_len, clip_words, start
    # libass reads the bundled fonts from a folder next to the .ass file: a bare
    # relative path, for the same reason as the cwd note below.
    fonts = out_dir / "fonts"
    fonts.mkdir(exist_ok=True)
    st = STYLES.get(style, STYLES["yellow"])
    for f in {st["file"]} - {None}:  # the original styles use system fonts
        if (FONTS_DIR / f).exists():
            shutil.copyfile(FONTS_DIR / f, fonts / f)
    captions_enabled = editor_options.get("show_captions", True) if gameplay_layout else True
    ass_f = f"ass=filename={ass_name}:fontsdir=fonts" if hook or (cap_words and captions_enabled) else ""
    output_filters = ass_f
    (out_dir / ass_name).write_text(
        build_ass(
            cap_words, cap_start, out_len, style, hook, size=(W, H),
            hook_top=(
                (720 if editor_options.get("layout_order", "game-top") in ("facecam-top", "facecam") else 1200)
                if gameplay_layout and editor_options.get("layout_mode", "stacked") == "stacked"
                else (1200 if editor_options.get("layout_order", "game-top") in ("facecam-top", "facecam") else 720)
                if gameplay_layout and editor_options.get("layout_mode") == "big-facecam"
                else split["top_h"] if split else None
            ),
            caption_y=editor_options.get("caption_y", 0.5) if gameplay_layout else None,
            caption_size=editor_options.get("caption_size", 92) if gameplay_layout else None,
            caption_color=editor_options.get("caption_color", "#FFF600") if gameplay_layout else None,
            caption_style=editor_options.get("caption_style") if gameplay_layout else None,
            captions_enabled=editor_options.get("show_captions", True) if gameplay_layout else True,
        ),
        encoding="utf-8",
    )

    if gameplay_layout:
        opts = editor_options
        layout_mode = opts.get("layout_mode", "stacked")
        if layout_mode not in (
            "stacked", "full-game", "big-facecam", "blurred-game", "original", "square-game",
        ):
            raise ValueError("Unknown studio layout.")
        if "facecam_crop" not in opts or "game_crop" not in opts:
            defaults = default_studio_options(video, start, end, panel_order)
            opts = defaults | opts
        face_crop = opts["facecam_crop"]
        game_crop = opts["game_crop"]
        if not isinstance(face_crop, dict) or not isinstance(game_crop, dict):
            raise ValueError("Invalid studio crop.")
        game_fit_mode = opts.get("game_fit_mode", "fill")
        if game_fit_mode not in ("fit", "fill"):
            raise ValueError("Unknown gameplay slot framing mode.")

        game_w, game_h = _probe_size(gameplay)
        game_input = "[1:v]" if uses_external_game else "[0:v]"
        overlay_colors = {
            "neon": "0x38F2B3",
            "violet": "0xB28DFF",
            "gold": "0xFFC857",
        }
        overlay_color = overlay_colors.get(opts.get("overlay_pack", "none"))
        post_filters = []
        if overlay_color:
            post_filters.append(f"drawbox=x=0:y=0:w=iw:h=ih:color={overlay_color}:t=6")
        if ass_f:
            post_filters.append(ass_f)
        seam_progress = _seam_progress_config(opts, layout_mode)
        if seam_progress:
            _, seam_y = seam_progress
            post_filters.append(f"drawbox=x=0:y={seam_y - 4}:w=iw:h=8:color=0xFFFFFF@0.25:t=fill")
        output_filters = ",".join(post_filters)
        graph_tail = f",{output_filters}" if output_filters else ""
        if layout_mode in ("stacked", "big-facecam"):
            face_h, game_panel_h = ((720, 1200) if layout_mode == "stacked" else (1200, 720))
            face_on_top = opts.get("layout_order", "game-top") in ("facecam-top", "facecam")
            face_rect = _normalized_crop_rect(src_w, src_h, face_crop)
            game_rect = _normalized_crop_rect(game_w, game_h, game_crop)
            if opts.get("lock_crop_ratio", True):
                _validate_crop_aspect(face_rect, W / face_h)
            fx, fy, fw, fh = face_rect
            gx, gy, gw, gh = game_rect
            markers = opts.get("view_markers") or []
            auto_views = bool(opts.get("auto_views", False))
            face_x = _view_crop_axis(face_crop, markers, "facecam_crop", "x", src_w, start, end, auto_views)
            face_y = _view_crop_axis(face_crop, markers, "facecam_crop", "y", src_h, start, end, auto_views)
            game_x = _view_crop_axis(game_crop, markers, "game_crop", "x", game_w, start, end, auto_views)
            game_y = _view_crop_axis(game_crop, markers, "game_crop", "y", game_h, start, end, auto_views)
            face_x_arg = f"x='{face_x}'" if markers else str(fx)
            face_y_arg = f"y='{face_y}'" if markers else str(fy)
            game_x_arg = f"x='{game_x}'" if markers else str(gx)
            game_y_arg = f"y='{game_y}'" if markers else str(gy)
            inputs = "[0:v]split=2[face_src][game_src];" if same_source_gameplay else ""
            facecam_input = "[face_src]" if same_source_gameplay else "[0:v]"
            gameplay_input = "[game_src]" if same_source_gameplay else game_input
            stacked = "[face][game]" if face_on_top else "[game][face]"
            if game_fit_mode == "fit":
                game_graph = (
                    f"{gameplay_input}crop={gw}:{gh}:{game_x_arg}:{game_y_arg},setsar=1,"
                    f"split[game_bg_src][game_fg_src];"
                    f"[game_bg_src]scale={W}:{game_panel_h}:force_original_aspect_ratio=increase:"
                    f"flags=lanczos,crop={W}:{game_panel_h},boxblur=20:5[game_bg];"
                    f"[game_fg_src]scale={W}:-2:flags=lanczos[game_fg];"
                    f"[game_bg][game_fg]overlay=(W-w)/2:(H-h)/2:shortest=1,setsar=1[game];"
                )
            else:
                game_graph = (
                    f"{gameplay_input}crop={gw}:{gh}:{game_x_arg}:{game_y_arg},setsar=1,"
                    f"scale={W}:{game_panel_h}:force_original_aspect_ratio=increase:"
                    f"flags=lanczos,crop={W}:{game_panel_h},setsar=1[game];"
                )
            graph = (
                f"{inputs}{facecam_input}crop={fw}:{fh}:{face_x_arg}:{face_y_arg},scale={W}:{face_h}:flags=lanczos,setsar=1[face];"
                f"{game_graph}"
                f"{stacked}vstack=inputs=2{graph_tail}[v]"
            )
        elif layout_mode == "blurred-game":
            graph = (
                f"{game_input}split[a][b];"
                f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:4,eq=brightness=-0.12[bg];"
                f"[b]scale={W}:-2:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2{graph_tail}[v]"
            )
        elif layout_mode == "square-game":
            center_x = game_crop["x"] + game_crop["w"] / 2
            center_y = game_crop["y"] + game_crop["h"] / 2
            square_crop = _default_crop_box(game_w, game_h, 1, center_x, center_y)
            crop_rect = _normalized_crop_rect(game_w, game_h, square_crop)
            x, y, cw, ch = crop_rect
            graph = (
                f"{game_input}split[a][b];"
                f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:4,eq=brightness=-0.12[bg];"
                f"[b]crop={cw}:{ch}:{x}:{y},scale={W}:{H}:flags=lanczos[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2{graph_tail}[v]"
            )
        elif layout_mode == "original":
            graph = (
                f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1{graph_tail}[v]"
            )
        else:
            crop_rect = _normalized_crop_rect(game_w, game_h, game_crop)
            if opts.get("lock_crop_ratio", True):
                _validate_crop_aspect(crop_rect, W / H)
            x, y, cw, ch = crop_rect
            markers = opts.get("view_markers") or []
            auto_views = bool(opts.get("auto_views", False))
            crop_x = _view_crop_axis(game_crop, markers, "game_crop", "x", game_w, start, end, auto_views)
            crop_y = _view_crop_axis(game_crop, markers, "game_crop", "y", game_h, start, end, auto_views)
            x_arg = f"x='{crop_x}'" if markers else str(x)
            y_arg = f"y='{crop_y}'" if markers else str(y)
            graph = f"{game_input}crop={cw}:{ch}:{x_arg}:{y_arg},scale={W}:{H}:flags=lanczos,setsar=1{graph_tail}[v]"
    elif split:
        cx, cy, cw, ch = split["cam"]
        gx, gy, gw, gh = split["game"]
        ass_tail = f",{ass_f}" if ass_f else ""
        graph = (
            f"[0:v]split[a][b];"
            f"[a]crop={cw}:{ch}:{cx}:{cy},scale={W}:{split['top_h']}:flags=lanczos,setsar=1[cam];"
            f"[b]crop={gw}:{gh}:{gx}:{gy},scale={W}:{split['bottom_h']}:flags=lanczos,setsar=1[game];"
            f"[cam][game]vstack{ass_tail}[v]"
        )
    elif vertical_already:
        used = "source"
        graph = f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}{',' + ass_f if ass_f else ''}[v]"
    elif used == "fill":
        crop_w = crop_width(src_w, src_h, W, H)
        x = _crop_x_expr(keys, src_w, crop_w)
        graph = f"[0:v]crop={crop_w}:{src_h}:x='{x}':y=0,scale={W}:{H}:flags=lanczos{',' + ass_f if ass_f else ''}[v]"
    else:  # fit: whole frame over a blurred copy of itself
        fg = f"{W}:-2" if src_r >= out_r else f"-2:{H}"  # fit the limiting side
        graph = (
            f"[0:v]split[a][b];"
            f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:4,eq=brightness=-0.12[bg];"
            f"[b]scale={fg}:flags=lanczos[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2{',' + ass_f if ass_f else ''}[v]"
        )

    audio_maps = ["0:a?"]
    if keep:
        # Cut after reframing (the crop's camera path uses the original clip time)
        # and before the captions (which are already re-timed). fps=30 first gives
        # a constant frame rate, so N/30 is the exact new timestamp.
        expr = trim.select_expr(keep)
        graph_tail = f",{output_filters}[v]" if output_filters else "[v]"
        replacement_tail = f",fps=30,select='{expr}',setpts=N/30/TB" + (
            f",{output_filters}" if output_filters else ""
        ) + "[v]"
        graph = graph.replace(graph_tail, replacement_tail)
        # Trim every audio track: "[0:a]" alone would pick only the first one,
        # while the untrimmed path keeps them all.
        tracks = _audio_tracks(video)
        for i in range(tracks):
            graph += f";[0:a:{i}]aselect='{expr}',asetpts=N/SR/TB[a{i}]"
        audio_maps = [f"[a{i}]" for i in range(tracks)]

    if gameplay_layout and seam_progress:
        progress_color, seam_y = seam_progress
        bar_input = 1 + int(uses_external_game)
        tip_input = bar_input + 1
        progress_duration = max(out_len, 0.001)
        graph = graph.replace("[v]", "[base]", 1)
        graph += (
            f";[{bar_input}:v]scale=w='max(2,trunc(iw*min(1,t/{progress_duration:.6f})/2)*2)'"
            f":h=ih:eval=frame[progress];"
            f"[base]fps=30[base30];"
            f"[base30][progress]overlay=0:{seam_y - 4}:eval=frame:enable='gt(t,0)':"
            "eof_action=repeat[with_progress];"
            f"[{tip_input}:v]format=rgba,"
            "geq="
            "r='if(lte(pow(X-6.5,2)+pow(Y-6.5,2),25),17,255)':"
            "g='if(lte(pow(X-6.5,2)+pow(Y-6.5,2),25),17,255)':"
            "b='if(lte(pow(X-6.5,2)+pow(Y-6.5,2),25),17,255)':"
            "a='if(lt(pow(X-6.5,2)+pow(Y-6.5,2),49),255,0)'[tip];"
            f"[with_progress][tip]overlay="
            f"x='min(max(0,({W}-14)*(t/{progress_duration:.6f})),{W - 14})':"
            f"y={seam_y - 7}:eval=frame:eof_action=repeat[v]"
        )

    ffmpeg = _ffmpeg_with_libass() if ass_f else "ffmpeg"
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-t", f"{clip_len:.3f}", "-i", str(video),
        * (["-stream_loop", "-1", "-i", str(gameplay)] if uses_external_game else []),
        * (["-f", "lavfi", "-i",
        f"color=c=0x{seam_progress[0]}:s={W}x8:r=30:d={max(out_len, 0.001):.6f}",
        "-f", "lavfi", "-i",
        f"color=c=white:s=14x14:r=30:d={max(out_len, 0.001):.6f}"]
           if gameplay_layout and seam_progress else []),
        "-filter_complex", graph, "-map", "[v]", *[x for m in audio_maps for x in ("-map", m)],
        "-r", "30", "-c:v", "libx264", "-preset", "fast" if gameplay_layout else "veryfast",
        "-threads", "2", "-crf", "18" if gameplay_layout else "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", f"{name}.mp4",
    ]
    if uses_external_game:
        cmd[-1:-1] = ["-shortest"]
    # cwd=out_dir so the ass filter gets a bare filename: Windows paths with
    # colons and apostrophes can't be escaped reliably inside a filter graph.
    proc = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[-600:]}")

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{min(1.0, out_len / 2):.2f}", "-i", f"{name}.mp4",
         "-frames:v", "1", "-vf", "scale=360:-2", f"{name}.jpg"],
        cwd=out_dir, capture_output=True,
    )
    (out_dir / ass_name).unlink(missing_ok=True)
    shutil.rmtree(fonts, ignore_errors=True)
    return {"layout": used, "length": round(out_len, 2)}
