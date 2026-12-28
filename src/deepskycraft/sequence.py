"""An edit list of independent project snapshots and previously exported MP4s."""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from contextlib import closing
import json
import math
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import pipeline as p
from .cache_manager import CACHE_LIMIT, cache_usage, workbench_cache_root
from .motion import matched_ticks
from .project_io import ProjectState, _project_payload, project_from_payload, atomic_write_json
from .video_export import VideoWriter, resolve_output_dimensions

_MAX_CUT_BYTES = 16 * 1024**2

TRANSITIONS = {"dissolve": "平滑叠化", "flow": "连续运镜叠化", "match": "亮度匹配叠化",
               "black": "经黑场淡入淡出", "cut": "直接切换"}
FLOW_TRANSITIONS = ("flow", "match")


@dataclass(frozen=True)
class Shot:
    source: ProjectState | Path
    transition: str = "dissolve"   # incoming, ignored on the first shot
    seconds: float = .8

    def __post_init__(self):
        if isinstance(self.source, Path):
            if self.source.suffix.lower() != ".mp4":
                raise ValueError("视频素材须为 MP4")
        elif not isinstance(self.source, ProjectState):
            raise ValueError("无效的镜头素材")
        if (self.transition not in TRANSITIONS or type(self.seconds) not in (int, float)
                or not 0 < self.seconds <= 3):
            raise ValueError("请选择有效转场与 0 到 3 秒内的转场时间")

    @property
    def name(self):
        if isinstance(self.source, Path):
            return self.source.name
        return self.source.scene_config.sample_path.stem


def save_cut(path, shots):
    path = Path(path).with_suffix(".dscut")
    if not shots:
        raise ValueError("请先添加镜头")
    entries = []
    for shot in shots:
        source = ({"video": str(shot.source.resolve())} if isinstance(shot.source, Path)
                  else {"project": _project_payload(shot.source)})
        entries.append(dict(**source, transition=shot.transition, seconds=shot.seconds))
    if path.is_symlink():
        raise ValueError("请直接选择编排文件")
    return atomic_write_json(path, dict(version=1, shots=entries), max_bytes=_MAX_CUT_BYTES)


def load_cut(path):
    path = Path(path)
    if path.stat().st_size > _MAX_CUT_BYTES:
        raise ValueError("编排文件过大")
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        if data["version"] != 1 or not isinstance(data["shots"], list) or not data["shots"]:
            raise ValueError("无效的镜头编排")
        shots = []
        for item in data["shots"]:
            source = ((path.parent / item["video"]).resolve() if "video" in item
                      else project_from_payload(item["project"]))
            shots.append(Shot(source, item["transition"], item["seconds"]))
        return shots
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("无法读取镜头编排") from exc


@dataclass(frozen=True)
class Timing:
    frames: int
    fps: float
    aspect: float


def source_info(shot):
    if isinstance(shot.source, Path):
        if not shot.source.is_file():
            raise ValueError(f"找不到视频 {shot.source}")
        cap = cv2.VideoCapture(str(shot.source.resolve()))
        try:
            n, fps, width, height = (cap.get(k) for k in (
                cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
            if not cap.isOpened() or not all(math.isfinite(x) and x > 0 for x in (n, fps, width, height)):
                raise ValueError(f"无法解码 {shot.name}")
            return Timing(int(n), fps, width/height)
        finally:
            cap.release()
    cam = shot.source.camera_config
    return Timing(round(cam.duration_sec * cam.fps), cam.fps, 0.)


def layout(shots, infos, fps):
    if not shots or len(shots) != len(infos) or fps <= 0:
        raise ValueError("请先添加有效镜头")
    counts = [max(1, round(s.frames*fps/s.fps)) for s in infos]
    overlaps = [0]
    for i, shot in enumerate(shots[1:], 1):
        requested = 0 if shot.transition == "cut" else max(1, round(shot.seconds*fps))
        overlaps.append(min(requested, counts[i-1]//2, counts[i]//2))
    return counts, overlaps, sum(counts)-sum(overlaps)


def _blend(a, b, kind, fraction):
    if kind in FLOW_TRANSITIONS:
        # Integrate a smooth speed ramp with a long constant-rate middle.
        # This spreads a large exposure change across the overlap instead
        # of concentrating it in the middle of a smoothstep.
        ramp = .15
        x = min(fraction, 1.-fraction)
        if x < ramp:
            u = x / ramp
            x = ramp * u**3 * (1.-.5*u)
        else:
            x -= .5*ramp
        weight = x / (1.-ramp)
        if fraction > .5:
            weight = 1.-weight
        mix = cv2.addWeighted(a, 1.-weight, b, weight, 0.)
        # Keep the lift on high-contrast highlights only. Boosting every
        # mismatch causes a visible pulse when a galaxy fades to dark sky.
        bright = cv2.subtract(cv2.absdiff(a, b), (128., 128., 128., 0.))
        return cv2.addWeighted(mix, 1., bright, .22*weight*(1.-weight), 0.)
    smooth = fraction*fraction*(3.-2.*fraction)
    if kind == "black":
        return cv2.addWeighted(a, max(0., 1.-2*smooth), b, max(0., 2*smooth-1.), 0.)
    return cv2.addWeighted(a, 1.-smooth, b, smooth, 0.)


def _fit(frame, width, height):
    h, w = frame.shape[:2]
    if (w, h) == (width, height):
        return frame
    scale = min(width/w, height/h)
    x, y = max(1, round(w*scale)), max(1, round(h*scale))
    image = cv2.resize(frame, (x,y), interpolation=cv2.INTER_AREA if scale < 1. else cv2.INTER_CUBIC)
    top, left = (height-y)//2, (width-x)//2
    return cv2.copyMakeBorder(image, top, height-top-y, left, width-left-x, cv2.BORDER_CONSTANT)


def _video_frames(source, info, count, cancel):
    cap = cv2.VideoCapture(str(source.resolve()))
    try:
        last = -1
        for i in range(count):
            target = round(i*(info.frames-1)/max(1,count-1))
            while last < target:
                p.check_cancelled(cancel)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"视频在第 {last+2} 帧意外结束 · {source.name}")
                last += 1
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _scene_frames(scene, camera, count, edge, preview, cancel, flow_edges=(False, False), joins=(0., 0.)):
    path, focus = p.build_camera_path_for_scene(scene, camera, cancel_event=cancel, flow_edges=flow_edges)
    if camera.one_way and any(joins) and 0. not in camera.speed_curve:
        # Preserve the shared single-shot motion plan. Retiming the poses
        # also updates shutter integration, without blending star positions.
        path = p.CameraPath([p._pose_at_tick(path, t) for t in matched_ticks(path, joins)], path.fps)
    orig_size = resolve_output_dimensions(scene.aspect, camera.aspect_preset, camera.output_width)
    w, h = p._preview_dimensions(*orig_size, min(edge, max(orig_size))) if preview else (
        resolve_output_dimensions(scene.aspect, camera.aspect_preset, edge))
    mode = camera.camera_mode
    fitted = p._scene_for_camera(scene, mode, cancel_event=cancel,
                                 preview_edge=edge if preview and not camera.authored else None)
    if camera.paced:
        fitted = p._paced_scene(fitted)
    stars = p._camera_stars(fitted, mode)
    with p.preview_renderer(fitted, stars, w, h, lightweight=preview, camera_mode=mode,
                            post_process=camera.post_process, cancel_event=cancel) as (renderer, config):
        if not preview and fitted._native_photometry and isinstance(fitted.volume, p.NebulaVolume):
            stars = p._calibrate_native_star_flux(renderer, fitted.volume, stars, path.poses[0], config,
                                                 p._crop_reference(scene.reference_preview, scene.aspect, (w, h)))
            renderer.upload_scene(fitted.volume, stars)
        for tick in np.linspace(0., path.num_frames-1, count):
            p.check_cancelled(cancel)
            pose = p._pose_at_tick(path, tick)
            exposure = p._exposure_config(config, path, tick, mode == 'cloud_immersion',
                                          paced_motion=camera.paced, reverse_motion=camera.reverse_motion)
            yield p._preview_sample(renderer, exposure, pose, focus, camera, None, cancel)


@dataclass
class _SpillBudget:
    remaining: int | None = None


class _TransitionFrames:
    """FIFO shared by both sides of a dissolve. Release spill files as frames leave."""

    def __init__(self, memory, budget=None):
        self.memory = memory
        self.frames = deque()
        self.budget = budget or _SpillBudget()

    def append(self, frame):
        if frame.nbytes <= self.memory:
            self.frames.append(frame.copy())
            self.memory -= frame.nbytes
            return
        root = workbench_cache_root()
        if self.budget.remaining is None:
            root.mkdir(parents=True, exist_ok=True)
            self.budget.remaining = CACHE_LIMIT - cache_usage().total_bytes
        # Preserve all three channels byte for byte. One file per spilled frame
        # keeps a consumed tail from occupying space during the next overlap.
        ok, data = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError("无法暂存转场帧")
        if data.nbytes > self.budget.remaining:
            raise OSError("转场缓存空间不足，请缩短转场或清理缓存")
        stream = TemporaryFile(dir=root)
        try:
            stream.write(data)
            stream.seek(0)
            self.frames.append((stream, data.nbytes))
            self.budget.remaining -= data.nbytes
        except BaseException:
            stream.close()
            raise

    def pop(self):
        item = self.frames.popleft()
        if isinstance(item, np.ndarray):
            self.memory += item.nbytes
            return item
        stream, length = item
        with stream:
            data = stream.read()
            self.budget.remaining += length
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError("转场临时帧不完整")
        return image

    def close(self):
        while self.frames:
            item = self.frames.popleft()
            if not isinstance(item, np.ndarray):
                stream, length = item
                stream.close()
                self.budget.remaining += length


def _cut_frames(shots, infos, size, fps, *, preview=False, current=None, cancel=None, progress=None, spill=None):
    """Retain only the transition tail. A long 4K fade spills to an anonymous file."""
    counts, overlaps, total = layout(shots, infos, fps)
    w, h = size
    cached, scene = current if current else (None, None)
    done = 0
    budget = 64 if any(shot.transition == "match" for shot in shots[1:]) else 96
    with closing(_TransitionFrames(budget*1024**2, spill)) as tail:
        for idx, (shot, info, count) in enumerate(zip(shots, infos, counts, strict=True)):
            p.check_cancelled(cancel)
            incoming = overlaps[idx]
            outgoing = overlaps[idx+1] if idx+1 < len(shots) else 0
            stage = f"镜头 {idx+1}/{len(shots)} · {shot.name}"
            if progress:
                progress(done, total, stage)
            if isinstance(shot.source, Path):
                frames = _video_frames(shot.source, info, count, cancel)
            else:
                cfg = shot.source.scene_config
                if cached != cfg or scene is None:
                    scene = None
                    scene = p.prepare_volume_scene(cfg, cancel_event=cancel)
                    cached = cfg
                next_kind = shots[idx+1].transition if outgoing else None
                flow_edges = (incoming > 0 and shot.transition in FLOW_TRANSITIONS,
                              next_kind in FLOW_TRANSITIONS)
                joins = (incoming/fps if shot.transition == "match" else 0.,
                         outgoing/fps if next_kind == "match" else 0.)
                options = {"joins": joins} if any(joins) else {}
                frames = _scene_frames(scene, shot.source.camera_config, count, max(size), preview, cancel,
                                       flow_edges, **options)
            with closing(frames):
                for i, frame in enumerate(frames):
                    p.check_cancelled(cancel)
                    image = _fit(frame, w, h)
                    if i < incoming:
                        prior = tail.pop()
                        image = _blend(prior, image, shot.transition, (i+1)/(incoming+1))
                    if i >= count-outgoing:
                        tail.append(image)
                        continue
                    yield image
                    done += 1
                    if progress:
                        progress(done, total, stage)
    if done != total:
        raise RuntimeError("编排帧数与计划不符")


def _match_windows(shots, counts, overlaps, fps):
    """Reserve at most one second of handles, without touching adjacent fades."""
    end = counts[0]
    for i, shot in enumerate(shots[1:], 1):
        n = overlaps[i]
        if n and shot.transition == "match":
            lead = min(round(fps), n, counts[i-1]//2 - n)
            trail = min(round(fps), n, counts[i]//2 - n)
            yield end-n-lead, end+trail, n
        end += counts[i]-n


def _tone_shift(frame, change, response):
    # Bend midtones while pinning black and white. A fixed ordered pattern
    # preserves fractional corrections without adding temporal noise.
    if abs(change) < .01 or response < .02:
        return frame
    x = np.arange(256, dtype=float)
    curve = x + np.clip(change/response, -12., 12.) * 4.*(x/255.)*(1.-x/255.)
    lut = np.rint(curve*16.).astype(np.uint16)
    h, w = frame.shape[:2]
    tile = np.array([[0,8,2,10], [12,4,14,6], [3,11,1,9], [15,7,13,5]], np.uint16)
    offset = np.tile(tile, (64, (w+3)//4))[:, :w, None]
    for y in range(0,h,256):
        band = frame[y:y+256]
        values = cv2.LUT(band, lut)
        values += offset[:len(band)]
        band[:] = values >> 4
    return frame


def _match_levels(frames, size, length, overlap, cancel, spill=None):
    # Filter a sequence of brightness measurements, never the images.
    # Temporarily spool the short window so both sides influence the
    # envelope. No previous/following shot or full movie is held in RAM.
    w, h = size
    stats = []
    with closing(_TransitionFrames(32*1024**2, spill)) as cache:
        for _ in range(length):
            p.check_cancelled(cancel)
            frame = next(frames)
            small = cv2.resize(frame, (min(w,160), min(h,90)), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(float)
            stats.append((gray.mean(), (4.*(gray/255.)*(1.-gray/255.)).mean()))
            cache.append(frame)
        mean, response = np.asarray(stats).T
        shift = gaussian_filter1d(mean, max(1., .68*overlap), mode="nearest") - mean
        distance = np.minimum(np.arange(length), np.arange(length)[::-1])
        u = np.minimum(1., distance / max(1., .80*overlap))
        shift *= u*u*(3.-2.*u)
        for delta, strength in zip(shift, response):
            p.check_cancelled(cancel)
            frame = cache.pop()
            yield _tone_shift(frame, delta, strength)


def sequence_frames(shots, infos, size, fps, *, preview=False, current=None, cancel=None, progress=None):
    counts, overlaps, total = layout(shots, infos, fps)
    spill = _SpillBudget()
    stream = _cut_frames(shots, infos, size, fps, preview=preview, current=current,
                         cancel=cancel, progress=progress, spill=spill)
    with closing(stream):
        pos = 0
        for start, end, overlap in _match_windows(shots, counts, overlaps, fps):
            for _ in range(pos, start):
                yield next(stream)
            yield from _match_levels(stream, size, end-start, overlap, cancel, spill)
            pos = end
        yield from stream


def export_cut(shots, target, size, fps, *, encoder="libx264", cancel=None, progress=None, current=None):
    target = Path(target).absolute()
    if target.suffix.lower() != ".mp4" or target.exists() or target.is_symlink():
        raise ValueError("请选择尚未使用的 MP4 文件名，保留旧成片")
    directory = target.parent.resolve()
    p._check_output_directory(directory, None)
    for shot in shots:
        if isinstance(shot.source, ProjectState):
            sample = shot.source.scene_config.sample_path
            if sample.is_dir():
                p._check_output_directory(directory, sample.resolve())
    infos = [source_info(s) for s in shots]
    counts, overlaps, total = layout(shots, infos, fps)
    p.check_cancelled(cancel)
    stream = sequence_frames(shots, infos, size, fps, current=current, cancel=cancel, progress=progress)
    with VideoWriter(
        target, *size, fps, encoder=encoder, overwrite=False,
        before_publish=lambda: p.check_cancelled(cancel),
    ) as writer, closing(stream):
        for frame in stream:
            writer.write_frame(frame)
        p.check_cancelled(cancel)
    return dict(path=str(target), frames=total, fps=fps, seconds=total/fps, counts=counts, overlaps=overlaps)
