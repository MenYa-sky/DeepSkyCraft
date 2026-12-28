"""Studio session metadata and non-destructive project handoff."""

from dataclasses import replace
import json
from pathlib import Path

from ..io_loader import _SUPPORTED_EXTS
from ..pipeline import CameraExportConfig
from ..project_io import ProjectState, atomic_write_json, is_project_path

CAMERA_LABELS = {
    "stellar_journey": "星际远征", "galactic_pan": "银河巡礼", "deep_drift": "深空静漂",
    "orbit_reveal": "环绕揭幕", "galaxy_flyby": "星系掠飞", "nebula_canyon": "星云峡谷",
    "starfield_return": "回望星海",
    "crane_rise": "云海升镜", "spiral_dive": "螺旋俯冲",
}

# Saved projects keep their original paths without putting retired modes back in the picker.
_LEGACY_CAMERAS = {
    "starship_voyage": ("星际飞船穿越", "stellar_journey"),
    "elliptical": ("椭圆横掠", "orbit_reveal"),
    "cloud_drift": ("云间漫游", "nebula_canyon"),
    "cloud_volume": ("云体穿行", "nebula_canyon"),
    "cloud_reveal": ("穿云追光", "orbit_reveal"),
    "cloud_immersion": ("沉浸穿云", "nebula_canyon"),
    "push_in": ("深邃直推", "stellar_journey"),
    "breathe": ("轻柔呼吸视差", "deep_drift"),
    "multi_focus": ("多点巡航", "galactic_pan"),
    "turntable": ("环绕主体", "orbit_reveal"),
    "s_glide": ("S 形滑行", "nebula_canyon"),
    "dual_focus": ("双焦点巡航", "galactic_pan"),
    "cinematic": ("电影运镜", "orbit_reveal"),
    "interstellar": ("星际穿行", "stellar_journey"),
}


def preset_camera(camera: CameraExportConfig) -> CameraExportConfig:
    """Adapt a named preset for a new shot without changing the saved preset or project."""
    if camera.camera_mode in CAMERA_LABELS:
        return camera
    _, replacement = _LEGACY_CAMERAS[camera.camera_mode]
    return replace(camera, camera_mode=replacement,
                   dolly_fraction=min(camera.dolly_fraction, .60),
                   orbit_deg=min(camera.orbit_deg, 30.) if camera.orbit_deg is not None else None)


def shot_label(camera: CameraExportConfig) -> str:
    if camera.authored:
        return f"自由运镜 · {len(camera.view_keys)} 个机位"
    return camera_label(camera.camera_mode) + (" · 反向" if camera.reverse_motion else "")


def camera_label(mode: str) -> str:
    if mode in CAMERA_LABELS:
        return CAMERA_LABELS[mode]
    label, _ = _LEGACY_CAMERAS.get(mode, (mode, None))
    return f"{label} · 旧工程"


_ASSETS = {"sample_path": "原片或样本目录", "starless_path": "无星图层", "stars_path": "星点图层",
           "depth_map_path": "深度图", "thickness_map_path": "厚度图"}


def read_recent(path: Path) -> dict[Path, tuple[str, str]]:
    """Read labels only. Never touch the recorded drives during startup."""
    entries = {}
    try:
        with path.open("rb") as stream:
            data = json.loads(stream.read(65536))
        if isinstance(data, list):
            for row in data[-3:]:
                if (isinstance(row, list) and len(row) == 3
                        and all(isinstance(v, str) and "\0" not in v for v in row)):
                    file = Path(row[0])
                    if file.is_absolute() and is_project_path(file):
                        entries[file] = row[1][:48], row[2][:96]
    except (OSError, ValueError, RecursionError):
        pass
    return entries


def write_recent(path: Path, projects: dict) -> None:
    atomic_write_json(path, [[str(p), mode, label] for p, (_, mode, label) in projects.items()])


def relink(state: ProjectState, choose) -> ProjectState | None:
    """A selection may also repair sibling layers from that exact directory."""
    cfg = state.scene_config
    moves, updates = {}, {}
    for field, title in _ASSETS.items():
        old = getattr(cfg, field)
        if old is None or (old.is_file() or (field == "sample_path" and old.is_dir())):
            continue
        directory = field == "sample_path" and old.suffix.lower() not in _SUPPORTED_EXTS
        candidate = moves.get(old.parent, old.parent) / old.name
        if not candidate.is_file():
            candidate = choose(title, old, directory)
            if candidate is None:
                return None
            if not candidate.is_file() and not (field == "sample_path" and candidate.is_dir()):
                raise ValueError(f"无法定位{title} · {candidate}")
            if candidate.is_dir():
                moves[old] = candidate
            moves[old.parent] = candidate.parent
        updates[field] = candidate
    return replace(state, scene_config=replace(cfg, **updates)) if updates else state


def ask_unsaved(window, name: str, *, sequence: bool = False):
    from PySide6.QtWidgets import QMessageBox

    dialog = QMessageBox(window)
    dialog.setWindowTitle("保存编排" if sequence else "保存工程")
    dialog.setText(f"要保存对「{name}」的修改吗？")
    dialog.setInformativeText("编排单独保存为 .dscut 文件，未保存的修改将在退出后丢失。" if sequence
                              else "稍后可以从自动保存恢复上次会话。")
    dialog.setIcon(QMessageBox.Icon.Question)
    buttons = QMessageBox.StandardButton
    dialog.setStandardButtons(buttons.Save | buttons.Discard | buttons.Cancel)
    for role, text in ((buttons.Save, "保存"), (buttons.Discard, "不保存"), (buttons.Cancel, "取消")):
        dialog.button(role).setText(text)
    dialog.setDefaultButton(buttons.Save)
    dialog.setEscapeButton(buttons.Cancel)
    return dialog.exec()
