"""Build a short, offline sequence from the three public sample photographs."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig
from deepskycraft.project_io import ProjectState
from deepskycraft.sequence import Shot, export_cut, load_cut, save_cut


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the edit and MP4")
    args = parser.parse_args()
    samples = Path(__file__).resolve().parents[1] / "datasets" / "samples"
    shots = []
    for sample, mode, transition in [
        ("ngc7000", "nebula_canyon", "cut"),
        ("ic434", "orbit_reveal", "flow"),
        ("ldn1235", "starfield_return", "match"),
    ]:
        photo = (samples / sample / "composite.jpg").resolve(strict=True)
        scene = VolumeSceneConfig(photo, use_gaia=False, prefer_starnet=False)
        camera = CameraExportConfig(camera_mode=mode, duration_sec=4, fps=24,
                                    output_width=960, aspect_preset="16:9")
        shots.append(Shot(ProjectState(scene, camera), transition, 1.0))

    args.output.mkdir(parents=True, exist_ok=False)
    edit = save_cut(args.output / "samples.dscut", shots)
    restored = load_cut(edit)
    if shots != restored:
        raise RuntimeError("Sequence did not round-trip")
    video = args.output / "samples.mp4"
    report = export_cut(restored, video, (960, 540), 24)
    cap = cv2.VideoCapture(str(video))
    decoded = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (540, 960):
                raise RuntimeError(f"Unexpected frame shape {frame.shape}")
            decoded += 1
    finally:
        cap.release()
    if decoded != 240 or report["frames"] != decoded:
        raise RuntimeError(f"Expected 240 frames, decoded {decoded}")
    print(f"{video} ({decoded} frames, 24 fps, 10 seconds)")


if __name__ == "__main__":
    main()
