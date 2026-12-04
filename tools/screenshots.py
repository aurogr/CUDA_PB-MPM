# /// script
# requires-python = ">=3.10"
# ///
"""Render the README images with mpm_viewer.

    uv run tools/screenshots.py                    # all shots into docs/images/
    uv run tools/screenshots.py viewer_panel       # only some

Each shot runs a scene in the viewer for a number of frames (the viewer keeps real time, so
at 50-60 fps 100 frames is about 2 s of simulated time when the GPU keeps up) and saves the
last frame. Keep the mouse and keyboard away from the window while it runs: the viewer
reacts to input (C, H, ...) when it has focus.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"

# name -> (scene, frames, extra arguments)
SHOTS: dict[str, tuple[str, int, list[str]]] = {
    "viewer_panel": ("scenes/legacy_2d.toml", 150,
                     ["--set", "emitters.0.enabled=true", "--set", "emitters.0.material=snow"]),
    "viewer_3d_panel": ("scenes/neohookean_drop_3d.toml", 45, ["--color", "speed"]),
    "legacy_3d_water": ("scenes/legacy_3d.toml", 120, ["--hide-ui", "--set", "emitters.0.enabled=true"]),
    "elastic_drop_2d": ("scenes/elastic_drop_2d.toml", 75, ["--hide-ui"]),
    "elastic_ramp_3d": ("scenes/elastic_ramp_3d.toml", 50, ["--hide-ui"]),
    "neohookean_drop_3d_speed": ("scenes/neohookean_drop_3d.toml", 30, ["--hide-ui", "--color", "speed"]),
    "cantilever_3d": ("scenes/bench/cantilever_3d.toml", 60, ["--hide-ui"]),
    "twisting_bar_3d": ("scenes/bench/twisting_bar_3d.toml", 12, ["--hide-ui", "--color", "speed"]),
    "two_balls_3d_volume": ("scenes/bench/two_balls_3d.toml", 9, ["--hide-ui", "--color", "volume"]),
}


def main() -> None:
    viewer = ROOT / "build" / "bin" / "Release" / ("mpm_viewer.exe" if sys.platform == "win32" else "mpm_viewer")
    names = sys.argv[1:] or list(SHOTS)
    unknown = [n for n in names if n not in SHOTS]
    if unknown:
        raise SystemExit(f"unknown shot(s): {', '.join(unknown)}; known: {', '.join(SHOTS)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        scene, frames, extra = SHOTS[name]
        out = OUT / f"{name}.png"
        cmd = [str(viewer), str(ROOT / scene), "--frames", str(frames), "--screenshot", str(out), *extra]
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"{out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
