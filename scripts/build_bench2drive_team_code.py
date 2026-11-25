#!/usr/bin/env python3
"""Assemble one compact planner adapter for a Bench2Drive checkout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evaluation" / "bench2drive"

PLANNERS = {
    "pluto": {"route": "vector", "files": ("feature.py", "tool.py")},
    "bev_mask": {"route": "raster", "files": ("tool.py",)},
    "bev_rgb": {"route": "raster", "files": ("tool.py",)},
    "instructdriver": {"route": "raster", "files": ("tool.py", "instruction.txt")},
    "diffusion": {"route": "vector", "files": ("tool.py",)},
}


def copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("planner", choices=PLANNERS)
    parser.add_argument("destination", type=Path, help="new or empty team_code directory")
    args = parser.parse_args()
    if args.destination.exists() and any(args.destination.iterdir()):
        parser.error(f"destination is not empty: {args.destination}")

    spec = PLANNERS[args.planner]
    planner = SOURCE / args.planner
    common = SOURCE / "common"
    copy(planner / "agent.py", args.destination / "agent.py")
    copy(common / "config.py", args.destination / "config.py")
    route_variant = str(spec["route"])
    copy(common / f"{route_variant}_route_planner.py", args.destination / "planner.py")
    copy(common / f"{route_variant}_privileged_route_planner.py", args.destination / "privileged_route_planner.py")
    copy(common / "pid_controller.py", args.destination / "pid_controller.py")
    for name in spec["files"]:
        copy(planner / name, args.destination / name)


if __name__ == "__main__":
    main()
