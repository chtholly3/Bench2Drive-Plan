#!/usr/bin/env python3
"""Import the local Bench2Drive agents into the compact evaluation layout.

This is intentionally a maintainer tool: source locations are explicit so an
import is reviewable, and generated evaluation code never contains checkpoints,
results, caches, or a copy of Bench2Drive itself.
"""

from __future__ import annotations

import ast
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation" / "bench2drive"
SWYL = Path("/data/swyl/Bench2Drive-main/leaderboard")
WSZ = Path("/data/wangshengzhe/b2d/Bench2Drive/leaderboard")


FILES = {
    "common/config.py": SWYL / "team_code_pluto/config.py",
    "common/vector/pid_controller.py": SWYL / "team_code_pluto/pid_controller.py",
    "common/vector/planner.py": SWYL / "team_code_pluto/planner.py",
    "common/vector/privileged_route_planner.py": SWYL / "team_code_pluto/privileged_route_planner.py",
    "common/raster/pid_controller.py": SWYL / "team_code_mask/pid_controller.py",
    "common/raster/planner.py": SWYL / "team_code_mask/planner.py",
    "common/raster/privileged_route_planner.py": SWYL / "team_code_mask/privileged_route_planner.py",
    "common/instructdriver/pid_controller.py": SWYL / "team_code_ins/pid_controller.py",
    "common/diffusion/pid_controller.py": WSZ / "team_code_gt/pid_controller.py",
    "pluto/agent.py": SWYL / "team_code_pluto/pluto_agent.py",
    "pluto/feature.py": SWYL / "team_code_pluto/pluto_feature.py",
    "pluto/tool.py": SWYL / "team_code_pluto/pluto_tool.py",
    "bev_mask/agent.py": SWYL / "team_code_mask/raster_agent.py",
    "bev_mask/tool.py": SWYL / "team_code_mask/raster_tool.py",
    "bev_rgb/agent.py": SWYL / "team_code_rgb/raster_agent.py",
    "bev_rgb/tool.py": SWYL / "team_code_rgb/raster_tool.py",
    "instructdriver/agent.py": SWYL / "team_code_ins/ins_agent.py",
    "instructdriver/tool.py": SWYL / "team_code_ins/ins_tool.py",
    "instructdriver/instruction.txt": SWYL / "team_code_ins/instruction.txt",
    "diffusion/agent.py": WSZ / "team_code_gt/diffusion_agent.py",
    "diffusion/tool.py": WSZ / "team_code_gt/diffusion_tool.py",
}


REPLACEMENTS = {
    "import pluto_tool as tool": "import tool",
    "from pluto_feature import PlutoFeature": "from feature import PlutoFeature",
    "import raster_tool as tool": "import tool",
    "import ins_tool as tool": "import tool",
    "import diffusion_tool as tool": "import tool",
    "_map_dir='/data/swyl/b2d_map_h5'": "_map_dir = os.environ['B2D_RASTER_MAPS']",
    'base_model_path = "/data/qwen_ckpt/Qwen/Qwen2.5-1.5B-Instruct"': "base_model_path = os.environ['B2D_INSTRUCT_BASE_MODEL']",
    'lora_adapter_path = "/data/qwen_ckpt/checkpoint-22017"': "lora_adapter_path = os.environ['B2D_INSTRUCT_ADAPTER']",
    "full_cache_dir = '/data/swyl/b2d-cache/AAmap_cache'": "full_cache_dir = os.environ['B2D_MAP_CACHE']",
    "CACHE_PATH = '/data/wangshengzhe/b2d/AAmap_cache'": "CACHE_PATH = os.environ['B2D_MAP_CACHE']",
    "SPEED_LIMIT_PATH = '/data/wangshengzhe/b2d/speed_limits'": "SPEED_LIMIT_PATH = os.environ['B2D_SPEED_LIMITS']",
}


class RemoveEvaluationArtifacts(ast.NodeTransformer):
    """Drop disabled frame dumps and plotting helpers without touching planner state."""

    @staticmethod
    def _mentions_save_path(node: ast.AST) -> bool:
        return any(isinstance(item, ast.Name) and item.id == "SAVE_PATH" for item in ast.walk(node))

    @staticmethod
    def _plots_to_file(node: ast.AST) -> bool:
        return any(
            isinstance(item, ast.Call)
            and isinstance(item.func, ast.Attribute)
            and item.func.attr in {"savefig", "imshow"}
            for item in ast.walk(node)
        )

    def visit_If(self, node: ast.If):  # type: ignore[override]
        if self._mentions_save_path(node.test):
            return None
        return self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign):  # type: ignore[override]
        if any(isinstance(target, ast.Name) and target.id == "SAVE_PATH" for target in node.targets):
            return None
        return self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr):  # type: ignore[override]
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "print":
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):  # type: ignore[override]
        if node.name == "save" or self._plots_to_file(node):
            return None
        return self.generic_visit(node)


def clean_python(path: Path) -> None:
    text = path.read_text(encoding="utf-8-sig")
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    tree = ast.parse(text)
    tree = RemoveEvaluationArtifacts().visit(tree)
    ast.fix_missing_locations(tree)
    rendered = ast.unparse(tree)
    path.write_text("\n".join(line.rstrip() for line in rendered.splitlines()) + "\n", encoding="utf-8")


def main() -> None:
    for relative, source in FILES.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = OUT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if destination.suffix == ".py":
            clean_python(destination)
        else:
            text = destination.read_text(encoding="utf-8-sig")
            destination.write_text("\n".join(line.rstrip() for line in text.splitlines()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
