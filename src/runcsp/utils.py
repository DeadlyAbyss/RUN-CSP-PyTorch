from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = PROJECT_ROOT / "configs"
TASK_CONFIG_ROOT = CONFIG_ROOT / "tasks"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_paths_config() -> dict[str, Any]:
    return load_json(CONFIG_ROOT / "paths.json")


def load_task_config(task: str) -> dict[str, Any]:
    return load_json(TASK_CONFIG_ROOT / f"{task}.json")


def available_tasks() -> list[str]:
    return sorted(p.stem for p in TASK_CONFIG_ROOT.glob("*.json"))


def project_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def data_root() -> Path:
    raw = load_paths_config()["data_root"]
    path = Path(os.path.expandvars(os.path.expanduser(raw)))
    return path if path.is_absolute() else PROJECT_ROOT / path


def data_root_candidates() -> list[Path]:
    configured = data_root()
    roots = [
        configured,
        configured / "data",
    ]
    if configured.name.lower() == "data":
        roots.append(configured.parent)

    env_root = os.environ.get("RUNCSP_DATA_ROOT")
    if env_root:
        expanded = Path(os.path.expandvars(os.path.expanduser(env_root)))
        roots = [expanded, expanded / "data"] + roots

    deduped: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key not in seen:
            deduped.append(root)
            seen.add(key)
    return deduped


def models_root() -> Path:
    return project_path(load_paths_config().get("models_root", "models"))


def inference_root() -> Path:
    return project_path(load_paths_config().get("inference_root", "outputs/inference"))


def resolve_data_path(relative_path: str | Path) -> Path:
    relative_path = Path(relative_path)
    if relative_path.is_absolute():
        return relative_path
    candidates = [root / relative_path for root in data_root_candidates()]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def natural_key(value: str) -> list[Any]:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", value)]


def list_files(root: Path, pattern: str, max_instances: Optional[int] = None) -> list[Path]:
    if not root.is_dir():
        return []
    if pattern.startswith("*.") and pattern.count("*") == 1:
        suffix = pattern[1:].lower()
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == suffix]
    else:
        files = list(root.rglob(pattern))
    files = sorted(files, key=lambda p: natural_key(str(p.relative_to(root))))
    if max_instances is not None and max_instances > 0:
        files = files[:max_instances]
    return files


def data_path_debug_lines(relative_path: str | Path, expected_suffix: str | None = None) -> list[str]:
    root = resolve_data_path(relative_path)
    path_value = Path(relative_path)
    candidates = []
    if not path_value.is_absolute():
        candidates = [candidate / path_value for candidate in data_root_candidates()]
    lines = [
        "Dataset debug:",
        f"  configured path: {relative_path}",
        f"  resolved path: {root}",
        f"  exists: {root.exists()}",
        f"  is_dir: {root.is_dir()}",
    ]
    if candidates:
        lines.append("  candidate paths:")
        for candidate in candidates:
            lines.append(f"    {candidate} | exists={candidate.exists()} | is_dir={candidate.is_dir()}")
    if expected_suffix:
        lines.append(f"  expected suffix: {expected_suffix}")
    if not root.is_dir():
        parent = root.parent
        lines.append(f"  parent exists: {parent.exists()} ({parent})")
        if parent.is_dir():
            lines.append("  first parent entries:")
            for item in sorted(parent.iterdir(), key=lambda p: p.name.lower())[:20]:
                lines.append(f"    {item.name}")
        return lines
    files = [p for p in root.rglob("*") if p.is_file()]
    lines.append(f"  total files under resolved path: {len(files)}")
    suffix_counts: dict[str, int] = {}
    for path in files:
        suffix = path.suffix or "<no_suffix>"
        suffix_counts[suffix] = suffix_counts.get(suffix, 0) + 1
    lines.append(f"  suffix counts: {dict(sorted(suffix_counts.items()))}")
    lines.append("  first files:")
    for path in sorted(files, key=lambda p: str(p.relative_to(root)).lower())[:20]:
        lines.append(f"    {path.relative_to(root)}")
    return lines


def chunk_sizes(attempts: int, chunk: Optional[int]) -> list[int]:
    if not chunk or chunk <= 0 or chunk >= attempts:
        return [attempts]
    sizes = [chunk] * (attempts // chunk)
    remainder = attempts % chunk
    if remainder:
        sizes.append(remainder)
    return sizes


def mean(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    return float(np.mean(values)) if values else None


def std(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    return float(np.std(values)) if values else None


def set_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_runtime() -> None:
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_lines(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
