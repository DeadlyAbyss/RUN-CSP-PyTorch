from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional

from tqdm import tqdm

from . import data
from .csp import (
    CSP_Instance,
    Constraint_Language,
    is_language,
    max_2sat_language,
)
from .models import Max_2SAT_Network, Max_IS_Network, RUN_CSP
from .utils import data_path_debug_lines, list_files, models_root, resolve_data_path


def build_language(task_config: dict[str, Any]) -> Constraint_Language:
    language_config = task_config["model"]["language"]
    language_type = language_config["type"]
    if language_type == "coloring":
        return Constraint_Language.get_coloring_language(int(language_config["n_colors"]))
    if language_type == "max_2sat":
        return max_2sat_language
    if language_type == "independent_set":
        return is_language
    raise ValueError(f"Unsupported language type: {language_type}")


def task_replicas(task_config: dict[str, Any], requested_replica: Optional[int]) -> list[Optional[int]]:
    replicas = task_config["model"].get("replicas")
    if requested_replica is not None:
        return [requested_replica]
    if replicas:
        return list(replicas)
    return [None]


def model_name(task_config: dict[str, Any], replica: Optional[int] = None, suffix: str = "") -> str:
    model_config = task_config["model"]
    if replica is not None:
        name = model_config["model_name_template"].format(replica=replica)
    else:
        name = model_config["model_name"]
    if suffix:
        name = f"{name}_{suffix}"
    return name


def model_dir(task_config: dict[str, Any], replica: Optional[int] = None, suffix: str = "") -> Path:
    return models_root() / model_name(task_config, replica=replica, suffix=suffix)


def build_network(task_config: dict[str, Any], model_path: Path, device: Optional[str] = None):
    if (model_path / "model_best.pt").is_file():
        raise FileExistsError(
            f"Refusing to train on an existing model directory: {model_path}. "
            "Delete it manually or use a different model suffix."
        )
    model_config = task_config["model"]
    model_type = model_config["type"]
    architecture = model_config.get("architecture", "baseline")
    state_size = int(model_config.get("state_size", 128))
    if architecture != "baseline":
        raise ValueError(f"Unsupported model architecture: {architecture}")
    if model_type == "run_csp":
        return RUN_CSP(str(model_path), build_language(task_config), state_size=state_size, device=device)
    if model_type == "max_2sat":
        return Max_2SAT_Network(str(model_path), state_size=state_size, device=device)
    if model_type == "max_is":
        kappa = float(model_config.get("kappa", 1.0))
        return Max_IS_Network(str(model_path), kappa=kappa, state_size=state_size, device=device)
    raise ValueError(f"Unsupported model type: {model_type}")


def load_network(task_config: dict[str, Any], model_path: Path, device: Optional[str] = None):
    model_config = task_config["model"]
    model_type = model_config["type"]
    architecture = model_config.get("architecture", "baseline")
    if architecture != "baseline":
        raise ValueError(f"Unsupported model architecture: {architecture}")
    if model_type == "max_is":
        return Max_IS_Network.load(str(model_path), device=device)
    if model_type == "max_2sat":
        return Max_2SAT_Network.load(str(model_path), device=device)
    return RUN_CSP.load(str(model_path), device=device)
def _graph_instance(path: Path, language: Constraint_Language, relation: str) -> CSP_Instance:
    graph = data.load_dimacs_graph(str(path))
    return CSP_Instance.graph_to_csp_instance(graph, language, relation, name=str(path))


def _cnf_instance(path: Path, weighted: bool = False) -> CSP_Instance:
    formula = data.load_dimacs_cnf(str(path), weighted=weighted)
    if weighted:
        clauses, weights = formula
        return CSP_Instance.cnf_to_instance(clauses, clause_weights=weights, name=str(path))
    return CSP_Instance.cnf_to_instance(formula, name=str(path))


def load_instances(
    task_config: dict[str, Any],
    dataset_path: str,
    dataset_format: str,
    max_instances: Optional[int] = None,
) -> list[CSP_Instance]:
    root = resolve_data_path(dataset_path)
    language = build_language(task_config)
    relation = task_config["model"].get("relation", "NEQ")
    weighted = bool(task_config.get("data", {}).get("weighted", False))

    if dataset_format == "graph":
        paths = list_files(root, "*.dimacs", max_instances=max_instances)
        if not paths:
            print("\n".join(data_path_debug_lines(dataset_path, ".dimacs")))
        return [_graph_instance(p, language, relation) for p in tqdm(paths, desc=f"load {root.name}")]
    if dataset_format == "cnf":
        ext = "*.wcnf" if weighted else "*.cnf"
        paths = list_files(root, ext, max_instances=max_instances)
        if not paths:
            print("\n".join(data_path_debug_lines(dataset_path, ext[1:])))
        return [_cnf_instance(p, weighted=weighted) for p in tqdm(paths, desc=f"load {root.name}")]
    raise ValueError(f"Unsupported dataset format: {dataset_format}")


def load_training_batches(
    task_config: dict[str, Any],
    max_instances: Optional[int] = None,
) -> list[CSP_Instance]:
    train_config = task_config["train"]
    instances = load_instances(
        task_config,
        train_config["dataset"],
        train_config["format"],
        max_instances=max_instances,
    )
    if train_config.get("shuffle", True):
        random.shuffle(instances)
    if not instances:
        raise ValueError(
            f"No training instances loaded from {train_config['dataset']}. "
            "Check configs/paths.json:data_root and the dataset path/name/case."
        )
    return CSP_Instance.batch_instances(instances, int(train_config["batch_size"]))
