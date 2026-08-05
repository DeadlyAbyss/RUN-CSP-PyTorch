from __future__ import annotations

import datetime as dt
import time
from pathlib import Path
from typing import Any, Optional

from tqdm import tqdm

from .csp import CSP_Instance
from .maxis_evaluation import (
    PAPER_REPAIR,
    maxis_result_sort_key,
    normalize_maxis_eval_mode,
)
from .models import Max_IS_Network, RUN_CSP
from .task_registry import load_instances, load_network, model_dir, model_name, task_replicas
from .utils import (
    chunk_sizes,
    clear_cuda_cache,
    inference_root,
    load_task_config,
    mean,
    set_seed,
    std,
    write_json,
    write_lines,
)


def best_csp_prediction(
    network: RUN_CSP,
    instance: CSP_Instance,
    t_max: int,
    attempts: int,
    attempt_chunk_size: Optional[int],
) -> dict[str, Any]:
    best = None
    pending = chunk_sizes(attempts, attempt_chunk_size)
    while pending:
        size = pending.pop(0)
        try:
            out = network.predict_boosted(instance, iterations=t_max, attempts=size)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            clear_cuda_cache()
            if size <= 1:
                raise
            left = size // 2
            right = size - left
            print(f"OOM at attempt chunk {size}; retrying as {left}+{right}.")
            pending = [left, right] + pending
            continue
        conflicts = int(instance.count_conflicts(out["assignment"]))
        item = {
            "assignment": out["assignment"],
            "conflicts": conflicts,
            "conflict_ratio": conflicts / max(instance.n_clauses, 1),
        }
        if best is None or item["conflicts"] < best["conflicts"]:
            best = item
    assert best is not None
    return best


def best_is_prediction(
    network: Max_IS_Network,
    instance: CSP_Instance,
    t_max: int,
    attempts: int,
    attempt_chunk_size: Optional[int],
    maxis_eval_mode: str = PAPER_REPAIR,
) -> dict[str, Any]:
    mode = normalize_maxis_eval_mode(maxis_eval_mode)
    best = None
    best_paper = None
    best_legacy = None
    completed_attempts = 0
    pending = chunk_sizes(attempts, attempt_chunk_size)
    while pending:
        size = pending.pop(0)
        try:
            out = network.predict_boosted_and_corrected(
                instance,
                iterations=t_max,
                attempts=size,
                maxis_eval_mode=mode,
                attempt_offset=completed_attempts,
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            clear_cuda_cache()
            if size <= 1:
                raise
            else:
                left = size // 2
                right = size - left
                print(f"OOM at attempt chunk {size}; retrying as {left}+{right}.")
                pending = [left, right] + pending
                continue
        item = dict(out)
        if best is None or maxis_result_sort_key(item) > maxis_result_sort_key(best):
            best = item
        paper_key = (
            int(out["paper_repair_best_size"]),
            -int(out["paper_repair_best_raw_conflict_edges"]),
            int(out["paper_repair_best_raw_selected_size"]),
            -int(out["paper_repair_best_attempt"]),
            -int(out["paper_repair_best_iteration"]),
        )
        if best_paper is None or paper_key > best_paper[0]:
            best_paper = (paper_key, dict(out))
        legacy_key = (
            int(out["official_legacy_best_score"]),
            -int(out["official_legacy_best_attempt"]),
            -int(out["official_legacy_best_iteration"]),
        )
        if best_legacy is None or legacy_key > best_legacy[0]:
            best_legacy = (legacy_key, dict(out))
        completed_attempts += size
    assert best is not None
    assert best_paper is not None and best_legacy is not None
    paper = best_paper[1]
    legacy = best_legacy[1]
    for key in (
        "paper_repair_best_size",
        "paper_repair_best_raw_conflict_edges",
        "paper_repair_best_raw_selected_size",
        "paper_repair_best_attempt",
        "paper_repair_best_iteration",
    ):
        best[key] = paper[key]
    for key in (
        "official_legacy_best_score",
        "official_legacy_best_attempt",
        "official_legacy_best_iteration",
    ):
        best[key] = legacy[key]
    window_start = 0 if mode == PAPER_REPAIR else max(0, t_max - 10)
    best["candidate_window"] = {
        "policy": "all_iterations" if mode == PAPER_REPAIR else "last_10_iterations",
        "start": window_start,
        "stop": t_max,
    }
    best["candidate_count"] = attempts * (t_max - window_start)
    return best


def _row_for_prediction(task_config: dict[str, Any], instance: CSP_Instance, out: dict[str, Any]) -> dict[str, Any]:
    task_type = task_config["model"]["type"]
    row = {
        "instance": instance.name or "",
        "n_variables": instance.n_variables,
        "n_clauses": instance.n_clauses,
        "conflicts": out["conflicts"],
        "conflict_ratio": out["conflict_ratio"],
    }
    if task_config["task"] == "3col":
        row["success"] = 1 if out["conflicts"] == 0 else 0
    elif task_config["task"] == "maxcut":
        row["cut_size"] = instance.n_clauses - out["conflicts"]
    elif task_type == "max_2sat":
        row["satisfied_ratio"] = 1.0 - out["conflict_ratio"]
    elif task_type == "max_is":
        row.update({
            "raw_selected_size": int(out["raw_selected_size"]),
            "raw_conflict_edges": int(out["raw_conflict_edges"]),
            "legacy_corrected_score": int(out["legacy_corrected_score"]),
            "repaired_size": int(out["repaired_size"]),
            "repaired_conflict_edges": int(out["repaired_conflict_edges"]),
            "repaired_ratio": (
                float(out["repaired_size"]) / max(instance.n_variables, 1)
            ),
            "is_size": int(out["repaired_size"]),
            "best_attempt": int(out["best_attempt"]),
            "best_iteration": int(out["best_iteration"]),
            "candidate_window": out["candidate_window"],
            "evaluation_mode": out["evaluation_mode"],
            "paper_repair_best_size": int(out["paper_repair_best_size"]),
            "paper_repair_best_attempt": int(out["paper_repair_best_attempt"]),
            "paper_repair_best_iteration": int(out["paper_repair_best_iteration"]),
            "official_legacy_best_score": int(out["official_legacy_best_score"]),
            "official_legacy_best_attempt": int(out["official_legacy_best_attempt"]),
            "official_legacy_best_iteration": int(out["official_legacy_best_iteration"]),
        })
    return row


def evaluate_model_on_dataset(
    task_config: dict[str, Any],
    network,
    dataset_config: dict[str, Any],
    max_instances: Optional[int] = None,
    seed: Optional[int] = None,
) -> list[dict[str, Any]]:
    infer_config = task_config["infer"]
    t_max = int(infer_config["t_max"])
    attempts = int(infer_config["attempts"])
    maxis_eval_mode = normalize_maxis_eval_mode(
        infer_config.get("maxis_eval_mode", PAPER_REPAIR)
    )
    chunk = infer_config.get("attempt_chunk_size")
    chunk = int(chunk) if chunk else None
    limit = max_instances if max_instances is not None else infer_config.get("max_instances")
    instances = load_instances(task_config, dataset_config["path"], dataset_config["format"], limit)
    rows = []
    progress = tqdm(
        instances,
        desc=f"Infer {dataset_config['name']}",
        unit="inst",
        dynamic_ncols=True,
    )
    for i, instance in enumerate(progress, 1):
        if task_config["model"]["type"] == "max_is":
            started = time.perf_counter()
            out = best_is_prediction(
                network,
                instance,
                t_max,
                attempts,
                chunk,
                maxis_eval_mode=maxis_eval_mode,
            )
        else:
            out = best_csp_prediction(network, instance, t_max, attempts, chunk)
        row = _row_for_prediction(task_config, instance, out)
        if task_config["model"]["type"] == "max_is":
            row["graph_id"] = instance.name or str(i)
            row["seed"] = seed
            row["attempts"] = attempts
            row["iterations"] = t_max
            row["inference_time"] = time.perf_counter() - started
        row["dataset"] = dataset_config["name"]
        row["group"] = dataset_config.get("group", "")
        row["index"] = i
        rows.append(row)
        if "conflicts" in row:
            progress.set_postfix(conflicts=row["conflicts"])
    return rows


def summarize_rows(task_config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        "n_instances": len(rows),
        "mean_conflicts": mean(float(r["conflicts"]) for r in rows),
        "mean_conflict_ratio": mean(float(r["conflict_ratio"]) for r in rows),
    }
    task = task_config["task"]
    if task == "3col":
        summary["success_rate"] = mean(float(r["success"]) for r in rows)
    elif task == "maxcut":
        summary["mean_cut_size"] = mean(float(r["cut_size"]) for r in rows)
    elif task_config["model"]["type"] == "max_2sat":
        summary["mean_satisfied_ratio"] = mean(float(r["satisfied_ratio"]) for r in rows)
    elif task_config["model"]["type"] == "max_is":
        repaired_sizes = [float(r["repaired_size"]) for r in rows]
        summary["mean_repaired_size"] = mean(repaired_sizes)
        summary["std_repaired_size"] = std(repaired_sizes)
        summary["mean_repaired_ratio"] = mean(float(r["repaired_ratio"]) for r in rows)
        summary["mean_raw_selected_size"] = mean(float(r["raw_selected_size"]) for r in rows)
        summary["mean_raw_conflict_edges"] = mean(float(r["raw_conflict_edges"]) for r in rows)
        summary["mean_legacy_corrected_score"] = mean(
            float(r["legacy_corrected_score"]) for r in rows
        )
        summary["mean_official_legacy_best_score"] = mean(
            float(r["official_legacy_best_score"]) for r in rows
        )
        summary["mean_is_size"] = summary["mean_repaired_size"]
        summary["std_is_size"] = summary["std_repaired_size"]
    return summary


def format_task_report(task_config: dict[str, Any], results: list[dict[str, Any]]) -> list[str]:
    infer_config = task_config["infer"]
    lines = [
        f"# {task_config['task']} inference report",
        "",
        f"t_max: {infer_config['t_max']}",
        f"attempts: {infer_config['attempts']}",
        f"attempt_chunk_size: {infer_config.get('attempt_chunk_size') or 'none'}",
        "",
        "Metric units:",
        "- conflicts: unsatisfied constraints, conflict edges, or unsatisfied clauses.",
        "- conflict_ratio: conflicts / n_clauses; lower is better.",
        "- task-specific metrics are derived from the same prediction.",
        "",
    ]
    for item in results:
        if "error" in item:
            lines.extend([
                f"## model={item['model']}",
                f"ERROR: {item['error']}",
                "",
            ])
            continue
        summary = item["summary"]
        lines.extend([
            f"## model={item['model']} dataset={item['dataset']}",
            f"instances: {summary['n_instances']}",
            f"mean_conflicts: {summary['mean_conflicts']}",
            f"mean_conflict_ratio: {summary['mean_conflict_ratio']}",
        ])
        if "success_rate" in summary:
            lines.append(f"success_rate: {summary['success_rate']} ({summary['success_rate'] * 100.0 if summary['success_rate'] is not None else None}%)")
        if "mean_cut_size" in summary:
            lines.append(f"mean_cut_size: {summary['mean_cut_size']} edges")
        if "mean_satisfied_ratio" in summary:
            value = summary["mean_satisfied_ratio"]
            lines.append(f"mean_satisfied_ratio: {value} ({value * 100.0 if value is not None else None}%)")
        if "mean_is_size" in summary:
            lines.append(f"evaluation_mode: {task_config['infer'].get('maxis_eval_mode', PAPER_REPAIR)}")
            lines.append(f"mean_repaired_size: {summary['mean_repaired_size']} vertices")
            lines.append(f"std_repaired_size: {summary['std_repaired_size']} vertices")
            lines.append(
                "mean_official_legacy_best_score: "
                f"{summary['mean_official_legacy_best_score']} vertices"
            )
        lines.append("")
    return lines


def infer_task(
    task: str,
    output_dir: Optional[Path] = None,
    replica: Optional[int] = None,
    model_suffix: str = "",
    max_instances: Optional[int] = None,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    maxis_eval_mode: Optional[str] = None,
    output_name_suffix: Optional[str] = None,
) -> dict[str, Any]:
    set_seed(seed)
    task_config = load_task_config(task)
    if task_config["model"]["type"] == "max_is":
        task_config["infer"]["maxis_eval_mode"] = normalize_maxis_eval_mode(
            maxis_eval_mode or task_config["infer"].get("maxis_eval_mode", PAPER_REPAIR)
        )
    if output_dir is None:
        output_dir = inference_root() / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    all_rows = []
    for rep in task_replicas(task_config, replica):
        name = model_name(task_config, rep, model_suffix)
        path = model_dir(task_config, rep, model_suffix)
        if not (path / "parameters.json").is_file() or not (path / "model_best.pt").is_file():
            results.append({
                "model": name,
                "dataset": "",
                "summary": {"n_instances": 0},
                "error": f"missing complete model checkpoint: {path}",
            })
            continue
        network = load_network(task_config, path, device=device)
        for dataset_config in task_config["infer"]["datasets"]:
            rows = evaluate_model_on_dataset(
                task_config,
                network,
                dataset_config,
                max_instances=max_instances,
                seed=seed,
            )
            for row in rows:
                row["model"] = name
                row["model_name"] = name
                row["task"] = task
            all_rows.extend(rows)
            results.append({
                "model": name,
                "dataset": dataset_config["name"],
                "summary": summarize_rows(task_config, rows),
            })
        del network
        clear_cuda_cache()

    report = {
        "task": task,
        "output_dir": str(output_dir),
        "complete": True,
        "evaluation_protocol": (
            task_config["infer"].get("maxis_eval_mode")
            if task_config["model"]["type"] == "max_is"
            else "standard"
        ),
        "results": results,
        "rows": all_rows,
    }
    if task_config["model"]["type"] == "max_is":
        suffix = output_name_suffix or (
            f"{task_config['infer']['maxis_eval_mode']}_eval_v2"
        )
        file_stem = f"{task}_{suffix}"
    else:
        file_stem = task
    report["file_stem"] = file_stem
    write_json(output_dir / f"{file_stem}.json", report)
    write_lines(output_dir / f"{file_stem}.txt", format_task_report(task_config, results))
    return report
