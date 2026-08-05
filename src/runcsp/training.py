from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .task_registry import build_network, load_training_batches, model_dir, model_name, task_replicas
from .utils import clear_cuda_cache, load_task_config, set_seed, write_json


def _better(value: float, best: Optional[float], mode: str, min_delta: float = 0.0) -> bool:
    if best is None:
        return True
    if mode == "max":
        return value > best + min_delta
    return value < best - min_delta


def train_model(
    task_config: dict[str, Any],
    replica: Optional[int] = None,
    model_suffix: str = "",
    max_instances: Optional[int] = None,
    device: Optional[str] = None,
) -> dict[str, Any]:
    train_config = task_config["train"]
    path = model_dir(task_config, replica=replica, suffix=model_suffix)
    checkpoint_path = path / "model_best.pt"
    if path.exists():
        if checkpoint_path.is_file():
            print(f"Skip existing complete model directory: {path}")
            print("Delete this directory manually or use a different model suffix to train a new model.")
            return {
                "task": task_config["task"],
                "model": model_name(task_config, replica=replica, suffix=model_suffix),
                "model_dir": str(path),
                "replica": replica,
                "status": "skipped_existing_model_dir",
                "checkpoint": str(checkpoint_path),
            }
        print(f"Reusing incomplete model directory without checkpoint: {path}")

    selection_metric = train_config.get("selection_metric", "conflict_ratio")
    selection_mode = train_config.get("selection_mode", "min")
    epochs = int(train_config.get("epochs", 20))
    t_max = int(train_config["t_max"])
    accumulation_steps = int(train_config.get("accumulation_steps", 1))
    early_patience = train_config.get("early_stopping_patience")
    early_patience = int(early_patience) if early_patience is not None else None
    early_min_delta = float(train_config.get("early_stopping_min_delta", 0.0))
    early_min_epochs = int(train_config.get("early_stopping_min_epochs", 0))

    batches = load_training_batches(task_config, max_instances=max_instances)
    network = build_network(task_config, path, device=device)

    history: list[dict[str, Any]] = []
    best_value: Optional[float] = None
    best_epoch: Optional[int] = None
    early_best_value: Optional[float] = None
    bad_epochs = 0
    stopped_early = False
    stop_reason: Optional[str] = None
    for epoch in range(epochs):
        print(f"Epoch: {epoch}")
        if task_config["model"]["type"] == "max_is":
            output = network.train_epoch(batches, iterations=t_max, accumulation_steps=accumulation_steps)
        else:
            output = network.train_epoch(batches, iterations=t_max)
        metric_value = float(output[selection_metric])
        output = {k: float(v) for k, v in output.items()}
        output["epoch"] = epoch
        output["selected_metric"] = selection_metric
        history.append(output)
        print(f"{selection_metric}: {metric_value}")
        if _better(metric_value, best_value, selection_mode, 0.0):
            network.save_checkpoint("best")
            best_value = metric_value
            best_epoch = epoch
        if _better(metric_value, early_best_value, selection_mode, early_min_delta):
            early_best_value = metric_value
            bad_epochs = 0
        else:
            bad_epochs += 1

        if (
            early_patience is not None
            and early_patience > 0
            and epoch + 1 >= early_min_epochs
            and bad_epochs >= early_patience
        ):
            stopped_early = True
            stop_reason = (
                f"no {selection_metric} improvement greater than {early_min_delta} "
                f"for {bad_epochs} epochs"
            )
            print(f"Early stopping at epoch {epoch}: {stop_reason}. Best epoch: {best_epoch}")
            break

    manifest = {
        "task": task_config["task"],
        "model": model_name(task_config, replica=replica, suffix=model_suffix),
        "model_dir": str(path),
        "replica": replica,
        "train_config": train_config,
        "best_metric": selection_metric,
        "best_value": best_value,
        "best_epoch": best_epoch,
        "early_stopping_best_value": early_best_value,
        "requested_epochs": epochs,
        "completed_epochs": len(history),
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "history": history,
    }
    write_json(path / "train_manifest.json", manifest)
    clear_cuda_cache()
    return manifest


def train_task(
    task: str,
    replica: Optional[int] = None,
    model_suffix: str = "",
    max_instances: Optional[int] = None,
    seed: Optional[int] = None,
    device: Optional[str] = None,
) -> list[dict[str, Any]]:
    set_seed(seed)
    task_config = load_task_config(task)
    results = []
    for rep in task_replicas(task_config, replica):
        print(f"\n=== Train task={task} model={model_name(task_config, rep, model_suffix)} ===")
        results.append(
            train_model(
                task_config,
                replica=rep,
                model_suffix=model_suffix,
                max_instances=max_instances,
                device=device,
            )
        )
    return results
