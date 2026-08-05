from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from runcsp.training import train_task
from runcsp.utils import available_tasks, configure_torch_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PyTorch RUN-CSP baseline model.")
    parser.add_argument("--config", required=True, choices=available_tasks())
    parser.add_argument("--replica", type=int)
    parser.add_argument("--model-suffix", default="")
    parser.add_argument("--max-instances", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--data-root", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.data_root is not None:
        os.environ["RUNCSP_DATA_ROOT"] = str(args.data_root.resolve())
    configure_torch_runtime()
    results = train_task(
        task=args.config,
        replica=args.replica,
        model_suffix=args.model_suffix,
        max_instances=args.max_instances,
        seed=args.seed,
        device=args.device,
    )
    for result in results:
        print(f"{result['model']}: {result.get('status', 'trained')} -> {result['model_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
