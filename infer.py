from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from runcsp.inference import infer_task
from runcsp.maxis_evaluation import MAXIS_EVAL_MODES, PAPER_REPAIR
from runcsp.utils import available_tasks, configure_torch_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a PyTorch RUN-CSP baseline model.")
    parser.add_argument("--config", required=True, choices=available_tasks())
    parser.add_argument("--replica", type=int)
    parser.add_argument("--model-suffix", default="")
    parser.add_argument("--max-instances", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--maxis-eval-mode", choices=MAXIS_EVAL_MODES, default=PAPER_REPAIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.data_root is not None:
        os.environ["RUNCSP_DATA_ROOT"] = str(args.data_root.resolve())
    configure_torch_runtime()
    report = infer_task(
        task=args.config,
        output_dir=args.output,
        replica=args.replica,
        model_suffix=args.model_suffix,
        max_instances=args.max_instances,
        seed=args.seed,
        device=args.device,
        maxis_eval_mode=args.maxis_eval_mode,
    )
    output_dir = Path(report["output_dir"])
    print(f"Saved {output_dir / (report['file_stem'] + '.json')}")
    print(f"Saved {output_dir / (report['file_stem'] + '.txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
