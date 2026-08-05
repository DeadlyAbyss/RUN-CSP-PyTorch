# RUN-CSP PyTorch

A standalone PyTorch refactor of the baseline RUN-CSP model for binary maximum constraint satisfaction problems.

This repository contains only the baseline model, shared data loaders, training and inference code, and compact task configurations. It does not contain TwoSet, other higher-order variants, datasets, pretrained checkpoints, or experiment outputs.

## Attribution

RUN-CSP was introduced by Jan Tönshoff, Martin Ritzert, Hinrikus Wolf, and Martin Grohe in [Graph Neural Networks for Maximum Constraint Satisfaction](https://doi.org/10.3389/frai.2020.580607). The authors' official implementation is available at [RUNCSP/RUN-CSP](https://github.com/RUNCSP/RUN-CSP).

This code is an independent PyTorch framework port and project refactor. It is not an official release by the original authors. Cite the original paper when using RUN-CSP; a ready-to-use entry is provided in `CITATION.bib`.

## Supported tasks

- 3-coloring
- Max-2SAT
- Max-Cut
- Maximum independent set

All tasks share the same recurrent message-passing baseline. Task JSON files specify the constraint language, training data, inference data, and run budgets.

## Repository layout

```text
RUN-CSP-PyTorch/
  configs/
    paths.json
    tasks/
  src/runcsp/
    models/run_csp.py
    csp.py
    data.py
    training.py
    inference.py
  train.py
  infer.py
  tests/
```

`models/`, `outputs/`, and `data/` are runtime directories and are ignored by Git.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install test dependencies with:

```bash
python -m pip install -e ".[test]"
```

## Data

Datasets are not redistributed in this repository. Obtain the RUN-CSP datasets from the [official repository](https://github.com/RUNCSP/RUN-CSP), extract them, and point this project to the directory containing folders such as:

```text
2SAT_100_Train/
2SAT_800_Eval/
3COL_100_Train/
GSET/
IS_100_Train/
Max_Cut_Train/
Reg_3_500/
```

Choose one of these methods:

```bash
export RUNCSP_DATA_ROOT=/absolute/path/to/data
```

```powershell
$env:RUNCSP_DATA_ROOT = "P:\path\to\data"
```

or edit `configs/paths.json`. Command-line `--data-root` takes effect for the current run and is usually the simplest option.

## Training

Train Max-2SAT:

```bash
python train.py --config max2sat --device cuda --data-root /path/to/data
```

Train the Max-Cut model:

```bash
python train.py --config maxcut_gset --device cuda --data-root /path/to/data
```

`maxcut_gset` and `maxcut_regular` use the same `Max_Cut` checkpoint; only their evaluation datasets and iteration budgets differ.

Train one of the five 3-coloring replicas:

```bash
python train.py --config 3col --replica 1 --device cuda --data-root /path/to/data
```

Use a suffix to create a separate checkpoint without replacing an existing run:

```bash
python train.py --config max2sat --model-suffix seed1 --seed 1
```

For a quick pipeline check, restrict the number of training instances:

```bash
python train.py --config max2sat --max-instances 4 --model-suffix smoke --device cpu
```

Training writes `parameters.json`, `language.json`, `model_best.pt`, and `train_manifest.json` under `models/<model-name>/`. Existing complete model directories are not overwritten.

## Inference

Evaluate Max-2SAT on Spinglass and `2SAT_800_Eval`:

```bash
python infer.py --config max2sat --device cuda --data-root /path/to/data
```

Evaluate Max-Cut on GSET with 64 attempts and 500 recurrent iterations:

```bash
python infer.py --config maxcut_gset --device cuda
```

Evaluate Max-Cut on the five regular-graph datasets with 64 attempts and 100 recurrent iterations:

```bash
python infer.py --config maxcut_regular --device cuda
```

Evaluate only a few instances:

```bash
python infer.py --config max2sat --max-instances 2 --device cpu
```

Results are written to a timestamped folder under `outputs/inference/`. Each run produces a JSON file with per-instance rows and a short text summary.

If GPU memory is limited, lower `infer.attempt_chunk_size`. This changes the micro-batch size, not the total number of attempts.

## Configuration fields

| Field | Meaning |
| --- | --- |
| `model.type` | Baseline class: generic RUN-CSP, Max-2SAT, or Max-IS specialization. |
| `model.state_size` | Dimension of each recurrent variable state. |
| `model.language` | Domain and relation family used to build the CSP. |
| `model.model_name` | Checkpoint directory name. |
| `train.dataset` | Training dataset relative to `data_root`. |
| `train.t_max` | Recurrent iterations per training batch. |
| `train.epochs` | Maximum training epochs. |
| `train.batch_size` | Number of disconnected instances merged into one training batch. |
| `train.accumulation_steps` | Gradient accumulation factor, mainly used for Max-IS. |
| `infer.t_max` | Recurrent iterations per random initialization. |
| `infer.attempts` | Independent random initializations per instance. |
| `infer.attempt_chunk_size` | Number of attempts evaluated together. |
| `infer.max_instances` | Optional dataset limit; `null` means all instances. |
| `infer.datasets` | Evaluation dataset names, paths, and file formats. |

Task files are selected by filename without `.json`, for example `--config maxcut_regular` selects `configs/tasks/maxcut_regular.json`.

## Reproducibility note

The configurations preserve the intended RUN-CSP task structure and paper-style inference budgets. A PyTorch port is not expected to be bit-for-bit identical to the original TensorFlow implementation because initialization, kernels, optimizer details, and floating-point execution differ. Report the framework, seed, task JSON, checkpoint, and hardware with experimental results.

## Tests

```bash
python -m pytest
```

The smoke test builds a toy Max-Cut instance and checks a CPU forward pass without downloading data.

## License

The upstream RUN-CSP repository is licensed under GNU GPL v3. This derivative PyTorch implementation is distributed under the same license. See `LICENSE` and `NOTICE`.
