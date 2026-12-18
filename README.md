# Distributed Deep Learning Benchmark

A focused PyTorch benchmark for DDP, GPU memory, throughput, convergence, AMP,
data-loading behavior, checkpoints, and profiler traces.

## Setup

Use Python 3.10-3.12 for the broadest current PyTorch wheel support. The
development environment does not need a virtual environment with CUDA because
PyTorch installs the platform-specific CUDA runtime, but NVIDIA drivers and
CUDA-compatible GPU drivers must be present.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
python -m pip install pytest
```

For a GTX 1650, start with synthetic data and small batches:

```powershell
python train.py --benchmark-only --batch-size 16 --workers 4 --amp
```

The synthetic dataset avoids downloads and isolates training/data-loader cost.
Use `--data cifar10` to train on the real CIFAR-10 dataset.

## DDP

PowerShell single-GPU (or CPU) validation:

```powershell
python train.py --amp --batch-size 32 --workers 4 --epochs 5
```

Windows multi-GPU launch with one process per GPU:

```powershell
torchrun --standalone --nproc_per_node=2 train.py --amp --batch-size 32 --epochs 5
```

On Linux/cloud systems with NCCL:

```bash
torchrun --nproc_per_node=8 train.py --amp --batch-size 32 --epochs 20
```

Scale learning rate for data-parallel batching when needed:
`lr = base_lr * world_size`. The benchmark records both local and global batch
sizes.

## Experiments

Run a worker/batch/AMP matrix:

```powershell
python benchmark.py --workers 0 2 4 8 --batch-sizes 16 32 64 --amps 0 1
```

The matrix writes `benchmark_results.csv`. It appends epoch summaries to
`metrics.jsonl` (or `benchmark_metrics.jsonl` with the runner).

## Memory and Profiling

```powershell
python train.py --amp --batch-size 32 --profile --profile-steps 20
```

The Chrome trace is written to `checkpoints/trace.json`. View it in
`edge://tracing`, Chrome tracing, or Perfetto.

`gpu_memory` in the JSONL metrics reports allocated, reserved, peak, free, and
total GPU memory.

## Checkpoints and Recovery

Checkpoints are written atomically to `checkpoints/latest.pt` after each epoch
interval. Resume after interruption or failure:

```powershell
python train.py --resume ./checkpoints/latest.pt --epochs 10
```

For DDP, resume the same command used for training. In cloud runs, copy
`checkpoints/latest.pt` to persistent storage.

Use `--checkpoint-batches 100` to save during an epoch as well as the normal
epoch checkpoint. Resume resumes the checkpointed batch within the saved epoch.
