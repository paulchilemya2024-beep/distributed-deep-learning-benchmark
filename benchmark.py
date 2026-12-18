import argparse
import csv
import itertools
import json
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Run a matrix of training benchmarks")
    parser.add_argument("--workers", nargs="+", type=int, default=[0, 2, 4, 8])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--amps", nargs="+", choices=["0", "1"], default=["0", "1"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--output", default="benchmark_results.csv")
    parser.add_argument("--data", choices=["synthetic", "cifar10"], default="synthetic")
    parser.add_argument("--dataset-size", type=int, default=10000)
    return parser.parse_args()


def main():
    args = parse_args()
    open("benchmark_metrics.jsonl", "w", encoding="utf-8").close()
    with open(args.output, "w", newline="", encoding="utf-8") as output:
        fieldnames = [
            "workers",
            "batch_size",
            "amp",
            "samples_per_second",
            "epoch_seconds",
            "data_wait_seconds",
            "accuracy",
            "peak_mb",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()

        for workers, batch_size, amp in itertools.product(
            args.workers, args.batch_sizes, args.amps
        ):
            command = [
                sys.executable,
                "train.py",
                "--benchmark-only",
                "--epochs",
                str(args.epochs),
                "--workers",
                str(workers),
                "--batch-size",
                str(batch_size),
                "--dataset-size",
                str(args.dataset_size),
                "--data",
                args.data,
                "--metrics-file",
                "benchmark_metrics.jsonl",
            ]
            if amp == "1":
                command.append("--amp")

            print("Running:", " ".join(command), flush=True)
            subprocess.run(command, check=True)

            with open("benchmark_metrics.jsonl", "r", encoding="utf-8") as metrics:
                row = json.loads(metrics.readlines()[-1])
            memory = row.get("gpu_memory") or {}
            writer.writerow({
                "workers": workers,
                "batch_size": batch_size,
                "amp": amp,
                "samples_per_second": row["samples_per_second"],
                "epoch_seconds": row["epoch_seconds"],
                "data_wait_seconds": row["data_wait_seconds"],
                "accuracy": row["accuracy"],
                "peak_mb": memory.get("peak_mb", ""),
            })
            output.flush()

    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
