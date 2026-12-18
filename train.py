import argparse
import json
import os
import random
import signal
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import ProfilerActivity, profile, schedule
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import models, transforms
from torchvision.datasets import CIFAR10


class SyntheticImageDataset(Dataset):
    def __init__(self, size, image_size):
        self.size = size
        self.image_size = image_size
        self.images = torch.randint(
            0, 256, (size, 3, image_size, image_size), dtype=torch.uint8
        )
        self.labels = torch.randint(0, 10, (size,), dtype=torch.long)

    def __getitem__(self, index):
        image = self.images[index].float().div_(255)
        return image, self.labels[index]

    def __len__(self):
        return self.size


def parse_args():
    parser = argparse.ArgumentParser(description="DDP training and performance benchmark")
    parser.add_argument("--data", choices=["synthetic", "cifar10"], default="synthetic")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--dataset-size", type=int, default=50000)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-steps", type=int, default=20)
    parser.add_argument("--checkpoint-dir", default="./checkpoints")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--checkpoint-batches", type=int, default=0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--bucket-cap-mb", type=int, default=25)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--metrics-file", default="./metrics.jsonl")
    parser.add_argument("--backend", default="")
    return parser.parse_args()


def is_distributed():
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if is_distributed():
        dist.init_process_group(backend=args.backend or None)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if torch.cuda.is_available():
            torch.cuda.set_device(rank % torch.cuda.device_count())
        else:
            rank = dist.get_rank()
    else:
        rank = 0
        world_size = 1
    return rank, world_size


def cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def build_dataset(args):
    if args.data == "synthetic":
        return SyntheticImageDataset(args.dataset_size, args.image_size)

    transform = transforms.Compose([
        transforms.RandomCrop(args.image_size, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    return CIFAR10(args.data_dir, train=True, download=True, transform=transform)


def atomic_torch_save(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def save_checkpoint(path, model, optimizer, scaler, epoch, batch, args, rng_state):
    raw_model = model.module if isinstance(model, DDP) else model
    state = {
        "epoch": epoch,
        "batch": batch,
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_state": rng_state,
        "args": vars(args),
    }
    atomic_torch_save(state, path)


def load_checkpoint(path, model, optimizer, scaler):
    state = torch.load(path, map_location="cpu")
    raw_model = model.module if isinstance(model, DDP) else model
    raw_model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    if state.get("rng_state"):
        random.setstate(state["rng_state"]["python"])
        torch.set_rng_state(state["rng_state"]["torch"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["rng_state"]["cuda"])
    return state


def get_rng_state():
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def gpu_memory_mb():
    if not torch.cuda.is_available():
        return None
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    peak = torch.cuda.max_memory_allocated()
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_mb": round(allocated / 1024**2, 2),
        "reserved_mb": round(reserved / 1024**2, 2),
        "peak_mb": round(peak / 1024**2, 2),
        "free_mb": round(free / 1024**2, 2),
        "total_mb": round(total / 1024**2, 2),
    }


def log_metric(args, rank, payload):
    if rank != 0:
        return
    payload["timestamp"] = time.time()
    with open(args.metrics_file, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def mean_all(value, device):
    if not is_distributed():
        return value
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item() / dist.get_world_size()


def train(args):
    rank, world_size = setup(args)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )

    dataset = build_dataset(args)
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
    ) if is_distributed() else None
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": sampler is None,
        "num_workers": args.workers,
        "sampler": sampler,
        "pin_memory": device.type == "cuda",
    }
    if args.workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)

    model = models.resnet18(num_classes=10)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    model = model.to(device)
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)
    if is_distributed():
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            bucket_cap_mb=args.bucket_cap_mb,
        )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    criterion = torch.nn.CrossEntropyLoss()

    start_epoch = 0
    start_batch = 0
    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scaler)
        start_epoch = checkpoint["epoch"]
        start_batch = checkpoint.get("batch", 0)
        if rank == 0:
            print(f"Resumed {args.resume} at epoch {start_epoch}, batch {start_batch}")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    profiler = None
    if args.profile and rank == 0:
        profiler = profile(
            activities=[ProfilerActivity.CPU]
            + ([ProfilerActivity.CUDA] if device.type == "cuda" else []),
            schedule=schedule(wait=2, warmup=2, active=args.profile_steps, repeat=1),
            on_trace_ready=(
                lambda p: p.export_chrome_trace(str(checkpoint_dir / "trace.json"))
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        )
        profiler.start()

    try:
        if args.benchmark_only:
            epochs = 1
        else:
            epochs = args.epochs

        for epoch in range(start_epoch, epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            model.train()
            epoch_loss = 0.0
            correct = 0
            seen = 0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            epoch_start = time.perf_counter()
            data_wait = 0.0
            previous = time.perf_counter()

            for batch, (images, labels) in enumerate(loader):
                if epoch == start_epoch and batch < start_batch:
                    continue
                now = time.perf_counter()
                data_wait += now - previous

                images = images.to(device, non_blocking=True)
                if args.channels_last:
                    images = images.contiguous(memory_format=torch.channels_last)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=args.amp and device.type in ("cuda", "cpu"),
                ):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                batch_size = labels.size(0)
                seen += batch_size
                epoch_loss += loss.detach().float().item() * batch_size
                correct += (outputs.argmax(1) == labels).sum().item()
                previous = time.perf_counter()

                if profiler is not None:
                    profiler.step()
                    if profiler.step_num > args.profile_steps + 4:
                        profiler.stop()
                        profiler = None

                if (
                    rank == 0
                    and args.checkpoint_batches > 0
                    and (batch + 1) % args.checkpoint_batches == 0
                ):
                    save_checkpoint(
                        checkpoint_dir / "latest.pt",
                        model,
                        optimizer,
                        scaler,
                        epoch,
                        batch + 1,
                        args,
                        get_rng_state(),
                    )

            if device.type == "cuda":
                torch.cuda.synchronize()
            epoch_seconds = time.perf_counter() - epoch_start
            local_loss = epoch_loss / max(seen, 1)
            local_accuracy = correct / max(seen, 1)
            loss = mean_all(local_loss, device)
            accuracy = mean_all(local_accuracy, device)
            throughput = mean_all(seen / epoch_seconds, device)

            payload = {
                "type": "epoch",
                "epoch": epoch + 1,
                "world_size": world_size,
                "batch_size": args.batch_size,
                "global_batch_size": args.batch_size * world_size,
                "workers": args.workers,
                "prefetch_factor": args.prefetch_factor,
                "amp": args.amp,
                "loss": round(loss, 6),
                "accuracy": round(accuracy, 6),
                "samples_per_second": round(throughput, 2),
                "epoch_seconds": round(epoch_seconds, 3),
                "data_wait_seconds": round(data_wait, 3),
                "gpu_memory": gpu_memory_mb(),
            }
            log_metric(args, rank, payload)
            if rank == 0:
                print(json.dumps(payload))

            if rank == 0 and (epoch + 1) % args.checkpoint_every == 0:
                save_checkpoint(
                    checkpoint_dir / "latest.pt",
                    model,
                    optimizer,
                    scaler,
                    epoch + 1,
                    0,
                    args,
                    get_rng_state(),
                )
                print(f"Saved checkpoint: {checkpoint_dir / 'latest.pt'}")

        if profiler is not None:
            profiler.stop()
    finally:
        cleanup()


def handle_interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    args = parse_args()
    signal.signal(signal.SIGTERM, handle_interrupt)
    try:
        train(args)
    except KeyboardInterrupt:
        print("Interrupted. Re-run with --resume ./checkpoints/latest.pt")
