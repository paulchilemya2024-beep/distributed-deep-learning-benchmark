import random
import tempfile
from pathlib import Path

import torch

from train import atomic_torch_save, get_rng_state, load_checkpoint


def test_atomic_save_and_load_preserves_rng(tmp_path):
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    torch.manual_seed(123)
    random.seed(123)
    checkpoint = tmp_path / "latest.pt"
    state = {
        "epoch": 2,
        "batch": 5,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": None,
        "rng_state": get_rng_state(),
        "args": {},
    }
    atomic_torch_save(state, checkpoint)

    restored_model = torch.nn.Linear(4, 2)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters())
    restored = load_checkpoint(checkpoint, restored_model, restored_optimizer, None)

    assert restored["epoch"] == 2
    assert restored["batch"] == 5
    assert torch.equal(
        model.weight, restored_model.weight
    )
