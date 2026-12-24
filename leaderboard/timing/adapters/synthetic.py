"""Synthetic PyTorch GPU adapter for testing the max-batch-size search and timing pipeline.

Simulates an iterative denoising / autoregressive crystal generator with realistic
per-sample activation memory so CUDA OOM boundaries, binary search, precision modes,
and multi-trial statistics can be validated end-to-end on any GPU.
"""

from __future__ import annotations

from typing import Any

from adapters.base import SamplerAdapter


class SyntheticCrystalAdapter(SamplerAdapter):
    """Configurable PyTorch GPU workload whose VRAM scales linearly with batch_size."""

    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.hidden_dim = int(self.config.get("hidden_dim", 512))
        self.num_layers = int(self.config.get("num_layers", 4))
        self.num_steps = int(self.config.get("num_steps", 20))
        self.seq_len = int(self.config.get("seq_len", 64))
        # Extra per-sample workspace in MiB to simulate KV-cache / graph edges / attention maps.
        self.extra_mib_per_sample = float(self.config.get("extra_mib_per_sample", 4.0))
        self.model = None
        self.dtype = None

    def load(self) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        self.dtype = torch.bfloat16 if self.precision == "mixed" and torch.cuda.is_bf16_supported() else torch.float32
        layers: list[nn.Module] = []
        for _ in range(self.num_layers):
            layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            layers.append(nn.GELU())
        self.model = nn.Sequential(*layers).to(device=self.device, dtype=self.dtype).eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "synthetic",
            "n_params": n_params,
            "dtype": str(self.dtype),
            "num_steps": self.num_steps,
            "seq_len": self.seq_len,
            "extra_mib_per_sample": self.extra_mib_per_sample,
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import torch

        assert self.model is not None and self.dtype is not None
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)

        with torch.inference_mode():
            x = torch.randn(
                batch_size,
                self.seq_len,
                self.hidden_dim,
                device=self.device,
                dtype=self.dtype,
                generator=gen,
            )
            # Simulate KV-cache / attention / neighbor-list workspace proportional to batch_size.
            workspace = None
            if self.extra_mib_per_sample > 0:
                bytes_needed = int(batch_size * self.extra_mib_per_sample * 1024 * 1024)
                n_elems = max(1, bytes_needed // 4)
                workspace = torch.empty(n_elems, device=self.device, dtype=torch.float32)
                workspace.fill_(1.0)

            for _ in range(self.num_steps):
                x = x + 0.05 * self.model(x)

            # Force scalar readback inside inference_mode without keeping tensors alive
            _ = x.mean()
            del workspace, x
        return batch_size

    def cleanup(self) -> None:
        self.model = None
