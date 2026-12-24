"""Adapter for CrystaLLM (lantunes/CrystaLLM) with true batched GPU generation.

Config keys:
  - repo_dir: path to lantunes/CrystaLLM checkout (for crystallm.model / CIFTokenizer)
  - ckpt_path: path to ckpt.pt (e.g., crystallm_mp_20_large/ckpt.pt)
  - prompt: prompt string (default "data_")
  - temperature: float (default 0.7)
  - top_k: int (default 30)
  - max_new_tokens: int (default 3000)
  - compile: bool (default False; set True to match authors' torch.compile)
  - stop_on_double_newline: bool (default True; stops finished rows in a batch early)
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from adapters.base import SamplerAdapter


class CrystaLLMAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.repo_dir = self.config.get("repo_dir")
        self.ckpt_path = self.config.get("ckpt_path")
        self.prompt = str(self.config.get("prompt", "data_"))
        self.temperature = float(self.config.get("temperature", 0.7))
        self.top_k = int(self.config.get("top_k", 30))
        self.max_new_tokens = int(self.config.get("max_new_tokens", 3000))
        self.use_compile = bool(self.config.get("compile", False))
        self.stop_on_double_newline = bool(self.config.get("stop_on_double_newline", True))
        self.model = None
        self.tokenizer = None
        self.start_ids = None
        self.newline_id = None
        self.ctx = None

    def load(self) -> dict[str, Any]:
        import torch

        if self.repo_dir:
            repo_str = str(Path(self.repo_dir).resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

        if not self.ckpt_path or not Path(self.ckpt_path).is_file():
            raise FileNotFoundError(
                f"CrystaLLM checkpoint not found at {self.ckpt_path!r}. "
                "Set adapter_args.ckpt_path to the extracted ckpt.pt."
            )

        from crystallm import GPT, CIFTokenizer, GPTConfig

        self.tokenizer = CIFTokenizer()
        encode = self.tokenizer.encode
        self.start_ids = encode(self.tokenizer.tokenize_cif(self.prompt))
        nl_ids = encode(["\n"])
        self.newline_id = nl_ids[0] if nl_ids else None

        checkpoint = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        gptconf = GPTConfig(**checkpoint["model_args"])
        model = GPT(gptconf)
        state_dict = checkpoint["model"]
        unwanted_prefix = "_orig_mod."
        for k in list(state_dict.keys()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
        model.eval()
        model.to(self.device)
        if self.use_compile:
            model = torch.compile(model, dynamic=True)
        self.model = model

        if self.precision == "mixed":
            ptdtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
        else:
            ptdtype = torch.float32
            self.ctx = nullcontext()

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "crystallm",
            "ckpt_path": str(self.ckpt_path),
            "dtype": str(ptdtype),
            "compiled": self.use_compile,
            "n_params": n_params,
            "block_size": int(gptconf.block_size),
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import torch
        import torch.nn.functional as F

        assert self.model is not None and self.start_ids is not None
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        idx = torch.tensor(self.start_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        idx = idx.repeat(batch_size, 1)
        block_size = self.model.config.block_size

        with torch.inference_mode():
            with self.ctx:
                if not self.stop_on_double_newline or self.newline_id is None:
                    out = self.model.generate(
                        idx,
                        self.max_new_tokens,
                        temperature=self.temperature,
                        top_k=self.top_k,
                    )
                    del out
                else:
                    # Batched generation matching CrystaLLM's double-newline EOS convention,
                    # stopping as soon as every sequence in the batch has emitted "\n\n".
                    finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
                    prev_nl = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
                    for _ in range(self.max_new_tokens):
                        idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
                        logits, _ = self.model(idx_cond)
                        logits = logits[:, -1, :] / self.temperature
                        if self.top_k is not None:
                            v, _ = torch.topk(logits, min(self.top_k, logits.size(-1)))
                            logits[logits < v[:, [-1]]] = -float("inf")
                        probs = F.softmax(logits, dim=-1)
                        idx_next = torch.multinomial(probs, num_samples=1)
                        is_nl = idx_next.squeeze(-1) == self.newline_id
                        finished = finished | (prev_nl & is_nl)
                        prev_nl = is_nl
                        idx = torch.cat((idx, idx_next), dim=1)
                        if bool(finished.all()):
                            break
        del idx
        return batch_size

    def cleanup(self) -> None:
        self.model = None
        self.tokenizer = None
