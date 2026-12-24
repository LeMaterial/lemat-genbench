"""HuggingFace CausalLM adapter for text/CIF crystal generators.

Supports:
  - CrystaLLM-pi (c-bone/CrystaLLM-pi_mp_20_base, c-bone/CrystaLLM-pi_alex_mp_20_base)
  - LLaMat2 / LLaMat3 / PLaID++ (optional PEFT LoRA adapter + optional 4-bit/8-bit quantization)
"""

from __future__ import annotations

from typing import Any

from adapters.base import SamplerAdapter


class HFCausalLMAdapter(SamplerAdapter):
    def __init__(self, config: dict[str, Any], device: str = "cuda", precision: str = "fp32") -> None:
        super().__init__(config, device=device, precision=precision)
        self.model_id = self.config.get("model_id")
        if not self.model_id:
            raise ValueError("hf_causal_lm adapter requires 'model_id' (HF repo ID or local path)")
        self.revision = self.config.get("revision")
        self.adapter_id = self.config.get("peft_adapter_id")
        self.adapter_revision = self.config.get("peft_adapter_revision")
        self.adapter_subfolder = self.config.get("peft_adapter_subfolder")
        self.quantization = self.config.get("quantization")  # None | "8bit" | "4bit"
        self.add_special_tokens = self.config.get("add_special_tokens")  # optional dict e.g. {"pad_token": "[PAD]", "unk_token": "<unk>"}
        self.prompt = str(self.config.get("prompt", "<bos>\ndata_["))
        self.prompt_token_ids = self.config.get("prompt_token_ids")
        self.pad_token_id = self.config.get("pad_token_id")
        self.eos_token_id = self.config.get("eos_token_id")
        self.do_sample = bool(self.config.get("do_sample", True))
        self.temperature = float(self.config.get("temperature", 1.0))
        self.top_k = self.config.get("top_k", None)
        self.top_p = self.config.get("top_p", 0.95)
        self.max_length = self.config.get("max_length")
        self.max_new_tokens = self.config.get("max_new_tokens")
        self.renormalize_logits = bool(self.config.get("renormalize_logits", False))
        self.remove_invalid_values = bool(self.config.get("remove_invalid_values", False))
        self.trust_remote_code = bool(self.config.get("trust_remote_code", False))
        self.attn_implementation = self.config.get("attn_implementation")
        self.tokenizer = None
        self.model = None
        self.prompt_ids = None
        self.prompt_mask = None

    def load(self) -> dict[str, Any]:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.precision == "mixed":
            torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            torch_dtype = torch.float32

        if self.prompt_token_ids is None:
            tok_kwargs: dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
            if self.revision:
                tok_kwargs["revision"] = self.revision
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **tok_kwargs)
            if self.add_special_tokens:
                # Only add special tokens that are currently unset (matching crystal-text-llm's
                # `if tokenizer.pad_token is None:` logic so pre-added <PAD> tokens aren't duplicated).
                missing = {
                    k: v
                    for k, v in dict(self.add_special_tokens).items()
                    if getattr(self.tokenizer, k, None) is None
                }
                if missing:
                    self.tokenizer.add_special_tokens(missing)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.padding_side = "left"
            if self.pad_token_id is None:
                self.pad_token_id = self.tokenizer.pad_token_id
            if self.eos_token_id is None:
                self.eos_token_id = self.tokenizer.eos_token_id

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
        }
        if self.revision:
            model_kwargs["revision"] = self.revision
        if self.attn_implementation:
            model_kwargs["attn_implementation"] = self.attn_implementation

        if self.quantization in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig

            if self.quantization == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                    bnb_4bit_quant_type="nf4",
                )
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            model_kwargs["device_map"] = {"": 0}
        else:
            model_kwargs["torch_dtype"] = torch_dtype

        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
        if self.tokenizer is not None and self.add_special_tokens:
            if len(self.tokenizer) != self.model.get_input_embeddings().weight.shape[0]:
                self.model.resize_token_embeddings(len(self.tokenizer))
        if self.quantization not in ("4bit", "8bit"):
            self.model = self.model.to(self.device)

        if self.pad_token_id is None:
            self.pad_token_id = getattr(self.model.config, "pad_token_id", None)
        if self.eos_token_id is None:
            self.eos_token_id = getattr(self.model.config, "eos_token_id", None)
        if self.pad_token_id is None:
            self.pad_token_id = self.eos_token_id

        if self.adapter_id:
            from peft import PeftModel

            peft_kwargs: dict[str, Any] = {}
            if self.adapter_revision:
                peft_kwargs["revision"] = self.adapter_revision
            if self.adapter_subfolder:
                peft_kwargs["subfolder"] = self.adapter_subfolder
            self.model = PeftModel.from_pretrained(self.model, self.adapter_id, **peft_kwargs)

        self.model.eval()

        if self.prompt_token_ids is not None:
            self.prompt_ids = torch.tensor([list(self.prompt_token_ids)], dtype=torch.long, device=self.device)
            self.prompt_mask = torch.ones_like(self.prompt_ids)
        else:
            enc = self.tokenizer(self.prompt, return_tensors="pt", add_special_tokens=False)
            self.prompt_ids = enc["input_ids"].to(self.device)
            self.prompt_mask = enc["attention_mask"].to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "adapter": "hf_causal_lm",
            "model_id": self.model_id,
            "revision": self.revision,
            "peft_adapter_id": self.adapter_id,
            "quantization": self.quantization,
            "dtype": str(torch_dtype),
            "n_params": n_params,
            "prompt_len": int(self.prompt_ids.shape[1]),
        }

    def sample_batch(self, batch_size: int, seed: int) -> int:
        import torch

        assert self.model is not None and self.prompt_ids is not None and self.prompt_mask is not None
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        input_ids = self.prompt_ids.expand(batch_size, -1).contiguous()
        attention_mask = self.prompt_mask.expand(batch_size, -1).contiguous()

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "pad_token_id": self.pad_token_id,
            "eos_token_id": self.eos_token_id,
            "use_cache": True,
            "renormalize_logits": self.renormalize_logits,
            "remove_invalid_values": self.remove_invalid_values,
        }
        if self.top_k is not None:
            gen_kwargs["top_k"] = int(self.top_k)
        if self.top_p is not None:
            gen_kwargs["top_p"] = float(self.top_p)
        if self.max_new_tokens is not None:
            gen_kwargs["max_new_tokens"] = int(self.max_new_tokens)
        elif self.max_length is not None:
            gen_kwargs["max_length"] = int(self.max_length)
        else:
            gen_kwargs["max_length"] = 1024

        with torch.inference_mode():
            out = self.model.generate(**gen_kwargs)
            produced = int(out.shape[0])
            del out, input_ids, attention_mask
        return produced

    def cleanup(self) -> None:
        self.model = None
        self.tokenizer = None
        self.prompt_ids = None
        self.prompt_mask = None
