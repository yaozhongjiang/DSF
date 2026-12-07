from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch

from .interfaces import LanguageModelBackend, ModelBatch


@dataclass
class HFBackendConfig:
    model_name_or_path: str
    device: str = "cuda:0"
    dtype: str = "float16"
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    adapter_path: str | None = None
    trainable: bool = True
    trust_remote_code: bool = False
    max_length: int = 512
    attn_implementation: str | None = "sdpa"
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    device_map: str | dict[str, int | str] | None = None
    max_memory: dict[int | str, str] | None = None
    offload_folder: str | None = None
    gradient_checkpointing: bool | None = None


def _last_token_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of the last non-pad token per row; valid for left and right padding.

    Llama tokenizers pad on the left by default, so ``mask.sum() - 1`` would
    point inside the prompt for every row shorter than the batch maximum.
    """
    index = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return (attention_mask.long() * index).argmax(dim=1)


def _dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def _resolve_model_dtype(config: HFBackendConfig) -> torch.dtype:
    """Choose compute dtype for the frozen trunk (+ PEFT residual cast target).

    Root cause of historical LoRA-Steer NaNs
    --------------------------------------
    FVCCD backprops a *dense* full-vocabulary softmax Jacobian into the LM.
    PEFT's LoRA forward ends with ``result.to(torch_result_dtype)``, so any
    LoRA residual is forced back into the base activation dtype. With fp16
    trunks that downcast overflows under FVCCD; candidate-KD (sparse gather)
    and zeroth-order (no autograd) were unaffected.

    Fix: train proxies in bfloat16 on Ampere+ (wide dynamic range). LoRA
    weights are still promoted to fp32 for optimizer stability; PEFT casts
    the residual into bf16, which is numerically safe for this workload.
    """
    requested = _dtype(config.dtype)
    if not config.trainable:
        return requested
    if requested is torch.float16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return requested


def _promote_trainable_lora_to_fp32(model: torch.nn.Module) -> None:
    # Optimizer/state in fp32; PEFT still casts the residual add into base dtype (bf16).
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and "lora_" in name:
                parameter.data = parameter.data.to(dtype=torch.float32)


def _cast_output_head_to_fp32(model: torch.nn.Module) -> None:
    """Keep final norm + lm_head in fp32 so dense vocab grads are not fp16/bf16."""
    with torch.no_grad():
        for attr in ("lm_head", "embed_out"):
            head = getattr(model, attr, None)
            if head is None and hasattr(model, "get_output_embeddings"):
                head = model.get_output_embeddings()
            if head is not None:
                head.to(dtype=torch.float32)
                break
        # Llama / Mistral: model.model.norm
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "norm") and hasattr(inner.norm, "weight"):
            inner.norm.to(dtype=torch.float32)


class HFBackend(LanguageModelBackend):
    def __init__(self, config: HFBackendConfig):
        try:
            from peft import LoraConfig, PeftModel, TaskType, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the Hugging Face extras: pip install -e '.[hf]'") from exc

        self.config = config
        self.device = torch.device(config.device if config.device not in {"auto", "balanced"} else "cpu")
        self.model_dtype = _resolve_model_dtype(config)
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name_or_path,
            trust_remote_code=config.trust_remote_code,
            use_fast=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Decoder-only batched scoring needs left padding so pad tokens do not trail
        # the prompt. ``_last_token_positions`` is padding-side-safe either way; we
        # still pin left padding to match Llama/Mistral defaults and generation.
        self.tokenizer.padding_side = "left"
        kwargs: dict[str, Any] = {
            "torch_dtype": self.model_dtype,
            "trust_remote_code": config.trust_remote_code,
        }
        if config.attn_implementation:
            kwargs["attn_implementation"] = config.attn_implementation
        if config.device_map is not None:
            kwargs["device_map"] = config.device_map
        if config.max_memory is not None:
            kwargs["max_memory"] = config.max_memory
        if config.offload_folder is not None:
            kwargs["offload_folder"] = config.offload_folder
        if config.load_in_8bit:
            kwargs["load_in_8bit"] = True
        if config.load_in_4bit:
            kwargs["load_in_4bit"] = True
        try:
            base = AutoModelForCausalLM.from_pretrained(config.model_name_or_path, **kwargs)
        except (TypeError, ValueError):
            # Older transformers / missing SDPA / FA kernels: retry without attn override.
            kwargs.pop("attn_implementation", None)
            base = AutoModelForCausalLM.from_pretrained(config.model_name_or_path, **kwargs)
        if config.device_map is None and not (config.load_in_8bit or config.load_in_4bit):
            base.to(self.device)
        if config.adapter_path:
            self.model = PeftModel.from_pretrained(base, config.adapter_path, is_trainable=config.trainable)
        else:
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config.rank,
                lora_alpha=config.alpha,
                lora_dropout=config.dropout,
                target_modules=list(config.target_modules),
                bias="none",
            )
            self.model = get_peft_model(base, lora_config)
        # Ensure the whole PEFT wrapper sits on the requested device (adapters can
        # otherwise leave residual tensors on the load device).
        if config.device_map is None and not (config.load_in_8bit or config.load_in_4bit):
            self.model.to(self.device)
        self.model.train(config.trainable)
        if not config.trainable:
            self.model.eval()
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
        use_ckpt = config.gradient_checkpointing
        if use_ckpt is None:
            use_ckpt = bool(config.trainable)
        if use_ckpt:
            self._enable_gradient_checkpointing()
        if config.trainable:
            _promote_trainable_lora_to_fp32(self.model)
            # PeftModel wraps the base; cast the underlying causal LM head when present.
            base_model = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
            _cast_output_head_to_fp32(base_model)
        self.vocab_size = int(self.model.config.vocab_size)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _enable_gradient_checkpointing(self) -> None:
        model = self.model
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if hasattr(base, "config"):
            base.config.use_cache = False
        # PEFT + checkpointing needs input grads on embeddings.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        elif hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

    def _causal_lm(self) -> torch.nn.Module:
        """Return the underlying CausalLM (LoRA-patched) beneath a PEFT wrapper."""
        model = self.model
        if hasattr(model, "get_base_model"):
            return model.get_base_model()
        return model

    def _next_token_logits_from_hidden(self, batch: ModelBatch) -> torch.Tensor:
        """Compute next-token logits without materializing full [B, T, V] scores.

        Full-sequence ``lm_head`` outputs dominate activation memory under FVCCD
        backward (vocab ~32k × sequence length). Only the last non-pad position
        is needed for oracle / attack losses.
        """
        causal = self._causal_lm()
        transformer = getattr(causal, "model", None)
        lm_head = getattr(causal, "lm_head", None)
        if lm_head is None and hasattr(causal, "get_output_embeddings"):
            lm_head = causal.get_output_embeddings()
        if transformer is None or lm_head is None or not hasattr(transformer, "forward"):
            outputs = self.model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                use_cache=False,
            )
            positions = _last_token_positions(batch.attention_mask)
            row = torch.arange(batch.input_ids.shape[0], device=positions.device)
            return outputs.logits[row, positions].float()

        backbone = transformer(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            use_cache=False,
            return_dict=True,
        )
        hidden = backbone.last_hidden_state
        positions = _last_token_positions(batch.attention_mask).to(hidden.device)
        row = torch.arange(hidden.shape[0], device=hidden.device)
        last_hidden = hidden[row, positions]
        # Match HF Llama: optionally cast through final norm already applied in backbone.
        return lm_head(last_hidden).float()

    def encode(self, prompts: Sequence[str]) -> ModelBatch:
        encoded = self.tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            add_special_tokens=True,
        )
        target_device = self.model.get_input_embeddings().weight.device
        return ModelBatch(
            input_ids=encoded["input_ids"].to(target_device),
            attention_mask=encoded["attention_mask"].to(target_device),
            prompts=list(prompts),
        )

    def next_token_logits(self, batch: ModelBatch, *, no_grad: bool = True) -> torch.Tensor:
        def forward() -> torch.Tensor:
            return self._next_token_logits_from_hidden(batch)

        if no_grad:
            with torch.inference_mode():
                return forward()
        # Disable autocast so LoRA fp32 matmuls are not downcast mid-graph.
        device_type = self.device.type if self.device.type in {"cuda", "cpu", "mps"} else "cuda"
        with torch.autocast(device_type=device_type, enabled=False):
            return forward()

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [parameter for parameter in self.model.parameters() if parameter.requires_grad]

    def trainable_named_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        return [(name, parameter) for name, parameter in self.model.named_parameters() if parameter.requires_grad]

    def eval(self) -> None:
        self.model.eval()

    def train(self, mode: bool = True) -> None:
        self.model.train(mode)

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        try:
            from peft import get_peft_model_state_dict
        except ImportError as exc:
            raise RuntimeError("peft is required") from exc
        return {key: value.detach().clone() for key, value in get_peft_model_state_dict(self.model).items()}

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        try:
            from peft import set_peft_model_state_dict
        except ImportError as exc:
            raise RuntimeError("peft is required") from exc
        set_peft_model_state_dict(self.model, state)

    @contextmanager
    def adapter_disabled(self) -> Iterator[None]:
        with self.model.disable_adapter():
            yield

    def save_adapter(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)

    def lora_named_parameters(self):
        """All LoRA A/B tensors, including frozen inference-only adapters."""
        for name, parameter in self.model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                yield name, parameter

    def randomize_adapter(self, seed: int, scale: float = 1.0) -> None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for name, parameter in self.lora_named_parameters():
                if "lora_A" in name:
                    values = torch.randn(parameter.shape, generator=generator, dtype=torch.float32) * 0.02
                    parameter.copy_(values.to(parameter.device, parameter.dtype))
                elif "lora_B" in name:
                    values = torch.randn(parameter.shape, generator=generator, dtype=torch.float32) * 0.02 * scale
                    parameter.copy_(values.to(parameter.device, parameter.dtype))
                else:
                    parameter.zero_()

    def generate_text(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> list[str]:
        encoded = self.tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
        )
        device = self.model.get_input_embeddings().weight.device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        do_sample = temperature > 0
        with torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=max(temperature, 1e-6) if do_sample else None,
                top_p=top_p if do_sample else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        outputs = []
        input_width = encoded["input_ids"].shape[1]
        for row in generated:
            outputs.append(self.tokenizer.decode(row[input_width:], skip_special_tokens=True).strip())
        return outputs
