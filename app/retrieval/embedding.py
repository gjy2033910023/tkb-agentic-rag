"""Shared text-embedding model wrapper."""

from __future__ import annotations

import warnings
from typing import Any

import torch

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"


def resolve_device(value: str) -> str:
    if value != "auto":
        return value
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="CUDA initialization:")
        if torch.cuda.is_available():
            return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def resolve_pooling(value: str, model_name: str) -> str:
    if value != "auto":
        return value
    return "cls" if "bge" in model_name.lower() else "mean"


def load_auto_model(model_name: str, dtype: torch.dtype, **kwargs: Any) -> Any:
    from transformers import AutoModel

    try:
        return AutoModel.from_pretrained(model_name, dtype=dtype, **kwargs)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return AutoModel.from_pretrained(model_name, torch_dtype=dtype, **kwargs)


class TitleEmbedder:
    def __init__(
        self,
        model_name: str,
        device: str,
        pooling: str,
        max_length: int,
        normalize: bool,
        local_files_only: bool,
        trust_remote_code: bool,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.pooling = resolve_pooling(pooling, model_name)
        self.max_length = max_length
        self.normalize = normalize
        from transformers import AutoTokenizer

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        kwargs = {
            "local_files_only": local_files_only,
            "trust_remote_code": trust_remote_code,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self.model = load_auto_model(model_name, dtype, **kwargs)
        self.model.to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> list[list[float]]:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        hidden = self.model(**encoded).last_hidden_state
        if self.pooling == "cls":
            vectors = hidden[:, 0]
        else:
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        if self.normalize:
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
        return vectors.float().cpu().tolist()
