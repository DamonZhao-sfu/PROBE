from __future__ import annotations

from collections.abc import Sequence

import numpy as np

_BI_CACHE: dict[tuple[str, str], BiEncoder] = {}


class BiEncoder:
    def __init__(self, model_name: str, device: str = "cuda") -> None:
        self.model_name = model_name
        self.device = device
        lower = model_name.lower()
        if "siglip" in lower:
            self.kind = "siglip"
        elif "clip" in lower:
            self.kind = "clip"
        else:
            self.kind = "text"
        self.model = None
        self.processor = None

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import (
            AutoModel,
            AutoProcessor,
            AutoTokenizer,
            CLIPModel,
            CLIPProcessor,
        )

        if self.kind == "clip":
            self.model = CLIPModel.from_pretrained(self.model_name).to(self.device).eval()
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
        elif self.kind == "siglip":
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
            self.processor = AutoProcessor.from_pretrained(self.model_name)
        else:
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
            self.processor = AutoTokenizer.from_pretrained(self.model_name)

    def encode_texts(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        import torch

        self._load()
        out: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                chunk = list(texts[i : i + batch_size])
                if self.kind in ("clip", "siglip"):
                    inputs = self.processor(
                        text=chunk,
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    res = self.model.get_text_features(**inputs)
                    vec = res.pooler_output if hasattr(res, "pooler_output") else res
                else:
                    inputs = self.processor(
                        chunk,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(self.device)
                    hidden = self.model(**inputs).last_hidden_state
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    vec = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                vec = torch.nn.functional.normalize(vec.float(), dim=1)
                out.append(vec.cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.empty((0, 0), dtype=np.float32)

    def encode_images(self, paths: Sequence[str], batch_size: int = 64) -> np.ndarray:
        import torch
        from PIL import Image

        self._load()
        out: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(paths), batch_size):
                chunk = list(paths[i : i + batch_size])
                imgs = [Image.open(p).convert("RGB") for p in chunk]
                try:
                    inputs = self.processor(images=imgs, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    res = self.model.get_image_features(**inputs)
                    vec = res.pooler_output if hasattr(res, "pooler_output") else res
                    vec = torch.nn.functional.normalize(vec.float(), dim=1)
                    out.append(vec.cpu().numpy())
                finally:
                    for im in imgs:
                        im.close()
        return np.concatenate(out, axis=0) if out else np.empty((0, 0), dtype=np.float32)


def get_bi_encoder(model_name: str, device: str = "cuda") -> BiEncoder:
    key = (model_name, device)
    enc = _BI_CACHE.get(key)
    if enc is None:
        enc = BiEncoder(model_name, device)
        _BI_CACHE[key] = enc
    return enc


def _encode_side(
    rows: Sequence[dict], encoder: BiEncoder, is_text_only: bool
) -> np.ndarray:
    unique = list(dict.fromkeys((r.get("text") or "", r.get("image")) for r in rows))
    lookup = {item: idx for idx, item in enumerate(unique)}
    texts = [
        (f"passage: {t}" if is_text_only else t) for t, _ in unique
    ]
    vec = encoder.encode_texts(texts)
    img_pos = [i for i, (_, img) in enumerate(unique) if img]
    if img_pos:
        img_vec = encoder.encode_images([unique[i][1] for i in img_pos])
        for i, iv in zip(img_pos, img_vec):
            vec[i] = iv if not unique[i][0] else 0.5 * (vec[i] + iv)
    vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
    return vec[[lookup[(r.get("text") or "", r.get("image"))] for r in rows]]


def encode_bi_encoder(
    left: list[dict] | None,
    right: list[dict],
    predicate: str,
    model_name: str,
    *,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    encoder = get_bi_encoder(model_name, device)
    is_text = encoder.kind == "text"
    b = _encode_side(right, encoder, is_text)
    if left is None:
        features = b
    else:
        a = _encode_side(left, encoder, is_text)
        features = 0.5 * (a + b)
        features = features / np.maximum(
            np.linalg.norm(features, axis=1, keepdims=True), 1e-12
        )
    q_text = f"query: {predicate}" if is_text else predicate
    query = encoder.encode_texts([q_text])[0]
    scores = (features @ query).astype(np.float32)
    return scores, features.astype(np.float32), query.astype(np.float32)
