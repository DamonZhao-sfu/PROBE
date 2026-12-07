from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

DEFAULT_CE_MODEL = "Qwen/Qwen3-VL-Reranker-2B"
SUPPORTED_CE_MODELS = (DEFAULT_CE_MODEL, "jinaai/jina-reranker-m0")
QWEN_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
)
_CE_CACHE: dict[tuple, object] = {}


@dataclass(frozen=True)
class CrossEncoderConfig:
    model: str = DEFAULT_CE_MODEL
    device: str = "cuda"
    batch_size: int = 16
    max_pixels: int = 262144
    max_text_chars: int = 2000

    def __post_init__(self) -> None:
        if self.model not in SUPPORTED_CE_MODELS:
            raise ValueError(f"unsupported cross-encoder: {self.model}")
        if self.batch_size < 1 or self.max_pixels < 4096 or self.max_text_chars < 1:
            raise ValueError("invalid cross-encoder configuration")


def _forward_last_token(model, enc):
    model.rope_deltas = None
    kwargs = dict(enc)
    if kwargs.get("pixel_values") is None:
        am = kwargs["attention_mask"]
        pos = (am.long().cumsum(-1) - 1).clamp(min=0)
        kwargs["position_ids"] = pos.unsqueeze(0).expand(3, -1, -1)
    return model(**kwargs).last_hidden_state[:, -1]


def _linear_patch_embed(visual) -> None:
    import torch.nn.functional as F

    pe = visual.patch_embed
    w = pe.proj.weight.reshape(pe.proj.weight.shape[0], -1)
    b = pe.proj.bias

    def forward(hidden_states):
        return F.linear(hidden_states.reshape(-1, w.shape[1]).to(w.dtype), w, b)

    pe.forward = forward


class _QwenVLReranker:
    def __init__(self, cfg: CrossEncoderConfig, model_path: str) -> None:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.cfg = cfg
        dtype = torch.bfloat16 if cfg.device.startswith("cuda") else torch.float32
        lm = (
            Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=dtype)
            .to(cfg.device)
            .eval()
        )
        self.model = lm.model
        _linear_patch_embed(self.model.visual)
        self.proc = AutoProcessor.from_pretrained(model_path, padding_side="left")
        vocab = self.proc.tokenizer.get_vocab()
        w = lm.lm_head.weight.data
        self.w = (w[vocab["yes"]] - w[vocab["no"]]).to(
            device=cfg.device, dtype=torch.float32
        )
        del lm.lm_head
        self._images: dict[str, object] = {}

    def _image(self, path: str):
        from PIL import Image

        im = self._images.get(path)
        if im is None:
            im = Image.open(path).convert("RGB")
            px = im.width * im.height
            scale = 1.0
            if px > self.cfg.max_pixels:
                scale = (self.cfg.max_pixels / px) ** 0.5
            elif px < 4096:
                scale = (4096 / px) ** 0.5
            w = max(32, int(im.width * scale) // 32 * 32)
            h = max(32, int(im.height * scale) // 32 * 32)
            if (w, h) != im.size:
                im = im.resize((w, h), Image.BICUBIC)
            self._images[path] = im
        return im

    def _side(self, row: dict, prefix: str, images: list) -> list[dict]:
        content: list[dict] = [{"type": "text", "text": prefix}]
        if row.get("image"):
            content.append({"type": "image"})
            images.append(self._image(row["image"]))
        if row.get("text"):
            content.append(
                {"type": "text", "text": row["text"][: self.cfg.max_text_chars]}
            )
        if len(content) == 1:
            content.append({"type": "text", "text": "NULL"})
        return content

    def encode(
        self, left: list[dict], right: list[dict], predicate: str
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        scores: list[np.ndarray] = []
        hidden: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(left), self.cfg.batch_size):
                texts: list[str] = []
                images: list = []
                for a, b in zip(
                    left[i : i + self.cfg.batch_size],
                    right[i : i + self.cfg.batch_size],
                ):
                    user = [{"type": "text", "text": "<Instruct>: " + predicate}]
                    user += self._side(a, "<Query>:", images)
                    user += self._side(b, "\n<Document>:", images)
                    msgs = [
                        {"role": "system", "content": [{"type": "text", "text": QWEN_SYSTEM}]},
                        {"role": "user", "content": user},
                    ]
                    texts.append(
                        self.proc.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True
                        )
                    )
                enc = self.proc(
                    text=texts,
                    images=images or None,
                    padding=True,
                    return_tensors="pt",
                    do_resize=False,
                ).to(self.model.device)
                h = _forward_last_token(self.model, enc)
                scores.append((h.float() @ self.w).cpu().numpy())
                hidden.append(h.float().cpu().numpy())
        self._images.clear()
        return np.concatenate(scores).astype(np.float32), np.concatenate(hidden).astype(
            np.float32
        )


class _JinaM0Reranker:
    SCORE_TOKEN_ID = 100

    def __init__(self, cfg: CrossEncoderConfig, model_path: str) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.cfg = cfg
        dtype = torch.bfloat16 if cfg.device.startswith("cuda") else torch.float32
        m = (
            AutoModel.from_pretrained(model_path, dtype=dtype, trust_remote_code=True)
            .to(cfg.device)
            .eval()
        )
        self.model = m
        self.score_head = copy.deepcopy(m.score).float()
        self.proc = AutoProcessor.from_pretrained(
            model_path,
            max_pixels=cfg.max_pixels,
            min_pixels=3136,
            trust_remote_code=True,
            padding_side="left",
        )
        self._images: dict[str, object] = {}

    def _image(self, path: str):
        from PIL import Image

        im = self._images.get(path)
        if im is None:
            im = Image.open(path).convert("RGB")
            self._images[path] = im
        return im

    def _side(self, row: dict, images: list) -> str:
        parts: list[str] = []
        if row.get("image"):
            parts.append("<|vision_start|><|image_pad|><|vision_end|>")
            images.append(self._image(row["image"]))
        if row.get("text"):
            parts.append(row["text"][: self.cfg.max_text_chars])
        return "\n".join(parts) if parts else "NULL"

    def encode(
        self, left: list[dict], right: list[dict], predicate: str
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        scores: list[np.ndarray] = []
        hidden: list[np.ndarray] = []
        dev = next(self.model.parameters()).device
        with torch.no_grad():
            for i in range(0, len(left), self.cfg.batch_size):
                texts: list[str] = []
                images: list = []
                for a, b in zip(
                    left[i : i + self.cfg.batch_size],
                    right[i : i + self.cfg.batch_size],
                ):
                    doc_imgs: list = []
                    qry_imgs: list = []
                    doc = self._side(b, doc_imgs)
                    qry = self._side(a, qry_imgs)
                    images += doc_imgs + qry_imgs
                    texts.append(f"{predicate}\n**Document**:\n{doc}\n**Query**:\n{qry}")
                enc = self.proc(
                    text=texts, images=images or None, padding=True, return_tensors="pt"
                )
                n = enc["input_ids"].size(0)
                tok = torch.full(
                    (n, 1), self.SCORE_TOKEN_ID, dtype=enc["input_ids"].dtype
                )
                enc["input_ids"] = torch.cat([enc["input_ids"], tok], dim=1)
                enc["attention_mask"] = torch.cat(
                    [
                        enc["attention_mask"],
                        torch.ones(n, 1, dtype=enc["attention_mask"].dtype),
                    ],
                    dim=1,
                )
                if "mm_token_type_ids" in enc:
                    enc["mm_token_type_ids"] = torch.cat(
                        [
                            enc["mm_token_type_ids"],
                            torch.zeros(n, 1, dtype=enc["mm_token_type_ids"].dtype),
                        ],
                        dim=1,
                    )
                enc = enc.to(dev)
                if hasattr(self.model, "model"):
                    self.model.model.rope_deltas = None
                out = self.model.model(**dict(enc), use_cache=False)
                h = out.last_hidden_state[:, -1]
                s = self.score_head(h.float()).squeeze(-1)
                scores.append(s.float().cpu().numpy())
                hidden.append(h.float().cpu().numpy())
        self._images.clear()
        return np.concatenate(scores).astype(np.float32), np.concatenate(hidden).astype(
            np.float32
        )


def encode_cross_encoder(
    left: list[dict],
    right: list[dict],
    predicate: str,
    config: CrossEncoderConfig | None = None,
    *,
    model_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    cfg = config or CrossEncoderConfig()
    if not left:
        return np.empty(0, dtype=np.float32), np.empty((0, 0), dtype=np.float32)
    resolved = model_path or cfg.model
    key = (cfg.model, resolved, cfg.device, cfg.max_pixels, cfg.max_text_chars)
    encoder = _CE_CACHE.get(key)
    if encoder is None:
        cls = _QwenVLReranker if cfg.model == DEFAULT_CE_MODEL else _JinaM0Reranker
        encoder = cls(cfg, resolved)
        _CE_CACHE[key] = encoder
    return encoder.encode(left, right, predicate)
