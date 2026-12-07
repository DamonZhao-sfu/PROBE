from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")
_TYPED_PLACEHOLDER_RE = re.compile(r"\{(\w+):(\w+)\}")


def extract_typed_placeholders(prompt: str) -> dict[str, str]:
    return {col_name: col_type for col_type, col_name in _TYPED_PLACEHOLDER_RE.findall(prompt)}


def extract_image_columns(prompt: str) -> list[str]:
    typed = extract_typed_placeholders(prompt)
    return [col for col, ctype in typed.items() if ctype == "image"]


def extract_columns(prompt: str) -> list[str]:
    simple = _PLACEHOLDER_RE.findall(prompt)
    typed = list(extract_typed_placeholders(prompt).keys())
    return list(dict.fromkeys(simple + typed))


def _replace_placeholder(text: str, col: str, value: str) -> str:
    text = re.sub(r"\{\w+:" + re.escape(col) + r"\}", lambda _: value, text)
    return text.replace(f"{{{col}}}", value)


def _normalize_image_url(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith(("file://", "http://", "https://", "data:")):
        return raw
    return f"file://{raw}"


def build_row_message(
    row: dict[str, Any],
    prompt: str,
    columns: Sequence[str],
    image_columns: Sequence[str],
) -> str | list[dict[str, Any]]:
    img_set = set(image_columns)
    text_prompt = prompt
    media: list[dict[str, Any]] = []
    for col in columns:
        val = str(row.get(col, ""))
        if col in img_set:
            if val and val != "NULL":
                media.append(
                    {"type": "image_url", "image_url": {"url": _normalize_image_url(val)}}
                )
            text_prompt = re.sub(r"\{\w+:" + re.escape(col) + r"\}", "", text_prompt)
            text_prompt = text_prompt.replace(f"{{{col}}}", "")
        else:
            text_prompt = _replace_placeholder(text_prompt, col, val)
    if not img_set:
        return text_prompt
    return [{"type": "text", "text": text_prompt.strip()}, *media]


def build_pair_message(
    left_row: dict[str, Any],
    right_row: dict[str, Any],
    prompt: str,
    left_columns: Sequence[str],
    right_columns: Sequence[str],
    image_columns: Sequence[str],
) -> str | list[dict[str, Any]]:
    img_set = set(image_columns)
    text_prompt = prompt
    media: list[dict[str, Any]] = []
    for rec, cols in ((left_row, left_columns), (right_row, right_columns)):
        for col in cols:
            val = str(rec.get(col, ""))
            if col in img_set:
                if val and val != "NULL":
                    media.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": _normalize_image_url(val)},
                        }
                    )
                text_prompt = re.sub(
                    r"\{\w+:" + re.escape(col) + r"\}", "", text_prompt
                )
                text_prompt = text_prompt.replace(f"{{{col}}}", "")
            else:
                text_prompt = _replace_placeholder(text_prompt, col, val)
    if not img_set:
        return text_prompt
    return [{"type": "text", "text": text_prompt.strip()}, *media]


def row_contents(
    records: Sequence[dict[str, Any]],
    columns: Sequence[str],
    image_columns: Sequence[str] = (),
) -> list[dict[str, str | None]]:
    img_set = set(image_columns)
    out: list[dict[str, str | None]] = []
    for rec in records:
        parts: list[str] = []
        paths: list[str] = []
        for col in columns:
            val = rec.get(col)
            if val is None:
                continue
            if col in img_set:
                cleaned = str(val).removeprefix("file://").strip()
                if cleaned and cleaned != "NULL":
                    paths.append(cleaned)
            else:
                parts.append(f"{col}: {val}")
        if len(paths) > 1:
            raise ValueError("cross-encoder supports at most one image per side")
        out.append({"text": "\n".join(parts) or None, "image": paths[0] if paths else None})
    return out


def exclude_reflexive_pairs(
    pairs: Sequence[tuple[int, int]],
    left: Sequence[dict[str, Any]],
    right: Sequence[dict[str, Any]],
    id_columns: tuple[str, str] | None = None,
) -> list[tuple[int, int]]:
    if id_columns is None:
        return [(i, j) for i, j in pairs if len(left) != len(right) or i != j]
    lc, rc = id_columns
    return [(i, j) for i, j in pairs if str(left[i][lc]) != str(right[j][rc])]


def project_pca_features(hidden: np.ndarray, dim: int = 256) -> np.ndarray:
    x = np.asarray(hidden, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    x = x / norms
    if x.shape[0] <= 1:
        return x[:, :dim]
    r = int(max(1, min(int(dim), x.shape[1], x.shape[0] - 1)))
    if r < x.shape[1]:
        x = PCA(n_components=r, random_state=0).fit_transform(x).astype(np.float32)
    return x
