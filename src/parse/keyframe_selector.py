from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    CLIPModel,
    CLIPProcessor,
)

from src.common.models import FrameInfo, KeyframeResult


@dataclass
class KeyframeConfig:
    clip_model_name: str
    dino_model_name: str
    clip_similarity_threshold: float
    dino_similarity_threshold: float
    fusion_strategy: str
    device: str = "cpu"


def _load_with_retry(load_fn):
    try:
        return load_fn(force_download=False)
    except OSError as err:
        message = str(err)
        if "Consistency check failed" not in message:
            raise
        return load_fn(force_download=True)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors / norms


def _adjacent_keep_indices(embeddings: np.ndarray, threshold: float) -> List[int]:
    if len(embeddings) == 0:
        return []
    keep = [0]
    for idx in range(1, len(embeddings)):
        similarity = float(np.dot(embeddings[idx - 1], embeddings[idx]))
        if similarity < threshold:
            keep.append(idx)
    return keep


def _load_images(frame_infos: Iterable[FrameInfo]) -> List[Image.Image]:
    images: List[Image.Image] = []
    for frame in frame_infos:
        image = Image.open(Path(frame.path)).convert("RGB")
        images.append(image)
    return images


def _clip_embeddings(
    images: List[Image.Image], model_name: str, device: str, batch_size: int = 16
) -> np.ndarray:
    processor = _load_with_retry(
        lambda force_download: CLIPProcessor.from_pretrained(
            model_name, force_download=force_download
        )
    )
    model = _load_with_retry(
        lambda force_download: CLIPModel.from_pretrained(
            model_name, force_download=force_download
        )
    ).to(device)
    model.eval()

    outputs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            tensor_batch = processor(images=batch, return_tensors="pt")
            tensor_batch = {k: v.to(device) for k, v in tensor_batch.items()}
            image_features = model.get_image_features(**tensor_batch)
            outputs.append(image_features.detach().cpu().numpy())

    embeddings = np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 1))
    return _normalize(embeddings)


def _dino_embeddings(
    images: List[Image.Image], model_name: str, device: str, batch_size: int = 16
) -> np.ndarray:
    processor = _load_with_retry(
        lambda force_download: AutoImageProcessor.from_pretrained(
            model_name, force_download=force_download
        )
    )
    model = _load_with_retry(
        lambda force_download: AutoModel.from_pretrained(
            model_name, force_download=force_download
        )
    ).to(device)
    model.eval()

    outputs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            tensor_batch = processor(images=batch, return_tensors="pt")
            tensor_batch = {k: v.to(device) for k, v in tensor_batch.items()}
            model_out = model(**tensor_batch)
            cls_embedding = model_out.last_hidden_state[:, 0, :]
            outputs.append(cls_embedding.detach().cpu().numpy())

    embeddings = np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 1))
    return _normalize(embeddings)


def select_keyframes(frame_infos: List[FrameInfo], config: KeyframeConfig) -> KeyframeResult:
    if config.fusion_strategy not in {"intersection", "union"}:
        raise ValueError("fusion_strategy must be 'intersection' or 'union'.")

    if not frame_infos:
        return KeyframeResult(strategy=config.fusion_strategy)

    images = _load_images(frame_infos)
    clip_emb = _clip_embeddings(images, config.clip_model_name, config.device)
    dino_emb = _dino_embeddings(images, config.dino_model_name, config.device)

    clip_indices = _adjacent_keep_indices(clip_emb, config.clip_similarity_threshold)
    dino_indices = _adjacent_keep_indices(dino_emb, config.dino_similarity_threshold)

    clip_set = set(clip_indices)
    dino_set = set(dino_indices)
    if config.fusion_strategy == "intersection":
        selected = sorted(clip_set.intersection(dino_set))
    else:
        selected = sorted(clip_set.union(dino_set))

    return KeyframeResult(
        strategy=config.fusion_strategy,
        clip_indices=clip_indices,
        dino_indices=dino_indices,
        selected_indices=selected,
    )
