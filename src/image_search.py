# src/image_search.py
from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import ollama
import pandas as pd


VISION_MODEL_DEFAULT = "llava:latest"          # you have this in `ollama list`
EMBED_MODEL_DEFAULT = "embeddinggemma:latest"  # you have this too


def describe_image(image_path: str | Path, prompt: str = "Describe this image in 1-2 sentences.") -> str:
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Ollama Python expects images as bytes/base64 (NOT a PIL Image object)
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")

    res = ollama.chat(
        model=VISION_MODEL_DEFAULT,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64],
            }
        ],
    )

    return res["message"]["content"].strip()


def embed_text(text: str) -> np.ndarray:
    res = ollama.embeddings(model=EMBED_MODEL_DEFAULT, prompt=text)
    vec = np.array(res["embedding"], dtype=np.float32)
    return vec


def add_to_model(df: pd.DataFrame, filename: str, description: str, embedding: np.ndarray) -> pd.DataFrame:
    row = {
        "filename": filename,
        "description": description,
        "embedding": json.dumps(embedding.tolist()),  # store as JSON string for CSV
    }
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return -1.0
    return float(np.dot(a, b) / denom)


def find_best_match(df: pd.DataFrame, query_embedding: np.ndarray) -> Tuple[str, str, float]:
    best_i = -1
    best_score = -1.0

    for i, row in df.iterrows():
        emb = np.array(json.loads(row["embedding"]), dtype=np.float32)
        score = _cosine_similarity(query_embedding, emb)
        if score > best_score:
            best_score = score
            best_i = i

    if best_i < 0:
        raise ValueError("Model is empty. Add some images first.")

    return df.loc[best_i, "filename"], df.loc[best_i, "description"], best_score


def save_model_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_model_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    return df
