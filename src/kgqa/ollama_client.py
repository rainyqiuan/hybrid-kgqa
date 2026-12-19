"""Thin local Ollama client with disk-cached embeddings and chat calls."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import requests

DEFAULT_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "qwen3-embedding:0.6b"
CHAT_MODEL = "qwen3:8b"


def _key(text: str, model: str) -> str:
    return hashlib.md5((model + "\x00" + text).encode("utf-8")).hexdigest()


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL,
                 cache_path: str | Path | None = None, timeout: int = 180):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.cache_path = Path(cache_path) if cache_path else None
        self._emb_cache: dict[str, np.ndarray] = {}
        self._load_cache()

    # ------------------------------------------------------------------ cache
    def _load_cache(self) -> None:
        if self.cache_path and self.cache_path.exists():
            try:
                with np.load(self.cache_path, allow_pickle=False) as data:
                    keys = data["keys"].tolist()
                    vecs = data["vecs"]
                self._emb_cache = {k: vecs[i] for i, k in enumerate(keys)}
            except Exception:
                # corrupted cache (e.g. interrupted write): start empty and rebuild
                self._emb_cache = {}

    def _save_cache(self) -> None:
        """Atomic write (temp file + os.replace) so concurrent readers never see a partial file."""
        if not self.cache_path:
            return
        keys = list(self._emb_cache.keys())
        if not keys:
            return
        vecs = np.stack([self._emb_cache[k] for k in keys]).astype(np.float32)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_name(
            f"{self.cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            with open(tmp, "wb") as fh:
                np.savez(fh, keys=np.array(keys), vecs=vecs)
            os.replace(tmp, self.cache_path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    # -------------------------------------------------------------- embedding
    def embed(self, texts: list[str], model: str = EMBED_MODEL, batch_size: int = 32) -> np.ndarray:
        missing = []
        for t in texts:
            k = _key(t, model)
            if k not in self._emb_cache:
                missing.append(t)
        # de-duplicate while keeping order
        missing = list(dict.fromkeys(missing))
        added = 0
        for i in range(0, len(missing), batch_size):
            batch = missing[i:i + batch_size]
            r = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": model, "input": batch},
                timeout=self.timeout,
            )
            r.raise_for_status()
            embs = r.json()["embeddings"]
            for t, v in zip(batch, embs):
                v = np.asarray(v, dtype=np.float32)
                self._emb_cache[_key(t, model)] = v / (np.linalg.norm(v) + 1e-9)
            added += len(batch)
            if added % (batch_size * 10) == 0:
                self._save_cache()
        if added:
            self._save_cache()
        out = [self._emb_cache[_key(t, model)] for t in texts]
        return np.stack(out).astype(np.float32)

    # ------------------------------------------------------------------- chat
    def chat(self, prompt: str, model: str = CHAT_MODEL, system: str | None = None,
             temperature: float = 0.0, num_predict: int = 64, json_format: bool = True,
             retries: int = 2) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": model,
            "stream": False,
            "think": False,
            "messages": messages,
            # 2048 tokens is enough for the short planning prompt and keeps the
            # KV cache small so the 8B model fits in 8 GB of VRAM without paging.
            "options": {"temperature": temperature, "num_predict": num_predict, "num_ctx": 2048},
        }
        if json_format:
            payload["format"] = "json"
        last_err = None
        for attempt in range(retries + 1):
            try:
                r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                r.raise_for_status()
                return r.json()["message"]["content"]
            except Exception as e:  # pragma: no cover - network robustness
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Ollama chat failed: {last_err}")

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return r.ok
        except Exception:
            return False
