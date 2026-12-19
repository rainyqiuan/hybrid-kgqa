"""Warm the embedding cache for prototypes, memory pool and evaluation questions."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.ollama_client import EMBED_MODEL, OllamaClient  # noqa: E402


def main():
    client = OllamaClient(cache_path=ROOT / "data" / "embed_cache_qwen3-embedding.npz")
    protos = json.loads((ROOT / "data" / "relation_prototypes.json").read_text(encoding="utf-8"))
    texts = [p for ps in protos.values() for p in ps]
    for name in ["memory.jsonl", "test.jsonl"]:
        rows = [json.loads(l) for l in (ROOT / "data" / "eval" / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        texts.extend(r["question"] for r in rows)
    texts = list(dict.fromkeys(texts))
    t = time.time()
    client.embed(texts, model=EMBED_MODEL)
    print(f"cached {len(texts)} texts in {time.time()-t:.1f}s")


if __name__ == "__main__":
    main()
