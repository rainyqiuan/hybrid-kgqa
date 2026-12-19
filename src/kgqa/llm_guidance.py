"""Large-model semantic guidance: zero/few-shot relation-path planning.

Qwen3-8B (served locally by Ollama) reads the question, the nine relation
definitions and six compositional exemplars, and proposes one relation sequence.
The plan is used as a semantic prior (exact-match and prefix-match features)
rather than as the final answer, so an erroneous plan cannot directly create an
unsupported answer.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .kb import RELATIONS
from .ollama_client import CHAT_MODEL, OllamaClient

REL_DESC = """- directed_by: movie <-> person (who directed / films directed by)
- starred_actors: movie <-> person (who acted / movies starred by / appears in)
- written_by: movie <-> person (who wrote / films written by)
- has_genre: movie -> genre
- in_language: movie -> language
- release_year: movie -> year
- has_tags: movie <-> tag (keywords/subjects)
- has_imdb_rating: movie -> rating
- has_imdb_votes: movie -> votes"""

SHOTS = """Examples:
Q: "which person directed the movies starred by [A]" (2-hop) -> ["starred_actors","directed_by"]
Q: "the films that share actors with the film [B] were in which languages" (3-hop) -> ["starred_actors","starred_actors","in_language"]
Q: "who are the directors that the actors in their movies also appear in the movie [C]" (3-hop) -> ["starred_actors","starred_actors","directed_by"]
Q: "what types are the films directed by the director of [D]" (3-hop) -> ["directed_by","directed_by","has_genre"]
Q: "who acted in the films directed by the director of [E]" (3-hop) -> ["directed_by","directed_by","starred_actors"]
Q: "which are the directors of films written by the writer of [F]" (3-hop) -> ["written_by","written_by","directed_by"]
Rules: All relations are traversable in both directions. "share directors/actors/writers with film M" means go from M to a person then back to films (the same relation twice). The last relation corresponds to the answer type: year->release_year, genre/types->has_genre, language->in_language, person (who/actor/director/writer)->directed_by/starred_actors/written_by, movie/film->directed_by/starred_actors/written_by."""


def build_auto_prompt(question: str) -> str:
    return (
        f"{REL_DESC}\n{SHOTS}\nQuestion: {question}\n"
        "Decide the minimum number of hops (1 to 3) and the relation sequence. "
        "Return JSON only: {\"hop\": 2, \"relations\": [\"...\", ...]}."
    )


def build_plan_prompt(question: str, hop: int) -> str:
    return (
        f"{REL_DESC}\n{SHOTS}\nQuestion: {question}\n"
        f"Hop count: {hop}. Return JSON only: {{\"relations\": [\"...\", ...]}} "
        f"with exactly {hop} names."
    )


class LLMGuide:
    def __init__(self, client: OllamaClient | None = None, model: str = CHAT_MODEL,
                 cache_path: str | Path | None = None):
        self.client = client
        self.model = model
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict] = {}
        self._load()

    @staticmethod
    def _key(question: str, hop: int, model: str) -> str:
        return hashlib.md5(f"{model}|{hop}|{question}".encode("utf-8")).hexdigest()

    def _load(self) -> None:
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row

    def _append(self, row: dict) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def plan(self, question: str, hop: int, use_cache: bool = True) -> dict:
        key = self._key(question, hop, self.model)
        if use_cache and key in self.cache:
            return self.cache[key]
        if self.client is None:
            raise RuntimeError("LLMGuide needs a client to compute new plans")
        t0 = time.time()
        raw = self.client.chat(build_plan_prompt(question, hop), model=self.model, num_predict=48)
        try:
            parsed = json.loads(raw)
            seq = [s for s in parsed.get("relations", []) if s in RELATIONS]
        except Exception:
            seq = []
        row = {
            "key": key, "question": question, "hop": hop, "model": self.model,
            "relations": seq, "valid": len(seq) == hop, "raw": raw[:300],
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }
        self.cache[key] = row
        self._append(row)
        return row

    def get_cached(self, question: str, hop: int) -> list[str] | None:
        key = self._key(question, hop, self.model)
        row = self.cache.get(key)
        if row and row.get("valid"):
            return row["relations"]
        return None

    def plan_auto(self, question: str) -> dict | None:
        """Infer hop count and relation plan in one model call."""
        key = hashlib.md5(f"{self.model}|auto|{question}".encode("utf-8")).hexdigest()
        if key in self.cache:
            row = self.cache[key]
            return row if row.get("valid") else None
        if self.client is None:
            return None
        t0 = time.time()
        raw = self.client.chat(build_auto_prompt(question), model=self.model, num_predict=60)
        try:
            parsed = json.loads(raw)
            seq = [s for s in parsed.get("relations", []) if s in RELATIONS]
            hop = int(parsed.get("hop", len(seq)))
        except Exception:
            seq, hop = [], 0
        valid = 1 <= len(seq) == hop <= 3
        row = {
            "key": key, "question": question, "hop": hop, "mode": "auto", "model": self.model,
            "relations": seq, "valid": valid, "raw": raw[:300],
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }
        self.cache[key] = row
        self._append(row)
        return row if valid else None
