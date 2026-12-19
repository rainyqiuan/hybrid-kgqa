"""Knowledge-graph utilities for MetaQA (or any head|relation|tail KG).

MetaQA stores triples as ``head|relation|tail`` and traverses every relation in
both directions (e.g. ``Movie|directed_by|Person`` is also used to walk from a
director to the films they directed).  We therefore build an undirected
relation-indexed adjacency list.

Entity types are *not* given in the KG.  We induce a light-weight type system
from structural regularities (has_genre/in_language/release_year/... only leave
movies), which is later used by the answer-type consistency feature.
"""
from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

RELATIONS = [
    "directed_by",
    "starred_actors",
    "written_by",
    "has_genre",
    "in_language",
    "release_year",
    "has_tags",
    "has_imdb_rating",
    "has_imdb_votes",
]

MOVIE_ONLY_RELS = ("has_genre", "in_language", "release_year", "has_imdb_rating", "has_imdb_votes")
PERSON_RELS = ("directed_by", "starred_actors", "written_by")


class KnowledgeGraph:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.adj: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self.triples: list[tuple[str, str, str]] = []
        self.relation_counts: dict[str, int] = defaultdict(int)
        self._load()
        self._infer_types()

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) != 3:
                    continue
                h, r, t = parts
                if r not in RELATIONS:
                    # MetaQA has exactly the nine relations above; ignore others safely.
                    continue
                self.adj[h][r].add(t)
                self.adj[t][r].add(h)
                self.triples.append((h, r, t))
                self.relation_counts[r] += 1

    # --------------------------------------------------------------- type system
    def _infer_types(self) -> None:
        movies: set[str] = set()
        genres: set[str] = set()
        languages: set[str] = set()
        years: set[str] = set()
        ratings: set[str] = set()
        votes: set[str] = set()

        for h, r, t in self.triples:
            if r == "has_genre":
                movies.add(h); genres.add(t)
            elif r == "in_language":
                movies.add(h); languages.add(t)
            elif r == "release_year":
                movies.add(h); years.add(t)
            elif r == "has_imdb_rating":
                movies.add(h); ratings.add(t)
            elif r == "has_imdb_votes":
                movies.add(h); votes.add(t)

        persons: set[str] = set()
        for h, r, t in self.triples:
            if r in PERSON_RELS:
                if h in movies:
                    persons.add(t)
                elif t in movies:
                    persons.add(h)

        tags: set[str] = set()
        for h, r, t in self.triples:
            if r == "has_tags":
                if h in movies:
                    tags.add(t)
                elif t in movies:
                    tags.add(h)

        self.entities: set[str] = set(self.adj.keys())
        self.types: dict[str, set[str]] = defaultdict(set)
        for name, pool in [
            ("movie", movies), ("person", persons), ("genre", genres),
            ("language", languages), ("year", years), ("tag", tags),
            ("rating", ratings), ("votes", votes),
        ]:
            for e in pool:
                self.types[e].add(name)

    def entity_types(self, entity: str) -> set[str]:
        return self.types.get(entity, {"other"})

    def primary_type(self, entity: str) -> str:
        ts = self.entity_types(entity)
        for t in ("movie", "person", "genre", "language", "year", "tag", "rating", "votes"):
            if t in ts:
                return t
        return "other"

    # ---------------------------------------------------------------- execution
    @lru_cache(maxsize=200_000)
    def execute_tuple(self, entity: str, seq: tuple[str, ...]) -> frozenset[str]:
        """Follow a relation sequence from ``entity``; relations are undirected."""
        frontier = {entity}
        for rel in seq:
            nxt: set[str] = set()
            for e in frontier:
                nbrs = self.adj.get(e)
                if nbrs:
                    nxt.update(nbrs.get(rel, ()))
            frontier = nxt
            if not frontier:
                break
        return frozenset(frontier)

    def execute(self, entity: str, seq: Sequence[str]) -> frozenset[str]:
        return self.execute_tuple(entity, tuple(seq))

    # --------------------------------------------------------------- linking
    def link(self, text: str, hint: str | None = None) -> str | None:
        """Entity linking: bracketed span > exact match > longest substring match."""
        if hint and hint in self.adj:
            return hint
        if "[" in text and "]" in text:
            cand = text[text.find("[") + 1: text.find("]")]
            if cand in self.adj:
                return cand
        # Longest entity name contained in the question (case-sensitive first).
        best = None
        for e in self.adj.keys():
            if len(e) >= 3 and e in text:
                if best is None or len(e) > len(best):
                    best = e
        return best

    def stats(self) -> dict[str, int]:
        return {
            "triples": len(self.triples),
            "entities": len(self.entities),
            "relations": len(self.relation_counts),
        }


def load_eval(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
