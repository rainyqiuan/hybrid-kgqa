"""Feature extraction for candidate relation paths.

Eleven features are produced for every candidate relation sequence:

semantic / prior features
    emb            cosine(question embedding, sequence prototype embedding)
    lex            mean lexical cue match between question and relations
    llm_exact      1 if the sequence equals the large-model plan
    llm_prefix     longest common prefix ratio with the large-model plan
    ret_contrast   contrastive retrieval log-odds (same-sequence vs other-sequence memory)
    ret_nearest    max cosine similarity to a memory question with the same sequence

execution / structure features
    nonempty       1 if the path is executable from the topic entity
    type_match     answer-type consistency with the interrogative cue
    type_purity    fraction of answers sharing the majority entity type
    log_size       log1p(|answer set|) / 3
    answer_count   indicator of multi-answer (|A| > 1)
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from .kb import RELATIONS, KnowledgeGraph

FEATURE_NAMES = [
    "emb", "lex", "llm_exact", "llm_prefix", "ret_contrast", "ret_nearest",
    "nonempty", "type_match", "type_purity", "log_size", "multi_answer",
]

REL_CUES = {
    "directed_by": r"direct|director|directors|directed|filmmaker|helm|realiz",
    "starred_actors": r"act|actor|actors|actress|star|stars|starred|starring|appear|appeared|cast|play|played|role|live|staged",
    "written_by": r"writ|writer|writers|screenwriter|screenplay|script|wrote|written|author",
    "has_genre": r"genre|genres|type|types|kind|kinds|category|categories",
    "in_language": r"language|languages|spoken|tongue",
    "release_year": r"year|years|when|released|release|premiere",
    "has_tags": r"tag|tags|subject|subjects|theme|themes|about|keyword|keywords",
    "has_imdb_rating": r"rating|ratings|rated|score",
    "has_imdb_votes": r"vote|votes|voted",
}
REL_CUE_RE = {r: re.compile(p) for r, p in REL_CUES.items()}


def strip_entity(question: str, entity: str | None) -> str:
    """Remove the topic entity (and its brackets) before reading lexical cues."""
    q = re.sub(r"\[[^\]]*\]", " ", question)
    if entity:
        q = q.replace(entity, " ")
    return re.sub(r"\s+", " ", q).strip().lower()


def expected_answer_types(question: str, entity: str | None = None) -> set[str] | None:
    """Heuristic answer-type set derived from the interrogative wording."""
    q = strip_entity(question, entity)
    if not q:
        return None
    rules = [
        (r"\b(year|years|when)\b", {"year"}),
        (r"\b(genre|genres|type|types|kind|kinds|category|categories)\b", {"genre"}),
        (r"\b(language|languages|spoken|tongue)\b", {"language"}),
        (r"\b(tag|tags|subject|subjects|theme|themes)\b", {"tag"}),
        (r"\bratings?\b", {"rating"}),
        (r"\bvotes?\b", {"votes"}),
        (r"\b(who|whom|director|directors|actor|actors|actress|writer|writers|screenwriter|screenwriters|co-directors|cast|person|people)\b", {"person"}),
        (r"\b(movie|movies|film|films|appear|appears|appeared|starred|acted|directed|written|released)\b", {"movie"}),
    ]
    for pattern, types in rules:
        if re.search(pattern, q):
            return types
    return None


def lexical_cues(question: str, entity: str | None = None) -> dict[str, float]:
    q = strip_entity(question, entity)
    return {r: (1.0 if REL_CUE_RE[r].search(q) else 0.0) for r in RELATIONS}


def lcp_ratio(seq: Sequence[str], plan: Sequence[str] | None) -> float:
    if not plan:
        return 0.0
    n = 0
    for a, b in zip(seq, plan):
        if a != b:
            break
        n += 1
    return n / max(1, len(seq))


@dataclass
class SequenceMemory:
    """Few-shot labelled memory used by contrastive retrieval."""
    by_hop: dict[int, dict] = field(default_factory=dict)

    def add(self, hop: int, questions: list[str], seqs: list[tuple[str, ...]], embeddings: np.ndarray):
        self.by_hop[hop] = {
            "questions": questions,
            "seqs": [tuple(s) for s in seqs],
            "embs": np.asarray(embeddings, dtype=np.float32),
        }

    def retrieve(self, hop: int, query_emb: np.ndarray, seq: Sequence[str],
                 gamma: float = 12.0, exclude_idx: int | None = None):
        data = self.by_hop.get(hop)
        if data is None or len(data["seqs"]) == 0:
            return 0.0, -1.0
        sims = data["embs"] @ query_emb.astype(np.float32)
        same = np.array([tuple(s) == tuple(seq) for s in data["seqs"]])
        valid = np.ones(len(sims), dtype=bool)
        if exclude_idx is not None and 0 <= exclude_idx < len(sims):
            valid[exclude_idx] = False
        pos = sims[same & valid]
        neg = sims[(~same) & valid]
        if len(pos) == 0:
            return -1.0, float(sims[valid].max()) if valid.any() else -1.0
        if len(neg) == 0:
            return float(pos.max()), float(pos.max())
        pos_lse = float(np.log(np.exp(gamma * (pos - pos.max())).sum()) / gamma + pos.max())
        neg_lse = float(np.log(np.exp(gamma * (neg - neg.max())).sum()) / gamma + neg.max())
        return pos_lse - neg_lse, float(pos.max())

    def subset(self, indices: Sequence[int]) -> "SequenceMemory":
        """Return a memory restricted to the given indices (per-hop aligned)."""
        out = SequenceMemory()
        for hop, data in self.by_hop.items():
            idx = [i for i in indices if i < len(data["seqs"])]
            out.by_hop[hop] = {
                "questions": [data["questions"][i] for i in idx],
                "seqs": [data["seqs"][i] for i in idx],
                "embs": data["embs"][idx] if idx else np.zeros((0, data["embs"].shape[1]), dtype=np.float32),
            }
        return out


class FeatureExtractor:
    def __init__(self, kb: KnowledgeGraph, prototypes_path: str | Path,
                 prototype_embeddings: dict[str, np.ndarray] | None = None):
        self.kb = kb
        self.prototypes: dict[str, list[str]] = json.loads(
            Path(prototypes_path).read_text(encoding="utf-8")
        )
        self.prototype_embeddings = prototype_embeddings or {}
        self._rel_vecs: dict[str, np.ndarray] = {}
        if self.prototype_embeddings:
            for r, phrases in self.prototypes.items():
                vs = [self.prototype_embeddings[p] for p in phrases if p in self.prototype_embeddings]
                if vs:
                    v = np.mean(vs, axis=0)
                    self._rel_vecs[r] = v / (np.linalg.norm(v) + 1e-9)
        self._seq_vec_cache: dict[tuple[str, ...], np.ndarray] = {}

    # ------------------------------------------------------------ embeddings
    def set_prototype_embeddings(self, prototype_embeddings: dict[str, np.ndarray]) -> None:
        self.prototype_embeddings = prototype_embeddings
        self._rel_vecs.clear()
        for r, phrases in self.prototypes.items():
            vs = [prototype_embeddings[p] for p in phrases if p in prototype_embeddings]
            if vs:
                v = np.mean(vs, axis=0)
                self._rel_vecs[r] = v / (np.linalg.norm(v) + 1e-9)

    def seq_embedding(self, seq: Sequence[str]) -> np.ndarray:
        key = tuple(seq)
        if key not in self._seq_vec_cache:
            if not self._rel_vecs:
                raise RuntimeError("prototype embeddings are not initialised")
            v = np.mean([self._rel_vecs[r] for r in seq], axis=0)
            self._seq_vec_cache[key] = v / (np.linalg.norm(v) + 1e-9)
        return self._seq_vec_cache[key]

    def semantic_score(self, query_emb: np.ndarray, seq: Sequence[str]) -> float:
        q = query_emb.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        return float(np.dot(q, self.seq_embedding(seq)))

    # -------------------------------------------------------------- features
    def extract(self, question: str, entity: str | None, hop: int, seq: Sequence[str],
                query_emb: np.ndarray | None = None, memory: SequenceMemory | None = None,
                llm_plan: Sequence[str] | None = None, cues: dict[str, float] | None = None,
                exp_types: set[str] | None = None, ret_exclude: int | None = None) -> dict:
        seq = tuple(seq)
        if cues is None:
            cues = lexical_cues(question, entity)
        if exp_types is None:
            exp_types = expected_answer_types(question, entity)

        emb_score = self.semantic_score(query_emb, seq) if query_emb is not None else 0.0
        lex = float(np.mean([cues.get(r, 0.0) for r in seq])) if seq else 0.0

        if llm_plan:
            llm_exact = 1.0 if tuple(llm_plan) == seq else 0.0
            llm_prefix = lcp_ratio(seq, llm_plan)
        else:
            llm_exact, llm_prefix = 0.0, 0.0

        if memory is not None and query_emb is not None:
            ret_contrast, ret_nearest = memory.retrieve(hop, query_emb, seq, exclude_idx=ret_exclude)
        else:
            ret_contrast, ret_nearest = 0.0, -1.0

        answers = self.kb.execute(entity, seq) if entity else frozenset()
        nonempty = 1.0 if answers else 0.0
        if answers:
            type_counts = Counter(self.kb.primary_type(a) for a in answers)
            major, major_n = type_counts.most_common(1)[0]
            purity = major_n / len(answers)
        else:
            major, purity = "other", 0.0
        if exp_types is None:
            type_match = 0.5
        else:
            type_match = 1.0 if major in exp_types else 0.0
        log_size = math.log1p(len(answers)) / 3.0
        multi = 1.0 if len(answers) > 1 else 0.0

        feats = {
            "emb": emb_score, "lex": lex,
            "llm_exact": llm_exact, "llm_prefix": llm_prefix,
            "ret_contrast": ret_contrast, "ret_nearest": ret_nearest,
            "nonempty": nonempty, "type_match": type_match, "type_purity": purity,
            "log_size": log_size, "multi_answer": multi,
        }
        return {
            "seq": list(seq),
            "features": feats,
            "vector": np.array([feats[k] for k in FEATURE_NAMES], dtype=np.float32),
            "answers": sorted(answers),
            "answer_type": major,
        }
