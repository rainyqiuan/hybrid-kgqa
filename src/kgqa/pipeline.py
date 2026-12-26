"""End-to-end HybridPath-KGQA reasoning system."""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from .features import (
    FEATURE_NAMES, FeatureExtractor, SequenceMemory,
    expected_answer_types, lexical_cues,
)
from .kb import RELATIONS, KnowledgeGraph, load_eval
from .llm_guidance import LLMGuide
from .ollama_client import CHAT_MODEL, EMBED_MODEL, OllamaClient
from .ranker import ConfidenceCalibrator, PathRanker
from .search import SearchContext, exhaustive_sequences, hybrid_pool, search_astar, search_beam, search_ga, search_mcts

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BUDGETS = {"astar_budget": 16, "mcts_iters": 28, "ga_pop": 12, "ga_gens": 4}
DISABLED_SETS = {
    "none": [],
    "no_llm": ["llm_exact", "llm_prefix"],
    "no_retrieval": ["ret_contrast", "ret_nearest"],
    "no_structure": ["type_match", "type_purity", "nonempty", "log_size", "multi_answer"],
    "no_lexical": ["lex"],
}



def _candidate_count(result: dict) -> int:
    """Number of distinct candidate paths produced by the selected search module."""
    stats = (result.get("search") or {}).get("stats") or {}
    for key in ("total_unique", "terminal_evaluations", "distinct_leaves", "evaluated_sequences"):
        if stats.get(key) is not None:
            return int(stats[key])
    return 0


class HybridQASystem:
    def __init__(self, data_dir: str | Path | None = None, k_memory: int = 64,
                 use_llm: bool = True, disabled_features: Sequence[str] | None = None,
                 budgets: dict | None = None, fit: bool = True,
                 embed_model: str = EMBED_MODEL, chat_model: str = CHAT_MODEL,
                 base_url: str = "http://localhost:11434", threshold: float = 0.5,
                 llm_mode: str = "live"):
        self.root = Path(data_dir) if data_dir else PROJECT_ROOT
        self.k_memory = k_memory
        self.use_llm = use_llm
        self.disabled = set(disabled_features or [])
        self.budgets = dict(DEFAULT_BUDGETS)
        if budgets:
            self.budgets.update(budgets)
        self.threshold = threshold
        self.llm_mode = llm_mode  # live | cache_only | off
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.use_retrieval = not ({"ret_contrast", "ret_nearest"} & self.disabled)
        self.use_structure = not ({"type_match", "type_purity", "nonempty", "log_size", "multi_answer"} <= self.disabled)
        self.use_lexical = "lex" not in self.disabled

        self.kb = KnowledgeGraph(self.root / "data" / "metaqa" / "kb.txt")
        self.client = OllamaClient(base_url=base_url, cache_path=self.root / "data" / f"embed_cache_{embed_model.split(':')[0]}.npz")
        self.guide = LLMGuide(self.client if llm_mode == "live" else None, model=chat_model,
                              cache_path=self.root / "data" / "llm_cache" / "plans.jsonl")

        self.extractor = FeatureExtractor(self.kb, self.root / "data" / "relation_prototypes.json")
        self._init_embeddings()
        self.memory_rows = load_eval(self.root / "data" / "eval" / "memory.jsonl")
        self.memory = self._build_memory(k_memory)
        self.pools: dict[int, list[dict]] = {}
        self.rankers: dict[int, PathRanker] = {}
        self.calibrators: dict[int, ConfidenceCalibrator] = {}
        self.calibration_info: dict[int, dict] = {}
        if fit:
            self.fit()

    # ------------------------------------------------------------- embeddings
    def _init_embeddings(self):
        protos = self.extractor.prototypes
        phrases = [p for ps in protos.values() for p in ps]
        proto_embs = self.client.embed(phrases, model=self.embed_model)
        self.extractor.set_prototype_embeddings({p: v for p, v in zip(phrases, proto_embs)})

    def _build_memory(self, k: int) -> SequenceMemory:
        mem = SequenceMemory()
        for hop in [1, 2, 3]:
            rows = [r for r in self.memory_rows if r["hop"] == hop][:k]
            qs = [r["question"] for r in rows]
            seqs = [tuple(r["gold_seq"]) for r in rows]
            embs = self.client.embed(qs, model=self.embed_model) if qs else np.zeros((0, 1024), dtype=np.float32)
            mem.add(hop, qs, seqs, embs)
        return mem

    # ---------------------------------------------------------------- training
    def _plan_for(self, question: str, hop: int) -> list[str] | None:
        if not self.use_llm or self.llm_mode == "off":
            return None
        if self.llm_mode == "cache_only":
            return self.guide.get_cached(question, hop)
        row = self.guide.plan(question, hop)
        return row["relations"] if row.get("valid") else None

    def _search_ctx(self, question: str, entity: str, hop: int, query_emb: np.ndarray,
                    memory: SequenceMemory, llm_plan: list[str] | None) -> SearchContext:
        return SearchContext(self.extractor, question, entity, hop, query_emb,
                             memory=memory if self.use_retrieval else None,
                             llm_plan=llm_plan, seed=hop,
                             use_structure=self.use_structure, use_lexical=self.use_lexical)

    def _make_pools(self):
        self.pools = {}
        for hop in [1, 2, 3]:
            rows = [r for r in self.memory_rows if r["hop"] == hop][: self.k_memory]
            embs = self.memory.by_hop[hop]["embs"]
            hop_pools = []
            for i, (r, emb) in enumerate(zip(rows, embs)):
                plan = self._plan_for(r["question"], hop)
                ctx = self._search_ctx(r["question"], r["entity"], hop, emb, self.memory, plan)
                res = hybrid_pool(ctx, **self.budgets)
                cands = [tuple(c) for c in res["candidates"]]
                if tuple(r["gold_seq"]) not in cands:
                    cands.append(tuple(r["gold_seq"]))
                hop_pools.append({"row": r, "seqs": cands, "llm_plan": plan})
            self.pools[hop] = hop_pools

    def _feature_matrix(self, hop: int, seqs, q_emb, memory: SequenceMemory,
                        llm_plan, question: str, entity: str, exclude_idx: int | None = None):
        cues = lexical_cues(question, entity)
        exp = expected_answer_types(question, entity)
        mem = memory if self.use_retrieval else None
        rows, answers = [], []
        for s in seqs:
            rec = self.extractor.extract(
                question, entity, hop, s, query_emb=q_emb, memory=mem,
                llm_plan=llm_plan, cues=cues, exp_types=exp, ret_exclude=exclude_idx,
            )
            feats = dict(rec["features"])
            if not self.use_llm:
                feats["llm_exact"] = 0.0
                feats["llm_prefix"] = 0.0
            for f in self.disabled:
                if f in feats:
                    feats[f] = 0.0
            rows.append([feats[k] for k in FEATURE_NAMES])
            answers.append(frozenset(rec["answers"]))
        return np.array(rows, dtype=np.float64), answers

    def _fit_one(self, hop: int, train_idx: list[int], memory: SequenceMemory,
                 local_map: dict[int, int] | None = None) -> PathRanker:
        X_rows, y_rows = [], []
        pools = self.pools[hop]
        for i in train_idx:
            item = pools[i]
            r = item["row"]
            emb = self.memory.by_hop[hop]["embs"][i]
            local = local_map[i] if local_map is not None else i
            X, answers = self._feature_matrix(
                hop, item["seqs"], emb, memory, item["llm_plan"],
                r["question"], r["entity"], exclude_idx=local,
            )
            gold = frozenset(r["answers"])
            # Task-level correctness: every gold answer is retrieved by the executed path.
            # (Exact set equality is reported separately as EM; it is capped by entity-name
            # collisions in the MetaQA KB.)
            y = np.array([1 if (a and gold <= a) else 0 for a in answers])
            if y.sum() == 0:
                # always include the gold sequence as a positive anchor
                continue
            X_rows.append(X)
            y_rows.append(y)
        if not X_rows:
            return PathRanker().fit(np.zeros((1, len(FEATURE_NAMES))), np.array([0]))
        return PathRanker(C=1.0).fit(np.vstack(X_rows), np.concatenate(y_rows))

    def fit(self):
        self._make_pools()
        for hop in [1, 2, 3]:
            n = len(self.pools[hop])
            idx = list(range(n))
            # ---- cross-fitted top-1 confidence for calibration
            k_folds = 5
            folds = [idx[f::k_folds] for f in range(k_folds)]
            oof_p, oof_y = [], []
            for f in range(k_folds):
                test_idx = folds[f]
                train_idx = [i for i in idx if i not in test_idx]
                sub = self.memory.subset(train_idx)
                local_map = {orig: j for j, orig in enumerate(train_idx)}
                ranker = self._fit_one(hop, train_idx, sub, local_map)
                for i in test_idx:
                    item = self.pools[hop][i]
                    r = item["row"]
                    emb = self.memory.by_hop[hop]["embs"][i]
                    X, answers = self._feature_matrix(
                        hop, item["seqs"], emb, sub, item["llm_plan"],
                        r["question"], r["entity"], exclude_idx=None,
                    )
                    probs = ranker.predict_proba(X)
                    j = int(np.argmax(probs))
                    gold = frozenset(r["answers"])
                    oof_p.append(float(probs[j]))
                    oof_y.append(1 if (answers[j] and gold <= answers[j]) else 0)
            cal = ConfidenceCalibrator().fit(np.array(oof_p), np.array(oof_y))
            self.calibrators[hop] = cal
            self.calibration_info[hop] = {
                "oof_accuracy": round(float(np.mean(oof_y)), 4),
                "oof_raw_mean_conf": round(float(np.mean(oof_p)), 4),
                "platt_a": round(cal.a, 4), "platt_b": round(cal.b, 4),
            }
            # ---- final ranker on all K examples
            self.rankers[hop] = self._fit_one(hop, idx, self.memory)
        self.default_answers: dict[int, str] = {}

    @staticmethod
    def _heuristic_probs(X: np.ndarray) -> np.ndarray:
        """Fixed hand-tuned score used for the 'without feature calibration' ablation."""
        idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
        emb = np.clip((X[:, idx["emb"]] + 1.0) / 2.0, 0, 1)
        lex = X[:, idx["lex"]]
        llm = np.maximum(X[:, idx["llm_exact"]], X[:, idx["llm_prefix"]])
        ret = np.clip(X[:, idx["ret_contrast"]] + 0.5, 0, 1)
        h = 0.22 * emb + 0.13 * lex + 0.20 * llm + 0.15 * ret + 0.15 * X[:, idx["type_match"]] + 0.08 * X[:, idx["nonempty"]] + 0.07 * X[:, idx["type_purity"]]
        z = (h - h.max()) / 0.12
        e = np.exp(z)
        return e / e.sum()

    # ------------------------------------------------------------------ query
    def _detect_hop(self, question: str) -> tuple[int, list[str] | None]:
        if hasattr(self.guide, "plan_auto"):
            res = self.guide.plan_auto(question)
            if res and 1 <= len(res.get("relations", [])) <= 3:
                return len(res["relations"]), res["relations"]
        return 2, None

    def query(self, question: str, hop: int | str | None = None, method: str = "hybrid",
              use_llm: bool | None = None, entity_hint: str | None = None,
              use_calibration: bool = True, return_trace: bool = True,
              scoring: str = "ranker") -> dict:
        t0 = time.time()
        use_llm_flag = self.use_llm if use_llm is None else use_llm
        timings = {}
        entity = self.kb.link(question, entity_hint)
        llm_plan = None
        if hop in (None, "auto"):
            hop_int, llm_plan = self._detect_hop(question)
            hop = hop_int
        hop = int(hop)
        if entity is None:
            return {
                "question": question, "entity": None, "hop": hop, "method": method,
                "error": "无法在知识图谱中链接到主题实体", "answers": [], "abstained": True,
                "confidence": 0.0, "timing_ms": {"total": round((time.time() - t0) * 1000, 1)},
            }
        t1 = time.time()
        q_emb = self.client.embed([question], model=self.embed_model)[0]
        timings["embed_ms"] = round((time.time() - t1) * 1000, 1)

        t2 = time.time()
        if use_llm_flag and llm_plan is None:
            llm_plan = self._plan_for(question, hop)
        timings["llm_ms"] = round((time.time() - t2) * 1000, 1)

        t3 = time.time()
        ctx = SearchContext(self.extractor, question, entity, hop, q_emb,
                            memory=self.memory if self.use_retrieval else None,
                            llm_plan=llm_plan if use_llm_flag else None, seed=hop,
                            use_structure=self.use_structure, use_lexical=self.use_lexical)
        modules = {}
        source_map = {}
        if method == "hybrid" or "+" in method:
            tokens = {"astar", "mcts", "ga"} if method == "hybrid" else set(method.split("+"))
            res = hybrid_pool(
                ctx, **self.budgets, seed=hop,
                use_astar="astar" in tokens, use_mcts="mcts" in tokens, use_ga="ga" in tokens,
            )
            cands = [tuple(c) for c in res["candidates"]]
            modules = res["modules"]
            source_map = res["source_map"]
            stats = {"total_unique": res["total_unique"]}
            if "astar" in tokens:
                stats["astar"] = res["modules"]["astar"]["stats"]
            if "mcts" in tokens:
                stats["mcts"] = res["modules"]["mcts"]["stats"]
            if "ga" in tokens:
                stats["ga"] = res["modules"]["ga"]["stats"]
            stats["sources"] = {label: len(seqs) for label, seqs in res["source_map"].items()}
            search_stats = stats
        elif method == "astar":
            res = search_astar(ctx, budget=self.budgets["astar_budget"])
            cands = [tuple(c) for c in res["candidates"]]
            modules = {"astar": {"stats": res["stats"], "trace": res["trace"]}}
            search_stats = res["stats"]
        elif method == "mcts":
            res = search_mcts(ctx, iterations=self.budgets["mcts_iters"], seed=hop)
            cands = [tuple(c) for c in res["candidates"]]
            modules = {"mcts": {"stats": res["stats"], "tree": res["tree"]}}
            search_stats = res["stats"]
        elif method == "ga":
            res = search_ga(ctx, population=self.budgets["ga_pop"], generations=self.budgets["ga_gens"], seed=hop)
            cands = [tuple(c) for c in res["candidates"]]
            modules = {"ga": {"stats": res["stats"], "history": res["history"], "elite": res["elite"]}}
            search_stats = res["stats"]
        elif method == "beam":
            res = search_beam(ctx, width=4)
            cands = [tuple(c) for c in res["candidates"]]
            search_stats = res["stats"]
        elif method == "exhaustive":
            cands = [tuple(c) for c in exhaustive_sequences(hop)]
            search_stats = {"terminal_evaluations": len(cands)}
        else:
            raise ValueError(f"unknown method {method}")
        timings["search_ms"] = round((time.time() - t3) * 1000, 1)

        t4 = time.time()
        X, answers = self._feature_matrix(hop, cands, q_emb, self.memory,
                                          llm_plan if use_llm_flag else None,
                                          question, entity, exclude_idx=None)
        ranker = self.rankers.get(hop)
        if scoring == "heuristic":
            probs = self._heuristic_probs(X)
        elif ranker is not None:
            probs = ranker.predict_proba(X)
        else:
            probs = np.zeros(len(cands))
        timings["score_ms"] = round((time.time() - t4) * 1000, 1)
        if len(cands) == 0:
            return {
                "question": question, "entity": entity, "hop": hop, "method": method,
                "error": "未能在预算内生成候选路径", "answers": [], "abstained": True,
                "confidence": 0.0, "timing_ms": {**timings, "total": round((time.time() - t0) * 1000, 1)},
            }
        order = list(np.argsort(-probs))
        top = order[0]
        raw_conf = float(probs[top])
        cal = self.calibrators.get(hop)
        apply_cal = use_calibration and scoring != "heuristic"
        conf = float(cal.transform(np.array([raw_conf]))[0]) if (cal and apply_cal) else raw_conf
        abstained = bool(apply_cal and conf < self.threshold)
        pred_seq = list(cands[top])
        pred_answers = sorted(answers[top])

        # candidate table
        cand_rows = []
        rev = {}
        if method == "hybrid":
            for label, seqs in source_map.items():
                for s in seqs:
                    rev[tuple(s)] = label.split("+")
        for j in order[:12]:
            seq = cands[j]
            rec = self.extractor.extract(question, entity, hop, seq, query_emb=q_emb,
                                         memory=self.memory, llm_plan=llm_plan if use_llm_flag else None)
            f = rec["features"]
            cand_rows.append({
                "seq": list(seq), "prob": round(float(probs[j]), 4),
                "answers_count": len(answers[j]),
                "answers_preview": sorted(answers[j])[:4],
                "scores": {k: round(float(f[k]), 3) for k in FEATURE_NAMES},
                "source": rev.get(tuple(seq), [method]),
            })
        graph = self._build_graph(entity, pred_seq, pred_answers)
        result = {
            "question": question, "entity": entity, "hop": hop, "method": method,
            "llm_used": bool(use_llm_flag and llm_plan),
            "llm_plan": list(llm_plan) if llm_plan else None,
            "pred_seq": pred_seq, "answers": pred_answers,
            "answer_type": self.kb.primary_type(pred_answers[0]) if pred_answers else None,
            "confidence_raw": round(raw_conf, 4), "confidence": round(conf, 4),
            "abstained": abstained,
            "threshold": self.threshold,
            "candidates": cand_rows,
            "search": {"stats": search_stats, "modules": modules if return_trace else {}},
            "graph": graph,
            "timing_ms": {**timings, "total": round((time.time() - t0) * 1000, 1)},
        }
        return result

    # ------------------------------------------------------------------ graph
    def _build_graph(self, entity: str, seq: list[str], answers: list[str]) -> dict:
        layers = [{entity}]
        for rel in seq:
            nxt = set()
            for e in layers[-1]:
                nxt.update(self.kb.adj.get(e, {}).get(rel, ()))
            layers.append(nxt)
        if not layers[-1]:
            return {"nodes": [], "edges": []}
        # take up to 10 answers, trace one supporting path per answer
        chosen_answers = answers[:10]
        nodes: dict[str, dict] = {}
        edges: list[dict] = []

        def add_node(name, layer, is_answer=False):
            if name not in nodes:
                nodes[name] = {"id": name, "label": name, "layer": layer,
                               "type": self.kb.primary_type(name), "answer": is_answer}
            elif is_answer:
                nodes[name]["answer"] = True

        add_node(entity, 0)
        frontier = [entity]
        for depth, rel in enumerate(seq, start=1):
            # keep intermediates that can reach a chosen answer (backward reachability)
            reach = set(chosen_answers)
            for back_rel in reversed(seq[depth:]):
                prev = set()
                for e in reach:
                    prev.update(self.kb.adj.get(e, {}).get(back_rel, ()))
                reach = prev
            targets = [e for e in sorted(reach) if e in layers[depth]][:10]
            new_frontier = []
            for t in targets:
                parent = None
                for p in frontier:
                    if t in self.kb.adj.get(p, {}).get(rel, ()):
                        parent = p
                        break
                if parent is None:
                    continue
                add_node(t, depth, is_answer=(depth == len(seq)))
                edges.append({"source": parent, "target": t, "relation": rel, "layer": depth})
                new_frontier.append(t)
            frontier = new_frontier[:12]
            if not frontier:
                break
        if not any(n["answer"] for n in nodes.values()):
            for a in chosen_answers:
                add_node(a, len(seq), is_answer=True)
        return {"nodes": list(nodes.values()), "edges": edges}

    # ------------------------------------------------------- evaluation helper
    def evaluate_one(self, row: dict, method: str = "hybrid", **kw) -> dict:
        r = self.query(row["question"], hop=row["hop"], method=method, entity_hint=row["entity"], **kw)
        gold = set(row["answers"])
        pred = set(r.get("answers", [])) if not r.get("abstained") else set()
        exact = 1 if (pred and pred == gold) else 0
        full_recall = 1 if (pred and gold <= pred) else 0
        tp = len(pred & gold)
        prec = tp / len(pred) if pred else 0.0
        rec = tp / len(gold) if gold else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        path_ok = 1 if list(r.get("pred_seq", [])) == list(row["gold_seq"]) else 0
        return {
            "id": row.get("id"), "split": row.get("split"), "hop": row["hop"],
            "exact": exact, "full_recall": full_recall, "f1": f1, "path_ok": path_ok,
            "abstained": 1 if r.get("abstained") else 0,
            "confidence": r.get("confidence", 0.0), "confidence_raw": r.get("confidence_raw", 0.0),
            "pred_seq": r.get("pred_seq"), "gold_seq": row["gold_seq"],
            "pred": sorted(pred), "gold": sorted(gold),
            "timing_ms": r.get("timing_ms", {}).get("total", 0.0),
            "candidates_evaluated": _candidate_count(r),
            "error": r.get("error"),
        }
