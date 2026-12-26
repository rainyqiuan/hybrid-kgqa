"""Evaluation helpers for HybridPath-KGQA."""
from __future__ import annotations

import itertools
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES
from .pipeline import HybridQASystem
from .ranker import brier_score, expected_calibration_error
from .search import SearchContext, exhaustive_sequences, search_astar, search_mcts, search_ga, search_beam


def aggregate(records: list[dict], **extra) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    exact = np.array([r["exact"] for r in records], dtype=float)
    full = np.array([r.get("full_recall", r["exact"]) for r in records], dtype=float)
    f1 = np.array([r["f1"] for r in records], dtype=float)
    path = np.array([r["path_ok"] for r in records], dtype=float)
    abst = np.array([r["abstained"] for r in records], dtype=float)
    conf = np.array([r["confidence"] for r in records], dtype=float)
    answered = abst == 0
    sel_acc = float(full[answered].mean()) if answered.any() else None
    cands = [r["candidates_evaluated"] for r in records if r.get("candidates_evaluated") is not None]
    lats = [r["timing_ms"] for r in records if r.get("timing_ms") is not None]
    out = {
        "n": n,
        "full_recall": round(float(full.mean()), 4),
        "em": round(float(exact.mean()), 4),
        "f1": round(float(f1.mean()), 4),
        "path_acc": round(float(path.mean()), 4),
        "coverage": round(float(answered.mean()), 4),
        "selective_acc": round(sel_acc, 4) if sel_acc is not None else None,
        "avg_conf": round(float(conf.mean()), 4),
        "ece": round(expected_calibration_error(conf, full), 4),
        "brier": round(brier_score(conf, full), 4),
        "avg_candidates": round(float(np.mean(cands)), 1) if cands else None,
        "avg_latency_ms": round(float(np.mean(lats)), 2) if lats else None,
    }
    out.update(extra)
    return out


def evaluate(system: HybridQASystem, rows: list[dict], method: str = "hybrid", **kw) -> list[dict]:
    return [system.evaluate_one(r, method=method, **kw) for r in rows]


def run_reference_methods(system: HybridQASystem, rows: list[dict]) -> dict[str, list[dict]]:
    """Search-free / fixed-heuristic baselines that bypass the learned reranker."""
    out: dict[str, list[dict]] = {"embedding_exhaustive": [], "knn_contrast": [], "beam_prior": []}
    seq_cache = {h: [tuple(s) for s in exhaustive_sequences(h)] for h in [1, 2, 3]}
    for r in rows:
        hop = r["hop"]
        q, ent, gold = r["question"], r["entity"], set(r["answers"])
        t_embed = time.perf_counter()
        emb = system.client.embed([q])[0]
        embed_ms = (time.perf_counter() - t_embed) * 1000
        ctx = SearchContext(system.extractor, q, ent, hop, emb, memory=system.memory, llm_plan=None)
        # 1) pure embedding similarity over all sequences
        t0 = time.perf_counter()
        seqs = seq_cache[hop]
        embs = np.stack([system.extractor.semantic_score(emb, s) for s in seqs])
        j = int(np.argmax(embs))
        answers = system.kb.execute(ent, seqs[j])
        t_ms = embed_ms + (time.perf_counter() - t0) * 1000
        out["embedding_exhaustive"].append(_rec(r, seqs[j], answers, gold, hop, timing_ms=t_ms))
        # 2) contrastive retrieval only
        t0 = time.perf_counter()
        scores = []
        for s in seqs:
            rc, rn = system.memory.retrieve(hop, emb, s)
            scores.append(rc + 0.05 * rn)
        j = int(np.argmax(scores))
        answers = system.kb.execute(ent, seqs[j])
        t_ms = embed_ms + (time.perf_counter() - t0) * 1000
        out["knn_contrast"].append(_rec(r, seqs[j], answers, gold, hop, timing_ms=t_ms))
        # 3) classic beam search (width 4) ranked by the additive prior only
        t0 = time.perf_counter()
        beam = search_beam(ctx, width=4)
        best = max(beam["candidates"], key=lambda s: ctx.prefix_score(s))
        answers = system.kb.execute(ent, tuple(best))
        t_ms = embed_ms + (time.perf_counter() - t0) * 1000
        out["beam_prior"].append(_rec(r, tuple(best), answers, gold, hop,
                                      cands=len(beam["candidates"]), timing_ms=t_ms))
    return out


def _rec(r, seq, answers, gold, hop, cands: int = 1, timing_ms: float = 0.0) -> dict:
    answers = set(answers)
    exact = 1 if (answers and answers == gold) else 0
    full_recall = 1 if (answers and gold <= answers) else 0
    tp = len(answers & gold)
    prec = tp / len(answers) if answers else 0.0
    rec = tp / len(gold) if gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "id": r.get("id"), "split": r.get("split"), "hop": hop, "exact": exact,
        "full_recall": full_recall, "f1": f1,
        "path_ok": 1 if tuple(seq) == tuple(r["gold_seq"]) else 0,
        "abstained": 0, "confidence": exact, "confidence_raw": exact,
        "timing_ms": round(float(timing_ms), 3), "candidates_evaluated": cands,
    }


def group_metrics(records: list[dict]) -> dict:
    """Return nested results[split][hop] = metrics."""
    out = {}
    for split in ["vanilla", "ntm"]:
        out[split] = {}
        for hop in [1, 2, 3]:
            recs = [r for r in records if r["split"] == split and r["hop"] == hop]
            out[split][str(hop)] = aggregate(recs)
        recs = [r for r in records if r["split"] == split]
        out[split]["all"] = aggregate(recs)
    out["all"] = aggregate(records)
    return out


def pool_recall_eval(system: HybridQASystem, rows: list[dict], astar_budget: int,
                     mcts_iters: int, ga_pop: int, ga_gens: int) -> dict:
    recall, cands_n = 0, []
    for r in rows:
        hop = r["hop"]
        q, ent, gold = r["question"], r["entity"], set(r["answers"])
        emb = system.client.embed([q])[0]
        plan = system._plan_for(q, hop) if system.use_llm else None
        ctx = SearchContext(system.extractor, q, ent, hop, emb, memory=system.memory,
                            llm_plan=plan, seed=hop)
        pool = []
        if astar_budget:
            pool += [tuple(x) for x in search_astar(ctx, budget=astar_budget)["candidates"]]
        if mcts_iters:
            pool += [tuple(x) for x in search_mcts(ctx, iterations=mcts_iters, seed=hop)["candidates"]]
        if ga_pop and ga_gens:
            pool += [tuple(x) for x in search_ga(ctx, population=ga_pop, generations=ga_gens, seed=hop + 1)["candidates"]]
        uniq = list(dict.fromkeys(pool))
        cands_n.append(len(uniq))
        for s in uniq:
            a = set(system.kb.execute(ent, s))
            if a and gold <= a:
                recall += 1
                break
    return {"n": len(rows), "pool_recall": round(recall / max(len(rows), 1), 4),
            "avg_unique_candidates": round(float(np.mean(cands_n)), 1)}
