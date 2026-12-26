"""Run all experiments reported in the paper and dump JSON results.

Usage:
    python scripts/run_experiments.py --only main
    python scripts/run_experiments.py --only ablation
    python scripts/run_experiments.py --only fewshot
    python scripts/run_experiments.py --only budget
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.experiments import aggregate, evaluate, group_metrics, pool_recall_eval, run_reference_methods  # noqa: E402
from kgqa.pipeline import HybridQASystem  # noqa: E402
from kgqa.search import exhaustive_sequences  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def load_rows(name="test.jsonl"):
    return [json.loads(l) for l in (ROOT / "data" / "eval" / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def save(name: str, obj):
    (RESULTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {RESULTS / name}", flush=True)


def run_main():
    rows = load_rows()
    t0 = time.time()
    full = HybridQASystem(k_memory=64, use_llm=True, llm_mode="cache_only")
    print(f"built full system in {time.time()-t0:.1f}s", flush=True)
    out = {"methods": {}, "calibration_rows": []}

    refs = run_reference_methods(full, rows)
    for name, recs in refs.items():
        out["methods"][name] = group_metrics(recs)
        print(name, out["methods"][name]["all"], flush=True)

    for method in ["beam", "astar", "mcts", "ga", "exhaustive", "hybrid"]:
        t = time.time()
        recs = evaluate(full, rows, method=method)
        out["methods"][method] = group_metrics(recs)
        print(method, out["methods"][method]["all"], f"({time.time()-t:.1f}s)", flush=True)
        if method == "hybrid":
            out["calibration_rows"] = [
                {"split": r["split"], "hop": r["hop"], "full_recall": r["full_recall"], "exact": r["exact"],
                 "confidence": r["confidence"], "confidence_raw": r["confidence_raw"],
                 "abstained": r["abstained"], "candidates": r["candidates_evaluated"]}
                for r in recs
            ]
            (RESULTS / "hybrid_per_question.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in recs), encoding="utf-8"
            )
    out["calibration_info"] = {str(k): v for k, v in full.calibration_info.items()}
    out["weights"] = {str(h): full.rankers[h].weights for h in [1, 2, 3]}
    out["budgets"] = full.budgets
    out["threshold"] = full.threshold
    save("main_results.json", out)
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    (fig_dir / "_cal_rows.json").write_text(json.dumps(out["calibration_rows"], ensure_ascii=False), encoding="utf-8")


def _variant(rows, name, **kwargs):
    method = kwargs.pop("method", "hybrid")
    use_llm = kwargs.pop("use_llm", True)
    scoring = kwargs.pop("scoring", "ranker")
    use_calibration = kwargs.pop("use_calibration", True)
    sysm = HybridQASystem(k_memory=64, use_llm=use_llm, llm_mode="cache_only", **kwargs)
    recs = evaluate(sysm, rows, method=method, use_llm=use_llm, scoring=scoring, use_calibration=use_calibration)
    return group_metrics(recs)


def run_ablation():
    rows = load_rows()
    variants = {
        "full": dict(),
        "full_exhaustive_rerank": dict(method="exhaustive"),
        "w/o_A*": dict(method="mcts+ga"),
        "w/o_MCTS": dict(method="astar+ga"),
        "w/o_GA": dict(method="astar+mcts"),
        "only_A*": dict(method="astar"),
        "only_MCTS": dict(method="mcts"),
        "only_GA": dict(method="ga"),
        "w/o_LLM": dict(use_llm=False),
        "w/o_retrieval": dict(disabled_features=["ret_contrast", "ret_nearest"]),
        "w/o_structure": dict(disabled_features=["type_match", "type_purity", "nonempty", "log_size", "multi_answer"]),
        "w/o_lexical": dict(disabled_features=["lex"]),
        "w/o_feature_calibration": dict(scoring="heuristic"),
        "w/o_confidence_calibration": dict(use_calibration=False),
    }
    out = {}
    for name, kw in variants.items():
        t = time.time()
        out[name] = _variant(rows, name, **kw)
        print(name, out[name]["all"], f"({time.time()-t:.1f}s)", flush=True)
    save("ablation.json", out)


def _knn_only(sysm, rows) -> list[dict]:
    from kgqa.experiments import _rec
    recs = []
    for r in rows:
        hop = r["hop"]
        t0 = time.perf_counter()
        emb = sysm.client.embed([r["question"]])[0]
        seqs = [tuple(s) for s in exhaustive_sequences(hop)]
        scores = []
        for s in seqs:
            rc, rn = sysm.memory.retrieve(hop, emb, s)
            scores.append(rc + 0.05 * rn)
        best = seqs[int(np.argmax(scores))]
        answers = sysm.kb.execute(r["entity"], best)
        t_ms = (time.perf_counter() - t0) * 1000
        recs.append(_rec(r, best, answers, set(r["answers"]), hop, timing_ms=t_ms))
    return recs


def run_fewshot():
    rows = load_rows()
    out = {}
    for k in [8, 16, 32, 64]:
        sysm = HybridQASystem(k_memory=k, use_llm=True, llm_mode="cache_only")
        recs = evaluate(sysm, rows, method="hybrid")
        knn = _knn_only(sysm, rows)
        out[str(k)] = {
            "full": group_metrics(recs),
            "knn_contrast": group_metrics(knn),
            "calibration_info": {str(h): sysm.calibration_info[h] for h in [1, 2, 3]},
        }
        print("K", k, "full", out[str(k)]["full"]["all"]["full_recall"], "knn", out[str(k)]["knn_contrast"]["all"]["full_recall"], flush=True)
    save("fewshot.json", out)


def run_budget():
    rows = [r for r in load_rows() if r["split"] == "ntm"]
    sysm = HybridQASystem(k_memory=64, use_llm=True, llm_mode="cache_only")
    budgets = [4, 8, 16, 24, 48]
    out = {}
    for b in budgets:
        entry = {}
        entry["A*"] = pool_recall_eval(sysm, rows, astar_budget=b, mcts_iters=0, ga_pop=0, ga_gens=0)
        entry["MCTS"] = pool_recall_eval(sysm, rows, astar_budget=0, mcts_iters=b, ga_pop=0, ga_gens=0)
        ga_pop = min(12, max(4, b // 2))
        ga_gens = max(1, int(round(b / ga_pop)) - 1)
        entry["GA"] = pool_recall_eval(sysm, rows, astar_budget=0, mcts_iters=0, ga_pop=ga_pop, ga_gens=ga_gens)
        b3 = max(2, b // 3)
        entry["Hybrid"] = pool_recall_eval(sysm, rows, astar_budget=b3, mcts_iters=b3, ga_pop=min(8, max(4, b3 // 2)), ga_gens=1)
        out[str(b)] = entry
        print("budget", b, {k: (v["pool_recall"], v["avg_unique_candidates"]) for k, v in entry.items()}, flush=True)
    save("budget.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=["main", "ablation", "fewshot", "budget", "all"])
    args = ap.parse_args()
    if args.only in ("main", "all"):
        run_main()
    if args.only in ("ablation", "all"):
        run_ablation()
    if args.only in ("fewshot", "all"):
        run_fewshot()
    if args.only in ("budget", "all"):
        run_budget()


if __name__ == "__main__":
    main()
