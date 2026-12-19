"""Pure-LLM (Qwen3-8B, no KG) direct answering baseline and hallucination analysis.

For each question we check whether predicted answers are grounded in the KG:
  * hallucinated entity: predicted string never appears as an entity in kb.txt
  * unsupported entity : appears in the KG but is not reachable from the topic
                         entity within the question's hop count
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.kb import KnowledgeGraph  # noqa: E402
from kgqa.llm_guidance import REL_DESC  # noqa: E402
from kgqa.ollama_client import CHAT_MODEL, OllamaClient  # noqa: E402
from kgqa.search import exhaustive_sequences  # noqa: E402

PROMPT = """You are a movie knowledge expert. Answer the question with the exact entity names only.
If there are several answers, list all of them. Return JSON only: {{"answers": ["...", ...]}}.
Question: {question}"""


def _fetch(q: str, client, model: str):
    raw = client.chat(PROMPT.format(question=q), model=model, num_predict=80)
    try:
        pred = json.loads(raw).get("answers", [])
    except Exception:
        pred = []
    pred = [str(x).strip() for x in pred if str(x).strip()][:30]
    return {"question": q, "answers": pred, "raw": raw[:300]}


def main():
    import concurrent.futures as cf

    per_hop = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    rows = [json.loads(l) for l in (ROOT / "data" / "eval" / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["split"] == "ntm"]
    selected = []
    for hop in [1, 2, 3]:
        selected += [r for r in rows if r["hop"] == hop][:per_hop]
    kb = KnowledgeGraph(ROOT / "data" / "metaqa" / "kb.txt")
    client = OllamaClient(cache_path=ROOT / "data" / "embed_cache_qwen3-embedding.npz")
    cache_path = ROOT / "data" / "llm_cache" / "llm_baseline.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cache[row["question"]] = row
    missing = list(dict.fromkeys(r["question"] for r in selected if r["question"] not in cache))
    t0 = time.time()
    if missing:
        print(f"querying {len(missing)} missing questions with {workers} workers", flush=True)
        with cache_path.open("a", encoding="utf-8") as fh:
            with cf.ThreadPoolExecutor(max_workers=workers) as ex:
                for i, row in enumerate(ex.map(lambda q: _fetch(q, client, CHAT_MODEL), missing), start=1):
                    cache[row["question"]] = row
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    if i % 10 == 0 or i == len(missing):
                        print(f"fetched [{i}/{len(missing)}] {time.time() - t0:.1f}s", flush=True)

    seqs_by_hop = {h: [tuple(s) for s in exhaustive_sequences(h)] for h in [1, 2, 3]}
    out_rows = []
    for i, r in enumerate(selected):
        q = r["question"]
        row = cache[q]
        pred = set(row["answers"])
        gold = set(r["answers"])
        hit = len(pred & gold)
        exact = 1 if pred == gold else 0
        prec = hit / len(pred) if pred else 0.0
        rec = hit / len(gold) if gold else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        # grounding checks
        reachable = set()
        for s in seqs_by_hop[r["hop"]]:
            reachable.update(kb.execute(r["entity"], s))
        hallucinated = [a for a in pred if a not in kb.entities]
        unsupported = [a for a in pred if a in kb.entities and a not in reachable]
        out_rows.append({
            "id": r["id"], "hop": r["hop"], "exact": exact, "f1": f1,
            "n_pred": len(pred), "n_hallucinated": len(hallucinated),
            "n_unsupported": len(unsupported),
            "hallucinated_q": 1 if (hallucinated or unsupported) else 0,
            "empty": 1 if len(pred) == 0 else 0,
            "pred": sorted(pred), "gold": sorted(gold),
        })
        if (i + 1) % 10 == 0:
            print(f"[{i+1}/{len(selected)}] {time.time()-t0:.1f}s", flush=True)

    def agg(recs):
        n = len(recs)
        if not n:
            return {}
        tot_pred = sum(x["n_pred"] for x in recs)
        hall = sum(x["n_hallucinated"] for x in recs)
        unsup = sum(x["n_unsupported"] for x in recs)
        return {
            "n": n, "em": round(sum(x["exact"] for x in recs) / n, 4),
            "f1": round(sum(x["f1"] for x in recs) / n, 4),
            "hallucinated_answer_rate": round((hall + unsup) / max(tot_pred, 1), 4),
            "question_with_unsupported_rate": round(sum(x["hallucinated_q"] for x in recs) / n, 4),
            "empty_answer_rate": round(sum(x["empty"] for x in recs) / n, 4),
        }

    out = {"per_hop": {str(h): agg([x for x in out_rows if x["hop"] == h]) for h in [1, 2, 3]},
           "summary": agg(out_rows), "rows": out_rows}
    (ROOT / "results" / "llm_baseline.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["per_hop", "summary"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
