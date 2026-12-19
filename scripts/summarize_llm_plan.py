"""Summarize LLM relation-plan cache (data/llm_cache/plans.jsonl) to results/llm_plan_stats.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cache = ROOT / "data" / "llm_cache" / "plans.jsonl"
rows = [json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()]
# keep the last record per question
last = {}
for r in rows:
    last[r["question"]] = r
uniq = list(last.values())
by_hop = {}
for h in [1, 2, 3]:
    sub = [r for r in uniq if r.get("hop") == h]
    lat = [r.get("latency_ms", 0) for r in sub]
    by_hop[str(h)] = {
        "n": len(sub),
        "valid": sum(1 for r in sub if r.get("valid")),
        "valid_rate": round(sum(1 for r in sub if r.get("valid")) / max(len(sub), 1), 4),
        "avg_latency_ms": round(sum(lat) / max(len(lat), 1), 1),
    }
total = {
    "n": len(uniq),
    "valid": sum(1 for r in uniq if r.get("valid")),
    "valid_rate": round(sum(1 for r in uniq if r.get("valid")) / max(len(uniq), 1), 4),
    "avg_latency_ms": round(sum(r.get("latency_ms", 0) for r in uniq) / max(len(uniq), 1), 1),
    "model": uniq[0].get("model") if uniq else "/",
}
out = {"summary": total, "per_hop": by_hop}
(ROOT / "results" / "llm_plan_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
