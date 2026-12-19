"""Pre-compute Qwen3-8B relation plans for the memory pool and test subset.

Results are appended to data/llm_cache/plans.jsonl (one JSON row per call) so
the run is resumable and the experiments are reproducible without a GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.llm_guidance import LLMGuide  # noqa: E402
from kgqa.ollama_client import CHAT_MODEL, OllamaClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", type=int, default=64, help="memory examples per hop to plan")
    ap.add_argument("--limit", type=int, default=0, help="optional limit for debugging")
    args = ap.parse_args()

    eval_dir = ROOT / "data" / "eval"
    client = OllamaClient(cache_path=ROOT / "data" / "embed_cache_qwen3-embedding.npz")
    guide = LLMGuide(client, model=CHAT_MODEL, cache_path=ROOT / "data" / "llm_cache" / "plans.jsonl")

    jobs = []
    mem = [json.loads(l) for l in (eval_dir / "memory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for hop in [1, 2, 3]:
        for r in [x for x in mem if x["hop"] == hop][: args.memory]:
            jobs.append((r["question"], hop, "memory"))
    test = [json.loads(l) for l in (eval_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in test:
        jobs.append((r["question"], r["hop"], "test"))
    if args.limit:
        jobs = jobs[: args.limit]

    t0 = time.time()
    done = valid = 0
    for q, hop, tag in jobs:
        row = guide.plan(q, hop)
        done += 1
        valid += int(bool(row.get("valid")))
        if done % 20 == 0:
            el = time.time() - t0
            print(f"[{done}/{len(jobs)}] valid={valid}/{done} avg={el/done:.2f}s eta={(len(jobs)-done)*el/done/60:.1f}min", flush=True)
    print(f"finished: {done} calls, valid {valid} ({valid/max(done,1):.1%}), {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
