"""Parallel/resumable generation of LLM relation plans (same cache format as run_llm_plans.py)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.kb import RELATIONS  # noqa: E402
from kgqa.llm_guidance import LLMGuide, build_plan_prompt  # noqa: E402
from kgqa.ollama_client import CHAT_MODEL, OllamaClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--memory", type=int, default=64)
    args = ap.parse_args()

    eval_dir = ROOT / "data" / "eval"
    cache_path = ROOT / "data" / "llm_cache" / "plans.jsonl"
    rows = []
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    cache = {r["key"]: r for r in rows}
    valid = {k: r for k, r in cache.items() if r.get("valid")}
    print(f"cache rows={len(rows)} unique={len(cache)} valid={len(valid)}", flush=True)

    jobs = []
    mem = [json.loads(l) for l in (eval_dir / "memory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for hop in [1, 2, 3]:
        for r in [x for x in mem if x["hop"] == hop][: args.memory]:
            jobs.append((r["question"], hop))
    test = [json.loads(l) for l in (eval_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in test:
        jobs.append((r["question"], r["hop"]))
    # dedupe by key, skip valid cached
    todo = []
    seen = set()
    for q, hop in jobs:
        key = LLMGuide._key(q, hop, CHAT_MODEL)
        if key in seen:
            continue
        seen.add(key)
        if key in valid:
            continue
        todo.append((key, q, hop))
    print(f"total jobs={len(seen)} todo={len(todo)}", flush=True)

    client = OllamaClient()
    lock = threading.Lock()
    done = [0]
    valid_new = [0]
    t0 = time.time()

    def work(item):
        key, q, hop = item
        raw = client.chat(build_plan_prompt(q, hop), model=CHAT_MODEL, num_predict=48)
        try:
            parsed = json.loads(raw)
            seq = [s for s in parsed.get("relations", []) if s in RELATIONS]
        except Exception:
            seq = []
        return {
            "key": key, "question": q, "hop": hop, "model": CHAT_MODEL,
            "relations": seq, "valid": len(seq) == hop, "raw": raw[:300],
        }

    with cache_path.open("a", encoding="utf-8") as fh:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(work, it): it for it in todo}
            for fut in cf.as_completed(futs):
                it = futs[fut]
                try:
                    row = fut.result()
                except Exception as exc:
                    print("FAILED", it[0][:8], repr(exc)[:120], flush=True)
                    continue
                with lock:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    done[0] += 1
                    valid_new[0] += int(bool(row["valid"]))
                    if done[0] % 10 == 0 or done[0] == len(todo):
                        el = time.time() - t0
                        print(f"[{done[0]}/{len(todo)}] valid={valid_new[0]}/{done[0]} avg={el / done[0]:.2f}s "
                              f"eta={(len(todo) - done[0]) * el / done[0] / 60:.1f}min", flush=True)

    print(f"finished new={done[0]} valid={valid_new[0]}/{done[0]} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
