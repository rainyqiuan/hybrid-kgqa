"""Build the fixed evaluation subsets used in the paper.

Usage:
    python scripts/prepare_data.py --raw /path/to/metaqa/dataset_raw_KG

The raw folder is the standard MetaQA layout (kb.txt, 1-hop/..., 2-hop/..., 3-hop/...).
Generated files are committed to data/eval so experiments are reproducible without
downloading the 130 MB original archive.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

QTYPE_TO_SEQ = {
    ("movie", "actor"): "starred_actors",
    ("actor", "movie"): "starred_actors",
    ("movie", "director"): "directed_by",
    ("director", "movie"): "directed_by",
    ("movie", "writer"): "written_by",
    ("writer", "movie"): "written_by",
    ("movie", "genre"): "has_genre",
    ("movie", "language"): "in_language",
    ("movie", "year"): "release_year",
    ("movie", "tags"): "has_tags",
    ("tag", "movie"): "has_tags",
    ("movie", "imdbrating"): "has_imdb_rating",
    ("movie", "imdbvotes"): "has_imdb_votes",
}


def qtype_to_seq(qtype: str) -> list[str]:
    parts = qtype.strip().split("_to_")
    return [QTYPE_TO_SEQ[(a, b)] for a, b in zip(parts, parts[1:])]


def parse_question(raw: str) -> tuple[str, str]:
    """Return (question, topic_entity) from a MetaQA line such as '... [Entity] ...'."""
    if "[" in raw and "]" in raw:
        entity = raw[raw.find("[") + 1: raw.find("]")]
    else:
        entity = ""
    return raw, entity


def load_qa(path: Path, qtype_path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    qtypes = qtype_path.read_text(encoding="utf-8").splitlines()
    rows = []
    for line, qt in zip(lines, qtypes):
        question, answers = line.split("\t")
        q, entity = parse_question(question)
        rows.append(
            {
                "question": q,
                "entity": entity,
                "answers": answers.split("|"),
                "qtype": qt.strip(),
                "gold_seq": qtype_to_seq(qt),
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", default=Path(__file__).resolve().parents[1] / "data" / "eval")
    ap.add_argument("--per-hop", type=int, default=100)
    ap.add_argument("--memory", type=int, default=128)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    test_rows = []
    for split in ["vanilla", "ntm"]:
        for hop in [1, 2, 3]:
            rows = load_qa(
                args.raw / f"{hop}-hop/{split}/qa_test.txt",
                args.raw / f"{hop}-hop/qa_test_qtype.txt",
            )
            rng = random.Random(1)  # fixed seed shared across splits
            idx = rng.sample(range(len(rows)), args.per_hop)
            for j, i in enumerate(idx):
                r = rows[i]
                r.update({"id": f"{split}-{hop}hop-{j:03d}", "split": split, "hop": hop})
                test_rows.append(r)

    mem_rows = []
    for hop in [1, 2, 3]:
        rows = load_qa(
            args.raw / f"{hop}-hop/vanilla/qa_train.txt",
            args.raw / f"{hop}-hop/qa_train_qtype.txt",
        )
        rng = random.Random(42)
        idx = rng.sample(range(len(rows)), args.memory)
        for j, i in enumerate(idx):
            r = rows[i]
            r.update({"id": f"mem-{hop}hop-{j:03d}", "split": "train", "hop": hop})
            mem_rows.append(r)

    with (args.out / "test.jsonl").open("w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out / "memory.jsonl").open("w", encoding="utf-8") as f:
        for r in mem_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(test_rows)} test rows and {len(mem_rows)} memory rows to {args.out}")


if __name__ == "__main__":
    main()
