"""Lightweight sanity tests: python tests/test_core.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.features import expected_answer_types, lexical_cues  # noqa: E402
from kgqa.kb import KnowledgeGraph  # noqa: E402
from kgqa.search import SearchContext, exhaustive_sequences, search_astar, search_ga  # noqa: E402


def test_kb_and_types():
    kb = KnowledgeGraph(ROOT / "data" / "metaqa" / "kb.txt")
    s = kb.stats()
    assert s["triples"] == 134741 and s["entities"] == 43234 and s["relations"] == 9, s
    # undirected traversal: person -> movies via starred_actors
    ans = kb.execute("John Krasinski", ["starred_actors"])
    assert "Away We Go" in ans and len(ans) > 5, len(ans)
    assert kb.primary_type("Kismet") == "movie"
    assert kb.primary_type("John Krasinski") == "person"
    # 2-hop
    movies = kb.execute("John Krasinski", ["starred_actors", "directed_by"])
    assert movies and all(kb.primary_type(x) == "person" for x in movies)


def test_cues_and_types():
    assert expected_answer_types("what are the languages spoken in the movie") == {"language"}
    assert expected_answer_types("who directed [Some Movie]") == {"person"}
    assert expected_answer_types("when was [Some Movie] released") == {"year"}
    cues = lexical_cues("who directed the movie [X]", "X")
    assert cues["directed_by"] == 1.0 and cues["has_genre"] == 0.0


def test_search_paths():
    kb = KnowledgeGraph(ROOT / "data" / "metaqa" / "kb.txt")
    assert len(exhaustive_sequences(3)) == 729
    from kgqa.llm_guidance import LLMGuide
    guide = LLMGuide(None, cache_path=ROOT / "data" / "llm_cache" / "plans.jsonl")
    plan = guide.get_cached("who directed the film [Kismet]", 1)
    assert plan is None or len(plan) == 1
    from kgqa.features import FeatureExtractor
    fe = FeatureExtractor(kb, ROOT / "data" / "relation_prototypes.json")
    ctx = SearchContext(fe, "who stars in [The Insider]", "The Insider", 1, None, llm_plan=["starred_actors"])
    a = search_astar(ctx, budget=4)
    assert ["starred_actors"] in a["candidates"]
    g = search_ga(ctx, population=6, generations=2, seed=0)
    assert len(g["candidates"]) >= 1
    assert g["history"] and g["stats"]["evaluated_sequences"] <= 6 * 3


if __name__ == "__main__":
    test_kb_and_types()
    test_cues_and_types()
    test_search_paths()
    print("all tests passed")
