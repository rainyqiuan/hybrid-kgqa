"""Hybrid path search over the relation-sequence hypothesis space.

Three complementary searchers share one semantic prior:

* A*   -- best-first search on the relation-prefix tree with an admissible
          heuristic for the additive semantic prior (sum of per-step maxima).
* MCTS -- PUCT tree search with prior-guided rollouts, rewarding structurally
          plausible terminal paths.
* GA   -- population-based evolutionary search over complete sequences using
          prior-guided initialisation, single-point crossover and mutation;
          it recombines fragments discovered by different trajectories.

Each searcher returns a candidate pool under a fixed evaluation budget.  The
union of the pools is passed to the calibrated reranker (ranker.py).
"""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .features import FeatureExtractor, SequenceMemory, expected_answer_types, lexical_cues
from .kb import RELATIONS


@dataclass
class SearchContext:
    extractor: FeatureExtractor
    question: str
    entity: str | None
    hop: int
    query_emb: np.ndarray | None
    memory: SequenceMemory | None = None
    llm_plan: Sequence[str] | None = None
    seed: int = 0
    use_structure: bool = True
    use_lexical: bool = True

    def __post_init__(self):
        self.cues = lexical_cues(self.question, self.entity)
        self.exp_types = expected_answer_types(self.question, self.entity)
        self._prefix_cache: dict[tuple[str, ...], tuple[frozenset, float]] = {}
        self._rel_vecs = {}
        for r in RELATIONS:
            try:
                self._rel_vecs[r] = self.extractor.seq_embedding((r,))
            except Exception:
                self._rel_vecs[r] = None
        self.q = None
        if self.query_emb is not None:
            q = self.query_emb.astype(np.float32)
            self.q = q / (np.linalg.norm(q) + 1e-9)

    # ------------------------------------------------------------ rating model
    def rel_similarity(self, rel: str) -> float:
        if self.q is None or self._rel_vecs.get(rel) is None:
            return 0.0
        return float(np.dot(self.q, self._rel_vecs[rel]))

    def step_score(self, rel: str, pos: int) -> float:
        """Per-step prior in roughly [-0.55, 1.0]."""
        sim = self.rel_similarity(rel)
        cue = self.cues.get(rel, 0.0) if self.use_lexical else 0.0
        plan = 1.0 if (self.llm_plan and pos < len(self.llm_plan) and self.llm_plan[pos] == rel) else 0.0
        return 0.55 * sim + 0.30 * cue + 0.15 * plan

    def prefix_score(self, prefix: Sequence[str]) -> float:
        return float(sum(self.step_score(r, i) for i, r in enumerate(prefix)))

    def optimistic_remaining(self, depth: int) -> float:
        return float(sum(max(self.step_score(r, i) for r in RELATIONS) for i in range(depth, self.hop)))

    def statement(self, seq: Sequence[str]):
        """Execute a complete sequence (cached); returns (answers, structural bonus)."""
        from .features import FeatureExtractor  # local import to avoid cycle in type checkers

        key = tuple(seq)
        if key in self._prefix_cache:
            return self._prefix_cache[key]
        rec = self.extractor.extract(
            self.question, self.entity, self.hop, key, query_emb=self.query_emb,
            memory=self.memory, llm_plan=self.llm_plan, cues=self.cues, exp_types=self.exp_types,
        )
        answers = frozenset(rec["answers"])
        f = rec["features"]
        bonus = 0.55 * f["type_match"] + 0.30 * f["nonempty"] + 0.15 * f["type_purity"]
        self._prefix_cache[key] = (answers, bonus)
        return answers, bonus

    def terminal_reward(self, seq: Sequence[str]) -> float:
        """Cheap [0,1] reward used by MCTS rollouts and GA fitness."""
        a = seq
        max_sum = sum(max(self.step_score(r, i) for r in RELATIONS) for i in range(self.hop))
        min_sum = sum(min(self.step_score(r, i) for r in RELATIONS) for i in range(self.hop))
        denom = max(max_sum - min_sum, 1e-6)
        prior_norm = float(np.clip((self.prefix_score(a) - min_sum) / denom, 0.0, 1.0))
        answers, bonus = self.statement(a)
        ret = 0.0
        if self.memory is not None and self.query_emb is not None:
            rc, _ = self.memory.retrieve(self.hop, self.query_emb, tuple(a))
            ret = float(np.clip((rc + 0.5), 0.0, 1.0))
        if not self.use_structure:
            bonus = 0.0
        return 0.45 * prior_norm + 0.20 * ret + 0.35 * bonus

    def prior_probs(self, pos: int, temperature: float = 0.35) -> dict[str, float]:
        scores = np.array([self.step_score(r, pos) / temperature for r in RELATIONS], dtype=np.float64)
        scores -= scores.max()
        p = np.exp(scores)
        p /= p.sum()
        return {r: float(pi) for r, pi in zip(RELATIONS, p)}

    def sample_step(self, pos: int, rng: random.Random, temperature: float = 0.35) -> str:
        probs = self.prior_probs(pos, temperature)
        u = rng.random()
        acc = 0.0
        for r, p in probs.items():
            acc += p
            if u <= acc:
                return r
        return RELATIONS[-1]


# --------------------------------------------------------------------- A*
def search_astar(ctx: SearchContext, budget: int = 16, top_show: int = 12) -> dict:
    import heapq

    counter = 0
    root = ()
    heap = [(ctx.prefix_score(root) + ctx.optimistic_remaining(0), counter, root)]
    terminals: list[tuple[str, ...]] = []
    expanded = 0
    trace = []
    seen: set[tuple[str, ...]] = set()
    while heap and len(terminals) < budget:
        neg_f, _, prefix = heapq.heappop(heap)
        if prefix in seen:
            continue
        seen.add(prefix)
        expanded += 1
        if len(trace) < top_show:
            trace.append({"prefix": list(prefix), "score": round(-neg_f, 4), "depth": len(prefix)})
        if len(prefix) == ctx.hop:
            terminals.append(prefix)
            continue
        for r in RELATIONS:
            child = prefix + (r,)
            if child in seen:
                continue
            g = ctx.prefix_score(child)
            f = g + ctx.optimistic_remaining(len(child))
            counter += 1
            heapq.heappush(heap, (-f, counter, child))
    return {
        "candidates": [list(s) for s in terminals],
        "stats": {"expanded_nodes": expanded, "terminal_evaluations": len(terminals)},
        "trace": trace,
    }


# --------------------------------------------------------------------- MCTS
@dataclass
class MCTSNode:
    prefix: tuple[str, ...]
    prior: float
    parent: "MCTSNode | None" = None
    children: dict[str, "MCTSNode"] = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


def search_mcts(ctx: SearchContext, iterations: int = 28, c_puct: float = 1.4,
                seed: int = 0, top_show: int = 15) -> dict:
    rng = random.Random(seed)
    root = MCTSNode(prefix=(), prior=1.0)
    leaf_visits: dict[tuple[str, ...], list[float]] = {}

    def select(node: MCTSNode, depth: int) -> MCTSNode:
        while depth < ctx.hop and len(node.children) == len(RELATIONS):
            best, best_score = None, -1e18
            for r, ch in node.children.items():
                score = ch.q + c_puct * ch.prior * math.sqrt(node.visits) / (1 + ch.visits)
                if score > best_score:
                    best, best_score = ch, score
            node = best
            depth += 1
        return node

    for _ in range(iterations):
        node = select(root, 0)
        depth = len(node.prefix)
        # expansion: pick the highest-prior unexpanded child
        if depth < ctx.hop:
            probs = ctx.prior_probs(depth)
            unexpanded = [r for r in RELATIONS if r not in node.children]
            r = max(unexpanded, key=lambda x: probs[x])
            child = MCTSNode(prefix=node.prefix + (r,), prior=probs[r], parent=node)
            node.children[r] = child
            node = child
            depth += 1
        # simulation (rollout) to the horizon
        seq = list(node.prefix)
        while len(seq) < ctx.hop:
            seq.append(ctx.sample_step(len(seq), rng))
        reward = ctx.terminal_reward(seq)
        # keep both the rollout leaf and the expanded node's completion in the pool later
        leaf = tuple(seq)
        leaf_visits.setdefault(leaf, []).append(reward)
        cur = node
        while cur is not None:
            cur.visits += 1
            cur.value_sum += reward
            cur = cur.parent

    # rank leaves: visited expansion leaves first, then rollout leaves by mean reward
    leaves = {}
    node_count = 0
    stack = [root]
    while stack:
        nd = stack.pop()
        node_count += 1
        if len(nd.prefix) == ctx.hop:
            leaves[nd.prefix] = nd.visits + 0.001
        stack.extend(nd.children.values())
    for seq, vals in leaf_visits.items():
        v = float(np.mean(vals))
        leaves[seq] = leaves.get(seq, 0.0) + v
    ranked = sorted(leaves.items(), key=lambda kv: -kv[1])
    tree_rows = []

    def collect(nd: MCTSNode):
        tree_rows.append({
            "prefix": list(nd.prefix), "visits": nd.visits,
            "value": round(nd.q, 4), "prior": round(nd.prior, 4),
        })
        for ch in nd.children.values():
            collect(ch)

    collect(root)
    tree_rows = sorted(tree_rows, key=lambda x: (-x["visits"], -x["value"]))[:top_show]
    return {
        "candidates": [list(s) for s, _ in ranked],
        "stats": {"simulations": iterations, "tree_nodes": node_count, "distinct_leaves": len(leaves)},
        "tree": tree_rows,
    }


# ----------------------------------------------------------------------- GA
def search_ga(ctx: SearchContext, population: int = 12, generations: int = 4,
              seed: int = 0, top_show: int = 12) -> dict:
    rng = random.Random(seed)
    # cannot have more distinct chromosomes than the size of the search space
    population = min(population, len(RELATIONS) ** ctx.hop)
    eval_cache: dict[tuple[str, ...], float] = {}

    def fitness(seq: Sequence[str]) -> float:
        key = tuple(seq)
        if key not in eval_cache:
            eval_cache[key] = ctx.terminal_reward(key)
        return eval_cache[key]

    # prior-guided random initialisation + LLM plan (if valid)
    pop: list[tuple[str, ...]] = []
    if ctx.llm_plan and len(ctx.llm_plan) == ctx.hop:
        pop.append(tuple(ctx.llm_plan))
    attempts = 0
    while len(pop) < population and attempts < population * 30:
        attempts += 1
        seq = tuple(ctx.sample_step(i, rng, temperature=0.45) for i in range(ctx.hop))
        if seq not in pop:
            pop.append(seq)
    if len(pop) < population:
        for p in itertools.product(RELATIONS, repeat=ctx.hop):
            if p not in pop:
                pop.append(p)
                if len(pop) >= population:
                    break

    history = []
    for gen in range(generations):
        scored = sorted(((fitness(s), s) for s in pop), key=lambda x: -x[0])
        history.append({
            "generation": gen,
            "best": round(scored[0][0], 4),
            "mean": round(float(np.mean([v for v, _ in scored])), 4),
            "evaluated": len(eval_cache),
        })
        if gen == generations - 1:
            break
        elites = [s for _, s in scored[:2]]

        def tournament() -> tuple[str, ...]:
            picks = [scored[rng.randrange(len(scored))][1] for _ in range(3)]
            return max(picks, key=fitness)

        children: list[tuple[str, ...]] = list(elites)
        attempts = 0
        while len(children) < population and attempts < 400:
            attempts += 1
            a, b = tournament(), tournament()
            cut = rng.randrange(1, ctx.hop) if ctx.hop > 1 else 1
            child = a[:cut] + b[cut:]
            genes = list(child)
            for i in range(ctx.hop):
                if rng.random() < 0.18:
                    alt = ctx.sample_step(i, rng, temperature=0.6)
                    if alt != genes[i]:
                        genes[i] = alt
            child = tuple(genes)
            if child not in children:
                children.append(child)
        if len(children) < population:
            for p in itertools.product(RELATIONS, repeat=ctx.hop):
                if p not in children:
                    children.append(p)
                    if len(children) >= population:
                        break
        pop = children

    ranked = sorted(((fitness(s), s) for s in pop), key=lambda x: -x[0])
    # include the best sequences ever evaluated
    best_ever = sorted(((v, s) for s, v in eval_cache.items()), key=lambda x: -x[0])
    merged = []
    for v, s in best_ever:
        if s not in dict((s2, v2) for v2, s2 in ranked):
            merged.append((v, s))
    all_ranked = ranked + merged
    return {
        "candidates": [list(s) for _, s in all_ranked],
        "stats": {"evaluated_sequences": len(eval_cache), "population": population, "generations": generations},
        "history": history,
        "elite": [{"seq": list(s), "fitness": round(v, 4)} for v, s in ranked[:top_show]],
    }


# --------------------------------------------------------------- other baselines
def exhaustive_sequences(hop: int) -> list[list[str]]:
    return [list(p) for p in itertools.product(RELATIONS, repeat=hop)]


def search_beam(ctx: SearchContext, width: int = 4) -> dict:
    """Classic heuristic beam search using the additive prior only."""
    beam = [()]
    expanded = 0
    while beam and len(beam[0]) < ctx.hop:
        children = []
        for p in beam:
            for r in RELATIONS:
                expanded += 1
                children.append(p + (r,))
        children.sort(key=lambda s: -ctx.prefix_score(s))
        beam = children[:width]
    return {
        "candidates": [list(s) for s in beam],
        "stats": {"expanded_nodes": expanded, "terminal_evaluations": len(beam)},
    }


def hybrid_pool(ctx: SearchContext, astar_budget: int = 16, mcts_iters: int = 28,
                ga_pop: int = 12, ga_gens: int = 4, seed: int = 0,
                use_astar: bool = True, use_mcts: bool = True, use_ga: bool = True) -> dict:
    a = search_astar(ctx, budget=astar_budget) if use_astar else {"candidates": [], "stats": {}, "trace": []}
    m = search_mcts(ctx, iterations=mcts_iters, seed=seed) if use_mcts else {"candidates": [], "stats": {}, "tree": []}
    g = (search_ga(ctx, population=ga_pop, generations=ga_gens, seed=seed + 1)
         if use_ga else {"candidates": [], "stats": {}, "history": [], "elite": []})
    pool: list[tuple[str, ...]] = []
    sources: dict[tuple[str, ...], set[str]] = {}
    for name, res, enabled in [("A*", a, use_astar), ("MCTS", m, use_mcts), ("GA", g, use_ga)]:
        if not enabled:
            continue
        for cand in res["candidates"]:
            t = tuple(cand)
            if t not in sources:
                pool.append(t)
                sources[t] = set()
            sources[t].add(name)
    combos: dict[str, list[list[str]]] = {}
    for seq_tuple, srcs in sources.items():
        label = "+".join(sorted(srcs))
        combos.setdefault(label, []).append(list(seq_tuple))
    return {
        "candidates": [list(s) for s in pool],
        "source_map": combos,
        "modules": {
            "astar": {"stats": a["stats"], "trace": a["trace"]},
            "mcts": {"stats": m["stats"], "tree": m["tree"]},
            "ga": {"stats": g["stats"], "history": g.get("history", []), "elite": g.get("elite", [])},
        },
        "total_unique": len(pool),
    }
