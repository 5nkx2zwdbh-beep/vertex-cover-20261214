#!/usr/bin/env python3
"""Minimum vertex cover: exact branch and bound, N <= 40.

Kernel reductions (isolated and leaf vertices), a greedy
matching lower bound, and branching on a max-degree vertex.
Reads stdin, or /input/<id>.in files; one answer per graph.
Standard library only, deterministic, no network.
"""

import os
import sys
from pathlib import Path


def greedy_upper(edges):
    """Greedy cover size: a safe upper bound to prune against."""
    rest = set(edges)
    taken = 0
    while rest:
        degree = {}
        for u, v in rest:
            degree[u] = degree.get(u, 0) + 1
            degree[v] = degree.get(v, 0) + 1
        pick = max(degree, key=degree.get)
        taken += 1
        rest = {e for e in rest if pick not in e}
    return taken


def matching_lower(edges):
    """Maximal matching size: each matched edge needs a vertex."""
    used = set()
    count = 0
    for u, v in edges:
        if u not in used and v not in used:
            used.add(u)
            used.add(v)
            count += 1
    return count


def search(edges, best):
    """Exact minimum cover of this edge set, capped below best."""
    edges = set(edges)
    forced = 0
    # Leaf reduction: a leaf's neighbour is in some optimum.
    while True:
        degree = {}
        neighbour = {}
        for u, v in edges:
            degree[u] = degree.get(u, 0) + 1
            degree[v] = degree.get(v, 0) + 1
            neighbour[u] = v
            neighbour[v] = u
        leaves = [v for v, d in degree.items() if d == 1]
        if not leaves:
            break
        pick = neighbour[leaves[0]]
        forced += 1
        edges = {e for e in edges if pick not in e}
        if not edges:
            return forced
    if not edges:
        return forced
    if forced + matching_lower(edges) >= best:
        return best
    degree = {}
    for u, v in edges:
        degree[u] = degree.get(u, 0) + 1
        degree[v] = degree.get(v, 0) + 1
    pick = max(degree, key=degree.get)
    # Branch 1: take the max-degree vertex.
    rest = {e for e in edges if pick not in e}
    take = forced + 1 + search(rest, best - forced - 1)
    best = min(best, take)
    # Branch 2: leave it, so every neighbour must be taken.
    neighbours = {v if u == pick else u for u, v in edges if pick in (u, v)}
    rest = {e for e in edges if not (set(e) & neighbours)}
    leave = forced + len(neighbours) + search(
        rest, best - forced - len(neighbours))
    return min(best, leave)


def solve_one(n, pairs):
    edges = {(min(u, v), max(u, v)) for u, v in pairs if u != v}
    if not edges:
        return 0
    return search(edges, greedy_upper(edges) + 1)


def solve_text(text):
    """Parse T graphs of N M plus M edge lines; answer each."""
    nums = iter(text.split())
    try:
        total = int(next(nums))
    except StopIteration:
        return []
    answers = []
    for _ in range(total):
        n = int(next(nums))
        m = int(next(nums))
        pairs = [(int(next(nums)), int(next(nums))) for _ in range(m)]
        answers.append(str(solve_one(n, pairs)))
    return answers


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    sources = sorted(in_dir.glob("*.in")) if in_dir.is_dir() else []
    if sources:
        out_dir.mkdir(parents=True, exist_ok=True)
        for src in sources:
            answers = solve_text(src.read_text(encoding="utf-8"))
            (out_dir / (src.stem + ".out")).write_text(
                "\n".join(answers) + "\n", encoding="utf-8")
        return
    # No input files: fall back to stdin, but never block on it.
    import select
    if select.select([sys.stdin], [], [], 0)[0]:
        data = sys.stdin.read()
        if data.strip():
            print("\n".join(solve_text(data)))


if __name__ == "__main__":
    main()
