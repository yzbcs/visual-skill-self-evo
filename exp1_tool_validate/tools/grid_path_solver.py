"""
Grid Path Solver for Step25a2.

Supports two modes via path_set field:
  "all"       — count all valid paths (DP)
  "shortest"  — count only shortest-length paths (BFS distance + DP on DAG)

GraphIR schema:
{
  "task": "count_paths",
  "path_set": "all" | "shortest",
  "grid": {"rows": int, "cols": int},
  "start": [row, col],
  "target": [row, col],
  "allowed_moves": ["right", "down", ...],
  "blocked_cells": [[r, c], ...],
  "blocked_edges": [["(r1,c1)", "(r2,c2)"], ...]
}
"""

from __future__ import annotations

from collections import deque

MOVE_VECTORS = {
    "right": (0, 1), "down": (1, 0), "left": (0, -1), "up": (-1, 0),
    "up_right": (-1, 1), "down_right": (1, 1),
    "up_left": (-1, -1), "down_left": (1, -1),
}


def validate_graphir(spec: dict) -> tuple[bool, str]:
    required = ["task", "grid", "start", "target", "allowed_moves"]
    for key in required:
        if key not in spec:
            return False, f"Missing required field: {key}"
    if "rows" not in spec["grid"] or "cols" not in spec["grid"]:
        return False, "grid must have rows and cols"
    if not isinstance(spec["allowed_moves"], list) or len(spec["allowed_moves"]) == 0:
        return False, "allowed_moves must be non-empty list"
    for move in spec["allowed_moves"]:
        if move not in MOVE_VECTORS:
            return False, f"Unknown move: {move}. Allowed: {list(MOVE_VECTORS.keys())}"
    path_set = spec.get("path_set", "all")
    if path_set not in ("all", "shortest"):
        return False, f"path_set must be 'all' or 'shortest', got '{path_set}'"
    return True, "OK"


def _get_neighbors(r, c, rows, cols, moves, blocked, blocked_edge_set):
    """Get valid neighbors of cell (r,c)."""
    neighbors = []
    for move_name in moves:
        dr, dc = MOVE_VECTORS[move_name]
        nr, nc = r + dr, c + dc
        if 1 <= nr <= rows and 1 <= nc <= cols:
            if (nr, nc) not in blocked:
                edge_key = (f"({r},{c})", f"({nr},{nc})")
                if edge_key not in blocked_edge_set:
                    neighbors.append((nr, nc))
    return neighbors


def solve_count_paths(spec: dict) -> dict:
    """Count paths from start to target."""
    valid, err = validate_graphir(spec)
    if not valid:
        return {"valid": False, "error": err, "answer": None}

    rows = spec["grid"]["rows"]
    cols = spec["grid"]["cols"]
    sr, sc = spec["start"]
    tr, tc = spec["target"]
    moves = spec["allowed_moves"]
    path_set = spec.get("path_set", "all")

    blocked = set()
    for cell in spec.get("blocked_cells", []):
        blocked.add((cell[0], cell[1]))

    blocked_edge_set = set()
    for edge in spec.get("blocked_edges", []):
        blocked_edge_set.add((edge[0], edge[1]))
        blocked_edge_set.add((edge[1], edge[0]))

    start = (sr, sc)
    target = (tr, tc)

    if path_set == "all":
        return _solve_all_paths(start, target, rows, cols, moves, blocked, blocked_edge_set)
    elif path_set == "shortest":
        return _solve_shortest_paths(start, target, rows, cols, moves, blocked, blocked_edge_set)
    else:
        return {"valid": False, "error": f"Unknown path_set: {path_set}", "answer": None}


def _solve_all_paths(start, target, rows, cols, moves, blocked, blocked_edge_set) -> dict:
    """DP count all paths. Works when moves are monotone (no cycles)."""
    sr, sc = start
    tr, tc = target
    dp = [[0] * (cols + 1) for _ in range(rows + 1)]
    dp[sr][sc] = 1

    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            if (r, c) in blocked:
                dp[r][c] = 0
                continue
            if (r, c) == start:
                continue
            total = 0
            for move_name in moves:
                dr, dc = MOVE_VECTORS[move_name]
                pr, pc = r - dr, c - dc
                if 1 <= pr <= rows and 1 <= pc <= cols:
                    if (pr, pc) not in blocked:
                        edge_key = (f"({pr},{pc})", f"({r},{c})")
                        if edge_key not in blocked_edge_set:
                            total += dp[pr][pc]
            dp[r][c] = total

    return {
        "valid": True, "answer": dp[tr][tc],
        "path_set": "all", "start": list(start), "target": list(target),
    }


def _solve_shortest_paths(start, target, rows, cols, moves, blocked, blocked_edge_set) -> dict:
    """
    BFS to find shortest distance, then DP on the shortest-path DAG
    to count how many shortest paths exist.
    """
    # Step 1: BFS from start to get shortest distance to every cell
    dist = {}
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            dist[(r, c)] = float("inf")
    dist[start] = 0

    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for nr, nc in _get_neighbors(r, c, rows, cols, moves, blocked, blocked_edge_set):
            if dist[(nr, nc)] == float("inf"):
                dist[(nr, nc)] = dist[(r, c)] + 1
                queue.append((nr, nc))

    shortest_dist = dist.get(target, float("inf"))
    if shortest_dist == float("inf"):
        return {"valid": True, "answer": 0, "path_set": "shortest",
                "shortest_dist": None, "error": "target unreachable"}

    # Step 2: DP count paths of exactly shortest_dist length
    # Process cells in BFS layer order
    # count[v] = number of shortest paths from start to v
    count = {start: 1}
    # Process by distance layers
    cells_by_dist = {}
    for cell, d in dist.items():
        if d < float("inf"):
            if d not in cells_by_dist:
                cells_by_dist[d] = []
            cells_by_dist[d].append(cell)

    for d in range(1, shortest_dist + 1):
        for r, c in cells_by_dist.get(d, []):
            total = 0
            # Look at all predecessors at distance d-1
            for move_name in moves:
                dr, dc = MOVE_VECTORS[move_name]
                pr, pc = r - dr, c - dc
                if 1 <= pr <= rows and 1 <= pc <= cols:
                    if dist.get((pr, pc)) == d - 1:
                        if (pr, pc) not in blocked:
                            edge_key = (f"({pr},{pc})", f"({r},{c})")
                            if edge_key not in blocked_edge_set:
                                total += count.get((pr, pc), 0)
            count[(r, c)] = total

    return {
        "valid": True,
        "answer": count.get(target, 0),
        "path_set": "shortest",
        "shortest_dist": shortest_dist,
        "start": list(start),
        "target": list(target),
    }


if __name__ == "__main__":
    # Q92: 3x3, right+down, all paths, answer=6
    r1 = solve_count_paths({
        "task": "count_paths", "path_set": "all",
        "grid": {"rows": 3, "cols": 3},
        "start": [1, 1], "target": [3, 3],
        "allowed_moves": ["right", "down"],
        "blocked_cells": [], "blocked_edges": [],
    })
    print(f"Q92 all paths: {r1['answer']} (expected 6) {'✓' if r1['answer'] == 6 else '✗'}")

    # Q1301: 4x4, king moves, shortest paths, answer=4
    king_moves = ["right", "down", "left", "up",
                  "up_right", "down_right", "up_left", "down_left"]
    r2 = solve_count_paths({
        "task": "count_paths", "path_set": "shortest",
        "grid": {"rows": 4, "cols": 4},
        "start": [1, 1], "target": [4, 4],
        "allowed_moves": king_moves,
        "blocked_cells": [], "blocked_edges": [],
    })
    print(f"Q1301 shortest: {r2['answer']} (expected 4) shortest_dist={r2.get('shortest_dist')} {'✓' if r2['answer'] == 4 else '✗'}")

    # Also test with monotone king moves (right+down+down_right)
    r3 = solve_count_paths({
        "task": "count_paths", "path_set": "shortest",
        "grid": {"rows": 4, "cols": 4},
        "start": [1, 1], "target": [4, 4],
        "allowed_moves": ["right", "down", "down_right"],
        "blocked_cells": [], "blocked_edges": [],
    })
    print(f"Q1301 monotone shortest: {r3['answer']} shortest_dist={r3.get('shortest_dist')}")
