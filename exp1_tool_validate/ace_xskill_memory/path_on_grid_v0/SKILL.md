# Grid / Graph Path Counting Skill

## When to Use

Trigger this skill when the question asks about:
- Counting all possible paths from start to target
- Counting shortest/minimum-length routes
- Identifying which route matches a given description
- Reachability (can you get from A to B?)
- Movement options on a grid (king moves, rook moves, etc.)

**Examples that trigger:**
- "How many paths from the mouse to the cheese?"
- "How many routes for the king to travel from top-left to bottom-right with minimum moves?"
- "Which route (A/B/C/D) is the shortest from S to F?"
- "Can the ant reach the ladybird by following the arrows?"

**Do NOT trigger on:**
- Geometric path/trajectory questions (not network paths)
- Function graphs ("graph of y=x^2")
- Arrow diagrams used for other purposes (scoring, comparisons)

## Workflow

### Step 1: Classify Task Type

Look at what the question is actually asking:

| Task Type | Key Phrases | path_set value |
|-----------|-------------|-----------------|
| Count ALL paths | "how many paths", "all possible routes", "in how many ways" | "all" |
| Count SHORTEST paths | "shortest", "minimum number of moves", "minimum steps" | "shortest" |
| Route matching | "which route", "route A/B/C/D", "identify the path" | "shortest" + candidate_routes |
| Reachability | "can it reach", "is there a path", "connected" | BFS connectivity check |

### Step 2: Extract GraphIR

Build the structured representation:

```json
{
  "task": "count_paths",
  "path_set": "all" | "shortest",
  "grid": {"rows": <int>, "cols": <int>},
  "start": [<row>, <col>],
  "target": [<row>, <col>],
  "allowed_moves": [<direction strings>],
  "blocked_cells": [[<row>, <col>], ...],
  "blocked_edges": [["<r1,c1>", "<r2,c2>"], ...],
  "candidate_routes": {
    "A": [[<row>, <col>], ...],
    "B": [[<row>, <col>], ...]
  }
}
```

**Critical extraction rules:**
- `allowed_moves`: 1-indexed. Directions: "right", "down", "left", "up", "up_right", "down_right", "up_left", "down_left"
- For **king moves**: expand to ALL 8 adjacent directions (the phrase "any adjacent square" means 8-directional)
- `coordinate_mode`: decide whether the problem is about **cells/squares** or **nodes/intersections** before solving.
  - If the prompt says "square", "cell", or shows a piece inside a square, use cell coordinates.
  - If the prompt says "point", "node", "intersection", or shows markers on grid crossings, use node coordinates.
  - A grid with `H` horizontal grid lines and `V` vertical grid lines has `H-1` cell rows and `V-1` cell columns.
- `blocked_cells`: Only cells that are explicitly obstacles. Start and target positions must NOT appear here.
- `start` and `target`: Must be valid coordinates within the grid, not in blocked_cells.

### Step 2A: Visual Structure Tool Gate

For fine-grained grid questions, do not rely on a raw visual guess. Use a
tool-style check to convert the image into explicit intermediate state:

```text
GRID_CHECK
coordinate_mode: cell | node
horizontal_grid_lines: [...]
vertical_grid_lines: [...]
cell_rows: <horizontal_grid_lines - 1>
cell_cols: <vertical_grid_lines - 1>
node_rows: <horizontal_grid_lines>
node_cols: <vertical_grid_lines>
start: [row, col]
target: [row, col]
```

If a code or image tool is available, run a line/projection probe first:

```bash
python tool_templates/grid_structure_probe.py IMAGE_PATH --out-dir /tmp/grid_probe
```

Use the generated overlay to verify that every visible grid line is counted.
If `coordinate_mode=cell`, solve with `cell_rows/cell_cols`; if
`coordinate_mode=node`, solve with `node_rows/node_cols`. Reject any solution
that mixes these two coordinate systems.

### Step 3: Gate — Validate Before Solving

Before calling the solver, verify:
1. Start and target are within grid bounds (1 to rows/cols)
2. Start and target are NOT in blocked_cells
3. All allowed_moves are valid direction strings
4. If `candidate_routes` present, each route must not pass through blocked_cells
5. The chosen `coordinate_mode` matches the wording and object placement in the image

**If validation fails: reject the extraction, do not solve with bad data.**

### Step 4: Call Solver

Pass the validated GraphIR to `solve_count_paths()`:

```python
from tools.grid_path_solver import solve_count_paths, validate_graphir

valid, err = validate_graphir(spec)
if not valid:
    raise ValueError(f"Invalid GraphIR: {err}")

result = solve_count_paths(spec)
answer = result["answer"]
```

The solver handles:
- `"path_set": "all"` → DP count of all valid paths
- `"path_set": "shortest"` → BFS distance + DP count of shortest-path DAG

### Step 5: Output Answer

**Answer-first policy**: Output the answer as the very first line.

```
ANSWER: <number or letter>
Reason: <short justification>
```

For route-option questions (A/B/C/D), also report which route matched and its length.

## GraphIR Schema

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| task | string | Yes | Always "count_paths" for this skill |
| path_set | string | Yes | "all" or "shortest" |
| grid | object | Yes | `{"rows": int, "cols": int}` |
| start | [int, int] | Yes | 1-indexed [row, col] |
| target | [int, int] | Yes | 1-indexed [row, col] |
| allowed_moves | string[] | Yes | Direction list |
| blocked_cells | [int, int][] | No | Obstacle coordinates |
| blocked_edges | string[][] | No | Forbidden edge pairs |
| candidate_routes | object | No | Route labels → coordinate lists |

## Solver Policy

| path_set | Solver Method | Output |
|----------|---------------|--------|
| "all" | DP (dynamic programming) | Total count of all valid paths |
| "shortest" | BFS + DP on shortest-path DAG | Count of paths with minimum length |

**The solver does NOT reason — it computes.** The model must correctly extract the GraphIR; the solver only crunches numbers.

## Output Policy

- **Answer-first**: ANSWER: on the first line, alone
- **Short reason second**: One sentence explaining the key decision (e.g., "BFS distance=4 matches route B's 4 steps")
- **No long reasoning chains**: Do not enumerate paths or show DP tables

## Watch Out For

1. **King moves ambiguity**: If question says "any adjacent square" or "all 8 directions", expand `allowed_moves` to all 8 directions before solving shortest paths. Partial expansion (3 moves) gives wrong answers.

2. **path_set mismatch**: "shortest paths" questions require `path_set="shortest"`. Using `path_set="all"` will overcount. Conversely, "all paths" questions should use `path_set="all"`.

3. **Cell-vs-node mismatch**: Chess-piece or animal movement inside squares uses cells/squares. Point-marker or intersection movement uses nodes/intersections. Count grid lines first, then derive the correct coordinate mode.

4. **Start/target in blocked_cells**: This is always a visual extraction error. Reject and re-check the grid image. A valid path cannot start or end in an obstacle.

5. **Route option questions**: For obstacle-grid problems with labeled candidate routes, do not just compute a generic shortest path. Validate each candidate route individually against the blocked_cells and compare route lengths to the BFS shortest distance. For drawn-route length comparison, this skill should be rejected.

6. **Grid visibility is not enough**: A grid image in the prompt does not trigger this skill. The question must explicitly ask about paths, routes, movement, reachability, or navigation.
