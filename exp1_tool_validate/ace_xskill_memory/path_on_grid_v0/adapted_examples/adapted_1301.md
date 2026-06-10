# Adapted Skill — Q1301 (King Moves, Shortest Paths)

## Task type: count_shortest_paths  |  path_set=shortest

## What to extract (from the image)
- Coordinate mode: **cell/square**, because the question says the king travels from square to square.
- Grid: count ACTUAL cell rows and cell cols from the visible square bands.
- Start: top-left square = (1,1)
- Target: bottom-right square = (cell_rows, cell_cols)
- allowed_moves: **ALL 8 directions** (king moves = any adjacent square)
  — The phrase "any adjacent square" means 8-directional movement.
  — Expand immediately to: right, down, left, up, up_right, down_right, up_left, down_left
- blocked_cells: typically none for king-move grids
- task: count shortest paths (minimum number of moves)

## Critical visual gate: extract cell rows/cols FIRST
Do NOT assume any fixed size and do NOT use node/intersection counts.
If a tool is available, run a grid-line/projection check and inspect the overlay.

Required intermediate state before solving:
```
GRID_CHECK:
coordinate_mode = cell
horizontal_grid_lines = <count or list>
vertical_grid_lines = <count or list>
cell_rows = horizontal_grid_lines - 1
cell_cols = vertical_grid_lines - 1
start_square = (1,1)
target_square = (cell_rows, cell_cols)
```

If the visual count is uncertain, zoom/crop the grid and recount before answering.

## King shortest-path formula
Given start (r1,c1) and target (r2,c2):
- row_diff = abs(r2 - r1)
- col_diff = abs(c2 - c1)
- shorter = min(row_diff, col_diff)
- longer = max(row_diff, col_diff)
- **shortest path length = longer**
- **number of shortest paths = C(longer, shorter)**
  (choose which of the longer-direction moves are diagonal vs orthogonal)

## Key instruction
For this empty king-move grid, compute:
- row_diff = cell_rows - 1
- col_diff = cell_cols - 1
- shortest path length = max(row_diff, col_diff)
- answer = C(max(row_diff, col_diff), min(row_diff, col_diff))

You may cross-check with BFS + DP on the shortest-path DAG.

## What to avoid
- Partial move expansion (3 moves only) → solver returns wrong count.
- Using path_set="all" → overcounts.
- Using node/intersection dimensions for a square-movement problem.
- Assuming a fixed grid size without visually counting cell rows/cols.
- Using blocked-cell validation for non-obstacle grids.
