# Adapted Skill — Q92 (Path Count, 3×3 grid)

## Task type: count_paths  |  path_set=all

## What to extract
- Grid: 3×3 nodes (9 cells)
- Start: top-left  |  Target: bottom-right
- allowed_moves: right + down (2-directional, NOT king moves)
- blocked_cells: none
- task: count all valid paths

## Key instruction
Use DP path counting with path_set="all". Each cell accumulates
the sum of paths from its left neighbor and its top neighbor.
Answer = DP[bottom-right cell].

## What to avoid
- Do NOT expand to 8-directional king moves — only right and down.
- Do NOT use path_set="shortest"; this question asks for ALL paths.
