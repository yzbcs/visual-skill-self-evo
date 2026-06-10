# Skill: King-Move Shortest Path on Square Grid

## When to Use
Trigger this skill when:
- A grid of squares/cells is visible in the image
- The question asks about a piece (king, etc.) moving from one square to another
- Movement is allowed to "any adjacent square" or "all 8 directions" (king moves)
- The task is to count shortest paths or find minimum moves

## Coordinate Mode Gate (CRITICAL)
Before extracting dimensions, determine coordinate_mode:
- **cell/square**: question says "from square to square", "the king travels to the ... square", or movement is between cells → use cell_rows, cell_cols
- **point/intersection**: question says "from node to node", "through intersection points" → use node_rows, node_cols

Most king-move grid problems are cell/square mode.

## Code Template
Use `code_interpreter` to extract grid dimensions, then apply formula:

```python
import cv2
import numpy as np
from math import comb

# original_image is pre-loaded
img = np.array(original_image)
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
edges = cv2.Canny(gray, 50, 150)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80,
                         minLineLength=30, maxLineGap=10)

h_lines = []
v_lines = []
for line in lines:
    x1, y1, x2, y2 = line[0]
    angle = np.degrees(np.arctan2(abs(y2-y1), abs(x2-x1) + 1e-6))
    if angle < 30:
        h_lines.append((y1+y2)/2)
    elif angle > 60:
        v_lines.append((x1+x2)/2)

def cluster(positions, gap=15):
    if not positions: return []
    positions = sorted(positions)
    clusters = [[positions[0]]]
    for p in positions[1:]:
        if p - clusters[-1][-1] < gap:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return [np.mean(c) for c in clusters]

h_pos = cluster(h_lines)
v_pos = cluster(v_lines)
cell_rows = len(h_pos) - 1
cell_cols = len(v_pos) - 1

print(f"Grid: {cell_rows} x {cell_cols}")

# For cell/square mode: start=(1,1), target=(cell_rows, cell_cols)
row_diff = cell_rows - 1
col_diff = cell_cols - 1
shorter = min(row_diff, col_diff)
longer = max(row_diff, col_diff)

# Number of shortest paths (king moves, empty grid)
num_paths = comb(longer, shorter)
print(f"Start: (1,1), Target: ({cell_rows},{cell_cols})")
print(f"row_diff={row_diff}, col_diff={col_diff}")
print(f"Shortest path length = {longer}")
print(f"Number of shortest paths = C({longer},{shorter}) = {num_paths}")
```

## Shortest Path Formula
Given start (r1, c1) and target (r2, c2):
- row_diff = abs(r2 − r1), col_diff = abs(c2 − c1)
- shorter = min(row_diff, col_diff), longer = max(row_diff, col_diff)
- For empty grids: answer = C(longer, shorter)

## What to Avoid
- Partial move expansion (only 3-4 directions instead of 8)
- Using node/intersection dimensions for a cell/square movement problem
- Assuming a fixed grid size without visually counting

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
