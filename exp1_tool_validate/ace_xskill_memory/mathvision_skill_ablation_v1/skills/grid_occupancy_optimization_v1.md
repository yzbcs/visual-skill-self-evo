# Skill: Grid Occupancy Optimization

## When to Use
Trigger this skill when:
- A grid has objects placed in some cells
- The question asks for the minimum number of moves/relocations
- Each move relocates one object to an empty cell
- The goal is to achieve a target distribution (e.g., equal count per row/column)

## Code Template
Use `code_interpreter` to extract grid dimensions and occupancy:

```python
import cv2
import numpy as np

# original_image is pre-loaded
img = np.array(original_image)
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# Step 1: Detect grid dimensions
edges = cv2.Canny(gray, 50, 150)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80,
                         minLineLength=30, maxLineGap=10)

h_lines, v_lines = [], []
for line in lines:
    x1, y1, x2, y2 = line[0]
    angle = np.degrees(np.arctan2(abs(y2-y1), abs(x2-x1) + 1e-6))
    if angle < 30: h_lines.append((y1+y2)/2)
    elif angle > 60: v_lines.append((x1+x2)/2)

def cluster(positions, gap=15):
    if not positions: return []
    positions = sorted(positions)
    clusters = [[positions[0]]]
    for p in positions[1:]:
        if p - clusters[-1][-1] < gap: clusters[-1].append(p)
        else: clusters.append([p])
    return [np.mean(c) for c in clusters]

h_pos = cluster(h_lines)
v_pos = cluster(v_lines)
cell_rows = len(h_pos) - 1
cell_cols = len(v_pos) - 1
print(f"Grid: {cell_rows} x {cell_cols}")

# Step 2: Extract occupancy matrix
# Threshold to detect objects (dark objects on light background)
_, thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)

occupancy = np.zeros((cell_rows, cell_cols), dtype=int)
row_h = (h_pos[-1] - h_pos[0]) / cell_rows
col_w = (v_pos[-1] - v_pos[0]) / cell_cols

for r in range(cell_rows):
    for c in range(cell_cols):
        # Sample center of each cell
        cy = int(h_pos[0] + (r + 0.5) * row_h)
        cx = int(v_pos[0] + (c + 0.5) * col_w)
        # Count dark pixels in a small region around center
        margin_y = max(1, int(row_h * 0.2))
        margin_x = max(1, int(col_w * 0.2))
        region = thresh[max(0,cy-margin_y):cy+margin_y,
                        max(0,cx-margin_x):cx+margin_x]
        if region.size > 0 and region.mean() > 100:
            occupancy[r, c] = 1

# Print results
row_counts = occupancy.sum(axis=1).tolist()
col_counts = occupancy.sum(axis=0).tolist()
total = occupancy.sum()

print(f"Occupancy matrix:")
for row in occupancy:
    print("  " + " ".join(str(x) for x in row))
print(f"row_counts = {row_counts}")
print(f"col_counts = {col_counts}")
print(f"total_occupied = {total}")
```

## Key Insight
The minimum number of moves is determined by how many objects need to change rows/columns.
This is a minimum-cost matching or transportation problem.

## What to Avoid
- Assuming a fixed grid size without visually counting
- Counting all objects instead of only those that must move
- Ignoring that one move fixes both a row surplus and a column deficit

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
