# Skill: Grid Dimension Extraction (Visual Structure)

## When to Use
Trigger this skill when:
- A grid is visible in the image
- The task requires knowing the grid dimensions (rows, cols) but doesn't involve path counting
- Examples: filling, coloring, stacking, or counting operations on a grid

## What to Extract
From the image:
1. **horizontal_grid_lines**: positions (pixel y-coordinates) of horizontal lines
2. **vertical_grid_lines**: positions (pixel x-coordinates) of vertical lines
3. **cell_rows**: number of cell rows = horizontal_grid_lines − 1
4. **cell_cols**: number of cell columns = vertical_grid_lines − 1
5. **node_rows**: number of intersection rows = horizontal_grid_lines
6. **node_cols**: number of intersection columns = vertical_grid_lines

## Coordinate Policy
- Use cell_rows/cell_cols for square/cell movement tasks.
- Use node_rows/node_cols for point/intersection tasks.
- This skill does NOT set start_square or target_square — those are task-specific.

## Code Template
Use `code_interpreter` to extract grid dimensions programmatically:

```python
import cv2
import numpy as np
from PIL import Image

# original_image is pre-loaded as a PIL Image
img = np.array(original_image)
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# Edge detection
edges = cv2.Canny(gray, 50, 150)

# Detect lines with Hough transform
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80,
                         minLineLength=30, maxLineGap=10)

if lines is None:
    print("No lines detected")
else:
    h_lines = []  # near-horizontal (angle near 0 or 180)
    v_lines = []  # near-vertical (angle near 90)

    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(abs(y2-y1), abs(x2-x1) + 1e-6))
        if angle < 30:
            y_pos = (y1 + y2) / 2
            h_lines.append(y_pos)
        elif angle > 60:
            x_pos = (x1 + x2) / 2
            v_lines.append(x_pos)

    # Cluster nearby lines (merge lines within 15px)
    def cluster(positions, gap=15):
        if not positions:
            return []
        positions = sorted(positions)
        clusters = [[positions[0]]]
        for p in positions[1:]:
            if p - clusters[-1][-1] < gap:
                clusters[-1].append(p)
            else:
                clusters.append([p])
        return [np.mean(c) for c in clusters]

    h_positions = cluster(h_lines)
    v_positions = cluster(v_lines)

    cell_rows = len(h_positions) - 1
    cell_cols = len(v_positions) - 1
    node_rows = len(h_positions)
    node_cols = len(v_positions)

    print(f"horizontal_grid_lines = {[int(p) for p in h_positions]}")
    print(f"vertical_grid_lines = {[int(p) for p in v_positions]}")
    print(f"cell_rows = {cell_rows}")
    print(f"cell_cols = {cell_cols}")
    print(f"node_rows = {node_rows}")
    print(f"node_cols = {node_cols}")
```

## What to Avoid
- Assuming a fixed grid size
- Confusing cell counts with intersection counts
- Setting start/target positions (not applicable for this skill)

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
