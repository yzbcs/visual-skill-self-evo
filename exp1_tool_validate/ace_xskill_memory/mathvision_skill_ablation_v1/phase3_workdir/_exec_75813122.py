
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q417.jpg")

# User code
import numpy as np

# Define the grid based on previous extraction
grid = np.array([
    [1, 1, 0, 0],
    [1, 0, 1, 1],
    [0, 0, 1, 1],
    [0, 0, 1, 0]
])

target = 2

row_sums = grid.sum(axis=1)
col_sums = grid.sum(axis=0)

print("Initial Row Sums:", row_sums)
print("Initial Col Sums:", col_sums)

# Find rows with surplus (> target)
surplus_rows = np.where(row_sums > target)[0]
# Find rows with deficit (< target)
deficit_rows = np.where(row_sums < target)[0]
# Find cols with surplus
surplus_cols = np.where(col_sums > target)[0]
# Find cols with deficit
deficit_cols = np.where(col_sums < target)[0]

print(f"Surplus Rows: {surplus_rows}, Deficit Rows: {deficit_rows}")
print(f"Surplus Cols: {surplus_cols}, Deficit Cols: {deficit_cols}")

# We need to move objects from (surplus_row, surplus_col) to (deficit_row, deficit_col)
# Check if such an object exists
moves_needed = 0
for sr in surplus_rows:
    for sc in surplus_cols:
        if grid[sr, sc] == 1:
            # Found a candidate to move
            # Verify destination is empty
            for dr in deficit_rows:
                for dc in deficit_cols:
                    if grid[dr, dc] == 0:
                        print(f"Move possible: From ({sr}, {sc}) to ({dr}, {dc})")
                        moves_needed += 1
                        # Apply move to verify
                        grid[sr, sc] = 0
                        grid[dr, dc] = 1
                        
print("\nFinal Grid after proposed move:")
print(grid)
print("Final Row Sums:", grid.sum(axis=1))
print("Final Col Sums:", grid.sum(axis=0))
