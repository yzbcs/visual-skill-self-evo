
import sys, pickle, json
from PIL import Image
import numpy as np

# Pre-load image
original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1301.jpg")

# Load previous state if exists
_state_file = "/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_workdir/state_1301.pkl"
_locals = {}
if os.path.exists(_state_file):
    with open(_state_file, "rb") as _f:
        _locals = pickle.load(_f)
    for _k, _v in _locals.items():
        if _k not in ('original_image',):
            globals()[_k] = _v

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get the grid lines
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Find contours to detect lines or just count connected components if simple enough
# But simpler approach for a clean grid: project pixels to x and y axes
# Invert so lines are white
binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)[1]

# Sum along rows and columns to find grid lines
row_sum = np.sum(binary > 0, axis=1)
col_sum = np.sum(binary > 0, axis=0)

# Function to find peaks or continuous segments
def count_segments(arr):
    # Find indices where value is non-zero
    indices = np.where(arr > 0)[0]
    if len(indices) == 0:
        return 0
    
    # Group consecutive indices
    segments = []
    if len(indices) > 0:
        current_start = indices[0]
        current_end = indices[0]
        
        for i in range(1, len(indices)):
            if indices[i] == indices[i-1] + 1:
                current_end = indices[i]
            else:
                segments.append((current_start, current_end))
                current_start = indices[i]
                current_end = indices[i]
        segments.append((current_start, current_end))
    return len(segments)

num_horizontal_lines = count_segments(row_sum)
num_vertical_lines = count_segments(col_sum)

print(f"Number of horizontal lines detected: {num_horizontal_lines}")
print(f"Number of vertical lines detected: {num_vertical_lines}")

# Calculate grid dimensions (cells)
# Rows = num_horizontal_lines - 1
# Cols = num_vertical_lines - 1
cell_rows = num_horizontal_lines - 1
cell_cols = num_vertical_lines - 1

print(f"Estimated grid size: {cell_rows} rows x {cell_cols} columns")

# Visualize the projections to confirm
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.plot(row_sum)
plt.title(f"Row Projection (Lines: {num_horizontal_lines})")
plt.xlabel("Row Index")
plt.ylabel("Pixel Count")

plt.subplot(1, 3, 3)
plt.plot(col_sum)
plt.title(f"Col Projection (Lines: {num_vertical_lines})")
plt.xlabel("Col Index")
plt.ylabel("Pixel Count")

plt.tight_layout()
plt.show()

# Save state (excluding non-picklable objects and large objects)
import os
_saveable = {}
for _k, _v in list(globals().items()):
    if _k.startswith('_') or _k in ('sys', 'pickle', 'json', 'os', 'np', 'Image'):
        continue
    try:
        pickle.dumps(_v)
        _saveable[_k] = _v
    except:
        pass
with open(_state_file, "wb") as _f:
    pickle.dump(_saveable, _f)
