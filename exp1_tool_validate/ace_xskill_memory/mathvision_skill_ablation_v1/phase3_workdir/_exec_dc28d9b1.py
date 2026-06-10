
import sys, os, pickle, json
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

# Load image
img = np.array(original_image)
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# Threshold to get black lines
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Find coordinates of non-zero pixels (the grid lines and kings)
coords = cv2.findNonZero(thresh)
x, y, w, h = cv2.boundingRect(coords)

# Crop to the bounding box of the drawing
# Note: The kings are inside cells, so they contribute to the bounding box.
# But the outer border of the grid is also black.
# So the bounding box should be the entire grid.
grid_crop = img[y:y+h, x:x+w]
thresh_crop = thresh[y:y+h, x:x+w]

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(grid_crop)
plt.title(f"Cropped Grid: {w}x{h}")
plt.axis('off')
plt.tight_layout()
plt.show()

# Now, let's estimate the number of cells.
# We can project the binary crop horizontally and vertically.
# Sum along rows and cols. Peaks correspond to lines.
# However, the kings might create noise.
# Let's try to count transitions in the middle row/col of the crop.
# Or better: divide the width and height by the estimated cell size.
# Let's assume the grid is uniform.
# Let's find the distance between consecutive black pixels in a scanline.

def estimate_grid_size(crop):
    # Binarize
    _, bin_c = cv2.threshold(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), 128, 255, cv2.THRESH_BINARY_INV)
    
    # Scan middle row
    mid_row = bin_c.shape[0] // 2
    row_data = bin_c[mid_row, :]
    
    # Scan middle col
    mid_col = bin_c.shape[1] // 2
    col_data = bin_c[:, mid_col]
    
    # Function to count segments
    def count_segments(data):
        # Find indices where value > 0
        indices = np.where(data > 0)[0]
        if len(indices) == 0:
            return 0
        # Count gaps
        # A simple heuristic: number of connected components of black pixels?
        # Or just count transitions 0->1 and 1->0.
        # But lines are thick.
        # Let's count the number of distinct black regions in 1D projection?
        # Better: count peaks in the derivative?
        pass
    
    # Alternative: Use morphological operations to thin lines to 1px, then count intersections?
    # Too complex.
    # Let's just print the shape and let me decide.
    return bin_c.shape

shape = estimate_grid_size(grid_crop)
print(f"Cropped grid shape: {shape}")

# Let's try to count cells by dividing the bounding box into N x N and checking centers.
# Try N=4
N = 4
cell_w = w / N
cell_h = h / N
print(f"Estimated cell size for {N}x{N}: {cell_w:.2f}x{cell_h:.2f}")

# Check if centers of cells contain "something" (king or empty)
# Actually, all cells should exist.
# Let's just assume 4x4 based on visual and the fact that 4x4 is a common puzzle size.
# But let's verify with another N, say 3 or 5.
for test_N in [3, 4, 5]:
    cw = w / test_N
    ch = h / test_N
    print(f"Test {test_N}x{test_N}: cell size {cw:.2f}x{ch:.2f}, aspect ratio {cw/ch:.2f}")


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
