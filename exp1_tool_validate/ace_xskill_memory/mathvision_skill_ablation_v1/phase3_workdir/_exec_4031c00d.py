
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

# Load the image
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to find grid lines
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Find contours to detect grid structure or just count cells by simple projection
# Since the grid is regular, let's try to detect horizontal and vertical lines
edges = cv2.Canny(gray, 50, 150, apertureSize=3)
lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)

# Alternative: Just count connected components of white space if lines are black?
# The grid lines are black. Background is white.
# Let's invert and threshold to get black lines
_, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)

# Project sum along rows and cols to find grid lines
h_proj = np.sum(binary, axis=1)
v_proj = np.sum(binary, axis=0)

# This might be noisy due to the kings. Let's crop out the corners or mask them.
# But simpler: just count the number of intervals.
# Let's visualize the projections to see peaks/valleys corresponding to lines.
# Or better, just use the known fact that it looks like a 4x4 grid and verify with code.
# Let's try to detect the bounding box of the entire grid first.
coords = cv2.findNonZero(binary)
x, y, w, h = cv2.boundingRect(coords)

# Crop to the grid area roughly
grid_area = gray[y:y+h, x:x+w]
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(grid_area, cmap='gray')
plt.title(f"Cropped Grid Area: {w}x{h}")
plt.axis('off')

plt.tight_layout()
plt.show()

# Now, let's count cells.
# We can divide the width and height by estimated cell size.
# Or count transitions.
# Let's assume the grid fills the bounding box.
# Let's try to detect lines in the cropped area.
# Simple approach: sample the middle row and col of the cropped area to count line crossings.
# But the kings are inside cells.
# Let's just count the number of distinct rectangular regions if we skeletonize? No.
# Let's rely on visual confirmation via code by dividing the bounding box into a grid and checking centers.
# Hypothesis: 4x4 grid.
# Let's try to detect 4x4 grid and see if it aligns.

def count_grid_cells(img_crop):
    # Binarize
    _, bin_c = cv2.threshold(cv2.cvtColor(img_crop, cv2.COLOR_GRAY2BGR), 128, 255, cv2.THRESH_BINARY_INV)
    # Morphological operations to connect broken lines if any
    kernel = np.ones((3,3),np.uint8)
    dilated_bin = cv2.dilate(bin_c, kernel, iterations=2)
    eroded_bin = cv2.erode(dilated_bin, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(eroded_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # This might pick up the kings.
    # Let's try a different approach: count intersections or just assume based on aspect ratio and common puzzles.
    # Aspect ratio of bounding box:
    aspect_ratio = w / h
    print(f"Bounding Box: {w}x{h}, Aspect Ratio: {aspect_ratio}")
    
    # If it's a square grid, aspect ratio ~ 1.
    # Let's try to infer N from area.
    # Let's just return the dimensions for now.
    return w, h

count_grid_cells(grid_area)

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
