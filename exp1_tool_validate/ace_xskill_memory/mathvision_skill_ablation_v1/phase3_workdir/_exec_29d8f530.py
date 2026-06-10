
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1301.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Use simple projection to find lines
# Horizontal projection (sum along columns)
h_proj = np.sum(thresh > 0, axis=1)
# Vertical projection (sum along rows)
v_proj = np.sum(thresh > 0, axis=0)

# Find peaks or continuous regions in projections
def find_regions(proj, threshold=10):
    regions = []
    start = None
    for i, val in enumerate(proj):
        if val > threshold and start is None:
            start = i
        elif val <= threshold and start is not None:
            regions.append((start + (i-start)//2)) # midpoint
            start = None
    if start is not None:
        regions.append(start + (len(proj)-start)//2)
    return regions

h_lines_y = find_regions(h_proj, threshold=50)
v_lines_x = find_regions(v_proj, threshold=50)

print(f"Horizontal lines: {len(h_lines_y)}")
print(f"Vertical lines: {len(v_lines_x)}")

num_rows = len(h_lines_y) - 1
num_cols = len(v_lines_x) - 1
print(f"Grid: {num_rows}x{num_cols}")

plt.figure(figsize=(15, 4))
plt.subplot(1, 4, 1); plt.imshow(image); plt.title("Original"); plt.axis('off')
plt.subplot(1, 4, 2); plt.imshow(thresh, cmap='gray'); plt.title("Threshold"); plt.axis('off')
plt.subplot(1, 4, 3); plt.plot(h_proj); plt.title("H Projection"); plt.grid(True)
plt.subplot(1, 4, 4); plt.plot(v_proj); plt.title("V Projection"); plt.grid(True)
plt.tight_layout()
plt.show()
