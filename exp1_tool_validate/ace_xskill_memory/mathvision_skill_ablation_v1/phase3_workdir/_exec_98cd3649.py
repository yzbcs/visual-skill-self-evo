
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q417.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image correctly
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get black shapes
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Find contours to locate the main grid
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
largest_contour = max(contours, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(largest_contour)

# Crop to the grid area
grid_crop = image[y:y+h, x:x+w]
cell_h, cell_w = h // 4, w // 4

print(f"Grid dimensions: {w}x{h}, Cell dimensions: {cell_w}x{cell_h}")

# Analyze each cell
grid_counts = np.zeros((4, 4), dtype=int)
for r in range(4):
    for c in range(4):
        # Define cell ROI with margin to avoid borders
        margin_x, margin_y = int(cell_w * 0.15), int(cell_h * 0.15)
        x1, y1 = c * cell_w + margin_x, r * cell_h + margin_y
        x2, y2 = (c + 1) * cell_w - margin_x, (r + 1) * cell_h - margin_y
        
        # Use the thresholded image on the original coordinates
        cell_thresh = thresh[y+y1:y+y2, x+x1:x+x2]
        pixel_count = cv2.countNonZero(cell_thresh)
        
        # Heuristic threshold. A kangaroo should have a decent number of pixels.
        # Total cell pixels approx (cell_w*cell_h). If > 5% filled, likely has something.
        if pixel_count > (cell_w * cell_h * 0.05):
            grid_counts[r, c] = 1
            
print("Grid occupancy matrix (1=kangaroo, 0=empty):")
print(grid_counts)

# Calculate row and column sums
row_sums = grid_counts.sum(axis=1)
col_sums = grid_counts.sum(axis=0)

print(f"Row sums: {row_sums}")
print(f"Column sums: {col_sums}")
