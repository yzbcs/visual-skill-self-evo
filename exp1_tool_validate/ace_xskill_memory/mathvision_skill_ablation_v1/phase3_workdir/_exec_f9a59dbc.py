
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q417.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image = np.array(image_clue[0])
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get black shapes (kangaroos and grid lines)
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# The grid is a 4x4 grid. I can just divide the image into 4x4 equal parts.
# First, let's find the bounding box of the entire grid to handle margins.
coords = cv2.findNonZero(thresh)
x, y, w, h = cv2.boundingRect(coords)

# Crop to the grid area (approximate)
# Since the grid lines are also black, they might be included.
# Let's assume the image is mostly the grid with some padding.
# I'll just divide the main content area into 4x4.
# Let's visualize the thresholded image to confirm structure.
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(thresh, cmap='gray')
plt.title("Thresholded Image")
plt.axis('off')

# Let's define the grid area more precisely.
# The grid lines are thin. The kangaroos are thicker.
# I'll erode the threshold to remove thin lines if necessary, but simple division might work if I crop correctly.
# Let's try to detect the large square contour which is likely the grid border.
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
largest_contour = max(contours, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(largest_contour)

# Crop to the bounding box of the largest object (the grid frame)
grid_crop = image[y:y+h, x:x+w]
plt.subplot(1, 3, 3)
plt.imshow(grid_crop)
plt.title(f"Cropped Grid: {w}x{h}")
plt.axis('off')

plt.tight_layout()
plt.show()

# Now divide the cropped grid into 4x4 cells
cell_h, cell_w = h // 4, w // 4
print(f"Grid dimensions: {w}x{h}, Cell dimensions: {cell_w}x{cell_h}")

# Function to check if a cell contains a kangaroo
# I'll look for non-white pixels in the center of the cell, avoiding borders.
grid_counts = np.zeros((4, 4), dtype=int)
for r in range(4):
    for c in range(4):
        # Define cell ROI, adding a margin to avoid grid lines
        margin_x, margin_y = int(cell_w * 0.15), int(cell_h * 0.15)
        x1, y1 = c * cell_w + margin_x, r * cell_h + margin_y
        x2, y2 = (c + 1) * cell_w - margin_x, (r + 1) * cell_h - margin_y
        
        cell_roi = gray[y+y1:y+y2, x+x1:x+x2]
        
        # Count non-white pixels (assuming background is white ~255)
        # Or use the thresholded version
        cell_thresh = thresh[y+y1:y+y2, x+x1:x+x2]
        pixel_count = cv2.countNonZero(cell_thresh)
        
        # Heuristic: if pixel count is significant, it's a kangaroo
        # A full cell would have many pixels. Kangaroos are substantial.
        if pixel_count > 1000: # Adjust threshold as needed based on image size
            grid_counts[r, c] = 1
            
print("Grid occupancy matrix (1=kangaroo, 0=empty):")
print(grid_counts)
