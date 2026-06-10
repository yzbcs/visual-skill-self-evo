
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q29.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get black lines
_, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

# Use Canny edge detection
edges = cv2.Canny(gray, 50, 150)

# Dilate edges to connect gaps
kernel = np.ones((3,3),np.uint8)
dilated_edges = cv2.dilate(edges, kernel, iterations=2)

# Find contours on the dilated edges to see large structures
contours, _ = cv2.findContours(dilated_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Find the largest contour which should be the outer boundary of the big square
largest_contour = max(contours, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(largest_contour)

print(f"Bounding box of the main structure: x={x}, y={y}, w={w}, h={h}")

# Assuming a 5x5 grid based on the problem description ("25 small squares")
# Let's verify by checking if w/5 and h/5 give reasonable cell sizes
cell_w = w / 5
cell_h = h / 5
print(f"Estimated cell width: {cell_w}, height: {cell_h}")

# Now, let's iterate through the 5x5 grid and check each cell
present_squares = 0
grid_cells = []

for r in range(5):
    row_cells = []
    for c in range(5):
        # Define cell boundaries
        cx = x + c * cell_w
        cy = y + r * cell_h
        cw = cell_w
        ch = cell_h
        
        # Extract ROI from the thresholded image (or original gray)
        # We check the center region of the cell to avoid border lines
        margin_x = int(cw * 0.2)
        margin_y = int(ch * 0.2)
        roi_x = int(cx + margin_x)
        roi_y = int(cy + margin_y)
        roi_w = int(cw - 2 * margin_x)
        roi_h = int(ch - 2 * margin_y)
        
        # Check if there are significant black pixels in this ROI
        # Using the 'thresh' image where lines are white
        roi = thresh[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
        pixel_count = cv2.countNonZero(roi)
        
        # If pixel count is high enough, consider the square present
        # A full square would have roughly (cw-2m)*(ch-2m) pixels
        expected_pixels = roi_w * roi_h
        if pixel_count > expected_pixels * 0.3: # Threshold
            present_squares += 1
            row_cells.append(1)
        else:
            row_cells.append(0)
    grid_cells.append(row_cells)

print(f"Grid representation (1=present, 0=missing):")
for row in grid_cells:
    print(row)

print(f"Total present squares: {present_squares}")
print(f"Lost squares: {25 - present_squares}")

# Visualize the detected grid and present squares
vis_image = image.copy()
for r in range(5):
    for c in range(5):
        cx = x + c * cell_w
        cy = y + r * cell_h
        color = (0, 255, 0) if grid_cells[r][c] == 1 else (255, 0, 0)
        thickness = 2 if grid_cells[r][c] == 1 else 1
        cv2.rectangle(vis_image, (int(cx), int(cy)), (int(cx + cell_w), int(cy + cell_h)), color, thickness)

plt.figure(figsize=(10, 10))
plt.imshow(vis_image)
plt.title(f"Present: {present_squares}, Lost: {25 - present_squares}")
plt.axis('off')
plt.tight_layout()
plt.show()
