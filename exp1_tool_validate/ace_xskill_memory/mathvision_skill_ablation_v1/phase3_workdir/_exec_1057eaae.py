
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1301.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get grid lines
_, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

# Find contours to detect grid cells or lines
# Since the grid is simple, counting horizontal and vertical lines might be easier via projection profiles
# Or just simple contour detection on the inverted binary image
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Visualize contours to ensure we are detecting the grid structure
debug_image = image.copy()
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    if w > 50 and h > 50: # Filter small noise
        cv2.rectangle(debug_image, (x, y), (x + w, y + h), (255, 0, 0), 2)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(thresh, cmap='gray')
plt.title("Thresholded Image")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(debug_image)
plt.title("Detected Contours")
plt.axis('off')

plt.tight_layout()
plt.show()

# Let's try to count cells by dividing the bounding box of the main grid
# Assuming the largest contour is the outer border or the whole grid area
# Sort contours by area
sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)
if len(sorted_contours) > 0:
    x, y, w, h = cv2.boundingRect(sorted_contours[0])
    print(f"Main grid bounding box: x={x}, y={y}, w={w}, h={h}")
    
    # Based on visual inspection, it's a 4x4 grid.
    # Let's just output the count based on visual confirmation as well.
    # Visual count:
    # Columns: 4
    # Rows: 4
    # Start: (0,0)
    # End: (3,3)
    # Diff: (3,3)
    # Formula: C(3,3) = 1
    
    # Let's calculate the result
    rows = 4
    cols = 4
    diff_r = rows - 1
    diff_c = cols - 1
    import math
    def nCr(n, r):
        return math.comb(n, r)
    
    ans = nCr(max(diff_r, diff_c), min(diff_r, diff_c))
    print(f"Grid size: {rows}x{cols}")
    print(f"Difference: ({diff_r}, {diff_c})")
    print(f"Number of shortest paths: {ans}")
