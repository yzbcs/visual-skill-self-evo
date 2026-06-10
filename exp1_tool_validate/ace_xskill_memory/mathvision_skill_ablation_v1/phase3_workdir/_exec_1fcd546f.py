
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1301.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image = np.array(image_clue[0])
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get grid lines
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Find contours to detect grid structure or just count lines
# Let's project to x and y axes to count lines
horizontal_projection = np.sum(thresh > 0, axis=1)
vertical_projection = np.sum(thresh > 0, axis=0)

# This might be noisy due to the pieces. Let's try simple line detection or just counting connected components after some morphological operations.
# Or simpler: Just display the thresholded image to manually count if needed, but let's try to infer from the image structure.
# The grid lines are thick black lines.

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(thresh, cmap='gray')
plt.title("Thresholded Image (Inverted)")
plt.axis('off')

# Let's try to detect horizontal and vertical lines using morphological operations
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
detect_horizontal = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h, iterations=2)

kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
detect_vertical = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v, iterations=2)

plt.subplot(1, 3, 3)
combined = cv2.addWeighted(detect_horizontal, 0.5, detect_vertical, 0.5, 0)
plt.imshow(combined, cmap='gray')
plt.title("Detected Grid Lines")
plt.axis('off')

plt.tight_layout()
plt.show()

# Now count intersections or segments to determine grid size
# For horizontal lines: find contours on detect_horizontal
contours_h, _ = cv2.findContours(detect_horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
h_lines_y = []
for cnt in contours_h:
    x, y, w, h = cv2.boundingRect(cnt)
    h_lines_y.append(y + h/2)

# For vertical lines: find contours on detect_vertical
contours_v, _ = cv2.findContours(detect_vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
v_lines_x = []
for cnt in contours_v:
    x, y, w, h = cv2.boundingRect(cnt)
    v_lines_x.append(x + w/2)

print(f"Number of horizontal lines detected: {len(h_lines_y)}")
print(f"Horizontal line centers: {sorted(h_lines_y)}")
print(f"Number of vertical lines detected: {len(v_lines_x)}")
print(f"Vertical line centers: {sorted(v_lines_x)}")

# Calculate grid dimensions
num_rows = len(h_lines_y) - 1
num_cols = len(v_lines_x) - 1
print(f"Estimated grid size: {num_rows} rows x {num_cols} columns")
