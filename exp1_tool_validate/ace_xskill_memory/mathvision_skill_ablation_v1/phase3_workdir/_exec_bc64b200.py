
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1301.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image (using original_image as per instructions)
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get grid lines (lines are black, background white)
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Morphological operations to isolate horizontal and vertical lines
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
detect_horizontal = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h, iterations=2)

kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
detect_vertical = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v, iterations=2)

# Find contours to count lines
contours_h, _ = cv2.findContours(detect_horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
h_lines_y = []
for cnt in contours_h:
    x, y, w, h = cv2.boundingRect(cnt)
    if w > 20: # Filter small noise
        h_lines_y.append(y + h/2)

contours_v, _ = cv2.findContours(detect_vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
v_lines_x = []
for cnt in contours_v:
    x, y, w, h = cv2.boundingRect(cnt)
    if h > 20: # Filter small noise
        v_lines_x.append(x + w/2)

print(f"Number of horizontal lines detected: {len(h_lines_y)}")
print(f"Horizontal line centers: {sorted(h_lines_y)}")
print(f"Number of vertical lines detected: {len(v_lines_x)}")
print(f"Vertical line centers: {sorted(v_lines_x)}")

# Calculate grid dimensions
num_rows = len(h_lines_y) - 1
num_cols = len(v_lines_x) - 1
print(f"Estimated grid size: {num_rows} rows x {num_cols} columns")

# Visualize detection
plt.figure(figsize=(15, 4))

plt.subplot(1, 4, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(thresh, cmap='gray')
plt.title("Thresholded")
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(detect_horizontal, cmap='gray')
plt.title("Horizontal Lines")
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(detect_vertical, cmap='gray')
plt.title("Vertical Lines")
plt.axis('off')

plt.tight_layout()
plt.show()
