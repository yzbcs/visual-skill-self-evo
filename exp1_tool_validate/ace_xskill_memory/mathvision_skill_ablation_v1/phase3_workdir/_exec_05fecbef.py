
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

# Simple threshold to get dark lines and pieces
_, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

# Use morphological operations with smaller kernels to be more robust
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
detect_horizontal = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h, iterations=1)

kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30))
detect_vertical = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v, iterations=1)

# Find contours for horizontal lines
contours_h, _ = cv2.findContours(detect_horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
h_lines_y = []
for cnt in contours_h:
    x, y, w, h = cv2.boundingRect(cnt)
    if w > 20: 
        h_lines_y.append(y + h/2)

# Find contours for vertical lines
contours_v, _ = cv2.findContours(detect_vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
v_lines_x = []
for cnt in contours_v:
    x, y, w, h = cv2.boundingRect(cnt)
    if h > 20: 
        v_lines_x.append(x + w/2)

print(f"Horizontal lines found: {len(h_lines_y)}")
print(f"Vertical lines found: {len(v_lines_x)}")

num_rows = len(h_lines_y) - 1
num_cols = len(v_lines_x) - 1
print(f"Grid dimensions: {num_rows}x{num_cols}")

# Display results
plt.figure(figsize=(15, 4))
plt.subplot(1, 5, 1); plt.imshow(image); plt.title("Original"); plt.axis('off')
plt.subplot(1, 5, 2); plt.imshow(thresh, cmap='gray'); plt.title("Threshold"); plt.axis('off')
plt.subplot(1, 5, 3); plt.imshow(detect_horizontal, cmap='gray'); plt.title("Horiz Lines"); plt.axis('off')
plt.subplot(1, 5, 4); plt.imshow(detect_vertical, cmap='gray'); plt.title("Vert Lines"); plt.axis('off')

# Create a blank image to draw detected lines
debug_img = np.zeros_like(gray)
for y in sorted(h_lines_y):
    cv2.line(debug_img, (0, int(y)), (gray.shape[1], int(y)), 255, 2)
for x in sorted(v_lines_x):
    cv2.line(debug_img, (int(x), 0), (int(x), gray.shape[0]), 255, 2)
plt.subplot(1, 5, 5); plt.imshow(debug_img, cmap='gray'); plt.title("Detected Grid"); plt.axis('off')

plt.tight_layout()
plt.show()
