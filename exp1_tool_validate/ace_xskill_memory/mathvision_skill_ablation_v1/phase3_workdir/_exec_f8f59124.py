
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1781.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
img = np.array(original_image)
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# Threshold to find dark elements
_, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

# Morphological operations to separate dots from lines if they are connected
kernel = np.ones((3,3),np.uint8)
dilated_thresh = cv2.dilate(thresh, kernel, iterations=2)
eroded_thresh = cv2.erode(dilated_thresh, kernel, iterations=1)

# Find contours
contours, _ = cv2.findContours(eroded_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

dots = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    # Dots should have significant area compared to thin lines
    # Lines might be broken or thickened, but dots are compact.
    # Let's collect all contours with area > some threshold and inspect.
    if area > 50: 
        x, y, w, h = cv2.boundingRect(cnt)
        dots.append((x, y, w, h, area))

print(f"Found {len(dots)} potential objects.")
for i, d in enumerate(dots):
    print(f"Object {i}: pos={d[:2]}, size={d[2:]}, area={d[4]}")

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(thresh, cmap='gray')
plt.title("Original Threshold")
plt.subplot(1, 2, 2)
plt.imshow(eroded_thresh, cmap='gray')
plt.title("Morphologically Processed")
plt.tight_layout()
plt.show()
