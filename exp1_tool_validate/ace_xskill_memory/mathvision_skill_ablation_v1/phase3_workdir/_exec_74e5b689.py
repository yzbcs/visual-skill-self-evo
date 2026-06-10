
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q29.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get black lines
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Morphological operations to connect nearby lines if any gaps exist
kernel = np.ones((3,3),np.uint8)
dilated_thresh = cv2.dilate(thresh, kernel, iterations=2)
eroded_thresh = cv2.erode(dilated_thresh, kernel, iterations=1)

# Find contours
contours, _ = cv2.findContours(eroded_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

square_contours = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    # Filter based on area. A single square should be a significant portion of the image.
    # The total image size is roughly 5x5 squares.
    h, w = gray.shape
    min_area = (h * w) / 60 # Approximate minimum area for one cell
    if area > min_area:
        x, y, cw, ch = cv2.boundingRect(cnt)
        # Check aspect ratio to ensure it's somewhat square-like
        aspect_ratio = cw / float(ch)
        if 0.8 < aspect_ratio < 1.2:
            square_contours.append((x, y, cw, ch))

print(f"Number of detected squares: {len(square_contours)}")

# Visualize
vis_image = image.copy()
for i, (x, y, cw, ch) in enumerate(square_contours):
    cv2.rectangle(vis_image, (x, y), (x + cw, y + ch), (255, 0, 0), 2)

plt.figure(figsize=(10, 10))
plt.imshow(vis_image)
plt.title(f"Detected {len(square_contours)} squares")
plt.axis('off')
plt.tight_layout()
plt.show()
