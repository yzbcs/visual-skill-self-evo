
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

# Find contours to identify individual squares
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Count contours that are likely squares (filtering noise)
square_contours = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 1000: # Filter small noise
        x, y, w, h = cv2.boundingRect(cnt)
        square_contours.append((x, y, w, h))

print(f"Number of detected square regions: {len(square_contours)}")

# Let's also visualize the bounding boxes to ensure we are counting correctly
vis_image = image.copy()
for i, (x, y, w, h) in enumerate(square_contours):
    cv2.rectangle(vis_image, (x, y), (x + w, y + h), (255, 0, 0), 2)

plt.figure(figsize=(15, 15))
plt.imshow(vis_image)
plt.title(f"Detected {len(square_contours)} squares")
plt.axis('off')
plt.tight_layout()
plt.show()
