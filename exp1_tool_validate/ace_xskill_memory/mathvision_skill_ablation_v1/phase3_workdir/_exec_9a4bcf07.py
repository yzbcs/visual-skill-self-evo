
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q526.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt
import PIL.Image

# Load the image
image = image_clue[0]
image_np = np.array(image)

# Convert to grayscale and threshold to find the grid lines
gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
# The background is white, lines are dark.
# Let's threshold to separate the black lines from the white background.
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Find contours to detect the individual squares
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Collect bounding boxes of potential squares
squares = []
for contour in contours:
    area = cv2.contourArea(contour)
    # Filter based on area to avoid noise and the large outer border if any
    # Let's inspect the areas first.
    if 500 < area < 10000: # Adjust thresholds as needed
        x, y, w, h = cv2.boundingRect(contour)
        # Check aspect ratio to ensure it's somewhat square-like
        if 0.8 < w/h < 1.2:
            squares.append((x, y, w, h))

print(f"Number of detected squares: {len(squares)}")
for i, sq in enumerate(squares):
    print(f"Square {i}: {sq}")

# Visualize the detected squares to confirm
vis_image = image_np.copy()
for i, (x, y, w, h) in enumerate(squares):
    cv2.rectangle(vis_image, (x, y), (x + w, y + h), (255, 0, 0), 2)

plt.figure(figsize=(15, 15))
plt.imshow(vis_image)
plt.axis('off')
plt.tight_layout()
plt.show()
