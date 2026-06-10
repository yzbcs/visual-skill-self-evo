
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
h, w = img.shape[:2]
# Resize to make processing faster
scale = 0.5
img_small = cv2.resize(img, (int(w*scale), int(h*scale)))
gray = cv2.cvtColor(img_small, cv2.COLOR_RGB2GRAY)

# Threshold
_, thresh = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

# Find contours to locate dots
contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

dot_candidates = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    if perimeter == 0: continue
    circularity = 4 * np.pi * (area / (perimeter * perimeter))
    
    # Dots are small and somewhat circular. Lines are long and thin.
    # We expect 5 dots.
    # Let's collect candidates with area in a reasonable range and decent circularity.
    if 20 < area < 500 and 0.6 < circularity < 1.5:
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            dot_candidates.append((cX, cY, area))

print(f"Found {len(dot_candidates)} dot candidates.")
for i, d in enumerate(dot_candidates):
    print(f"Dot {i}: ({d[0]}, {d[1]}), Area: {d[2]}")

# Visualize detected dots on the small image
img_copy = img_small.copy()
for i, (x, y, area) in enumerate(dot_candidates):
    cv2.circle(img_copy, (x, y), 5, (255, 0, 0), -1)
    cv2.putText(img_copy, str(i), (x-10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(thresh, cmap='gray')
plt.title("Thresholded Image")
plt.subplot(1, 2, 2)
plt.imshow(img_copy)
plt.title(f"Detected {len(dot_candidates)} Dots")
plt.tight_layout()
plt.show()
