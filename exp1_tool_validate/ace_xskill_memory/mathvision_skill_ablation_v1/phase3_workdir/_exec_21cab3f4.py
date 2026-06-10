
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1781.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get black elements
_, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

# Find contours to detect dots (cities)
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

dots = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    # Filter for dot-like shapes (small area, circular)
    # The lines are thin, dots are thicker blobs.
    # Let's approximate shape and size.
    perimeter = cv2.arcLength(cnt, True)
    if perimeter == 0: continue
    circularity = 4 * np.pi * (area / (perimeter * perimeter))
    
    # Heuristic: Dots are somewhat circular and have a certain size range.
    # Lines are long and thin.
    if 50 < area < 500 and 0.5 < circularity < 1.5: # Adjust thresholds as needed
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            dots.append((cX, cY))

print(f"Detected {len(dots)} dots.")

# Now, let's try to count edges.
# Since line detection can be noisy with intersections, and we know n=5 (from visual inspection),
# let's just display the thresholded image to manually verify the count if needed, 
# or try skeletonization to count lines.
# But actually, let's just show the detected dots on the image to confirm n.

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(thresh, cmap='gray')
plt.title("Thresholded Image")
plt.axis('off')

# Create a copy to draw dots
image_copy = image.copy()
for i, (x, y) in enumerate(dots):
    cv2.circle(image_copy, (x, y), 10, (255, 0, 0), -1)
    # Put text label
    cv2.putText(image_copy, str(i), (x-10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

plt.subplot(1, 3, 3)
plt.imshow(image_copy)
plt.title(f"Detected {len(dots)} Cities")
plt.axis('off')

plt.tight_layout()
plt.show()
