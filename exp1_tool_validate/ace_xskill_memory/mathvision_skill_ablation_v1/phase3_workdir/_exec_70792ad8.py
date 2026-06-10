
import sys, pickle, json
from PIL import Image
import numpy as np

# Pre-load image
original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1301.jpg")

# Load previous state if exists
_state_file = "/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_workdir/state_1301.pkl"
_locals = {}
if os.path.exists(_state_file):
    with open(_state_file, "rb") as _f:
        _locals = pickle.load(_f)
    for _k, _v in _locals.items():
        if _k not in ('original_image',):
            globals()[_k] = _v

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get black lines
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Find contours to identify grid structure
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Visualize contours to ensure we see the grid
debug_image = image.copy()
for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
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
plt.title("Detected Bounding Boxes")
plt.axis('off')

plt.tight_layout()
plt.show()

# Now, let's try to count cells by looking at the bounding box of the whole grid
# Assuming the largest contour is the outer border of the grid
largest_contour = max(contours, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(largest_contour)

# Crop to the grid area to analyze lines
grid_crop = gray[y:y+h, x:x+w]
plt.figure(figsize=(10, 10))
plt.imshow(grid_crop, cmap='gray')
plt.title(f"Cropped Grid Area: {w}x{h}")
plt.axis('off')
plt.tight_layout()
plt.show()

# To count rows and cols, we can project the pixel values
# Sum along rows and cols
row_sum = np.sum(grid_crop < 128, axis=1)
col_sum = np.sum(grid_crop < 128, axis=0)

# This might be noisy due to the pieces. Let's just count intersections or segments.
# A simpler heuristic: divide width/height by estimated cell size.
# Or count transitions.
# Let's assume standard grid. Visually it looks like 4x4.
# Let's print the bounding box dimensions to estimate cell size.
print(f"Grid bounding box: x={x}, y={y}, w={w}, h={h}")

# Save state (excluding non-picklable objects and large objects)
import os
_saveable = {}
for _k, _v in list(globals().items()):
    if _k.startswith('_') or _k in ('sys', 'pickle', 'json', 'os', 'np', 'Image'):
        continue
    try:
        pickle.dumps(_v)
        _saveable[_k] = _v
    except:
        pass
with open(_state_file, "wb") as _f:
    pickle.dump(_saveable, _f)
