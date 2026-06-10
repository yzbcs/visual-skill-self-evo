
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

# The grid lines are black on white background
# Threshold to get dark lines
_, binary = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

# Get image dimensions
h, w = binary.shape
print(f"Image dimensions: {h}x{w}")

# Project to x and y axes
row_sum = np.sum(binary > 0, axis=1)
col_sum = np.sum(binary > 0, axis=0)

# Find peaks in the projection profiles
def find_peaks(arr):
    # Simple peak finding - look for regions where sum is high
    peaks = []
    i = 0
    while i < len(arr):
        if arr[i] > 0:
            start = i
            while i < len(arr) and arr[i] > 0:
                i += 1
            end = i - 1
            peaks.append((start, end))
        else:
            i += 1
    return peaks

row_peaks = find_peaks(row_sum)
col_peaks = find_peaks(col_sum)

print(f"Number of horizontal line segments: {len(row_peaks)}")
print(f"Number of vertical line segments: {len(col_peaks)}")
print(f"Row peaks: {row_peaks}")
print(f"Col peaks: {col_peaks}")

# Calculate grid size
num_rows = len(row_peaks) - 1
num_cols = len(col_peaks) - 1

print(f"Grid size: {num_rows} rows x {num_cols} columns")

# Visualize
plt.figure(figsize=(15, 4))

plt.subplot(1, 4, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(binary, cmap='gray')
plt.title("Binary (Lines)")
plt.axis('off')

plt.subplot(1, 4, 3)
plt.plot(row_sum)
plt.title(f"Row Projection ({len(row_peaks)} lines)")
plt.xlabel("Row")
plt.ylabel("Sum")

plt.subplot(1, 4, 4)
plt.plot(col_sum)
plt.title(f"Col Projection ({len(col_peaks)} lines)")
plt.xlabel("Col")
plt.ylabel("Sum")

plt.tight_layout()
plt.show()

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
