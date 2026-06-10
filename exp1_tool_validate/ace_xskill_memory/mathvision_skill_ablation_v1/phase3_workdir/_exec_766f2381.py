
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q27.jpg")

# User code
import cv2
import numpy as np
import matplotlib.pyplot as plt
import skimage

# Load the image
image = np.array(original_image)
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

# Threshold to get the black lines and shapes
_, thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)

# Display the thresholded image to confirm the path is clear
plt.figure(figsize=(15, 10))
plt.imshow(thresh, cmap='gray')
plt.title("Thresholded Image")
plt.axis('off')
plt.tight_layout()
plt.show()
