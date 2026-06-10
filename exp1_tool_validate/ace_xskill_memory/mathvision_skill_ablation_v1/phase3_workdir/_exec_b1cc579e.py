
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q819.jpg")

# User code
import matplotlib.pyplot as plt
import cv2
import numpy as np

# Load the image
image = original_image
plt.figure(figsize=(10, 10))
plt.imshow(image)
plt.axis('off')
plt.tight_layout()
plt.show()
