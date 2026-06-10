
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q195.jpg")

# User code
import numpy as np
from PIL import Image

# Load and examine the image
img = original_image
print(f"Image size: {img.size}")
print(f"Image mode: {img.mode}")

# Convert to numpy array to analyze
arr = np.array(img)
print(f"Array shape: {arr.shape}")
