
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q526.jpg")

# User code
import matplotlib.pyplot as plt
import numpy as np

# Load the image
image = original_image
# Convert to a format that might be easier to handle if needed, but PIL should work
# Let's just display it first to see what we are dealing with
plt.figure(figsize=(10, 15))
plt.imshow(image)
plt.axis('off')
plt.tight_layout()
plt.show()

# Get image dimensions
print(f"Image size: {image.size}")
