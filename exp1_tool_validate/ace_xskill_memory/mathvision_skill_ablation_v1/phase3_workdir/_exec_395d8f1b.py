
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q819.jpg")

# User code
import matplotlib.pyplot as plt
# Display the image to analyze it visually
plt.figure(figsize=(10, 12))
plt.imshow(original_image)
plt.axis('off')
plt.tight_layout()
plt.show()
