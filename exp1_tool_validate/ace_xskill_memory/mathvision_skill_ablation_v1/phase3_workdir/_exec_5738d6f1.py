
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1813.jpg")

# User code
count, sols = solve_grid()
print(f"Number of solutions: {count}")
for i, s in enumerate(sols):
    print(f"Solution {i+1}:")
    for row in s:
        print(row)
    print("---")
