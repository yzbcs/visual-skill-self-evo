
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1709.jpg")

# User code
# Define the knowns and unknowns
# Grid layout:
# [A, 4, B, x]
# [3, C, 8, D]
# Available numbers: {1, 2, 5, 6, 7}

# Constraints:
# 1. Each row sums to 18 (Total sum 36 / 2 rows)
# 2. Each column sums to 9 (Total sum 36 / 4 columns)

# Calculate column sums first to find A, B, C
# Col 1: A + 3 = 9 => A = 6
A = 9 - 3
print(f"A = {A}")

# Col 2: 4 + C = 9 => C = 5
C = 9 - 4
print(f"C = {C}")

# Col 3: B + 8 = 9 => B = 1
B = 9 - 8
print(f"B = {B}")

# Now use Row 1 sum to find x
# Row 1: A + 4 + B + x = 18
# x = 18 - (A + 4 + B)
x = 18 - (A + 4 + B)
print(f"x (shaded box) = {x}")

# Verify Row 2 sum to find D and check consistency
# Row 2: 3 + C + 8 + D = 18
# D = 18 - (3 + C + 8)
D = 18 - (3 + C + 8)
print(f"D = {D}")

# Check if all numbers are distinct and from the allowed set
used_numbers = [A, 4, B, x, 3, C, 8, D]
allowed_set = {1, 2, 3, 4, 5, 6, 7, 8}
is_valid = sorted(used_numbers) == sorted(list(allowed_set))
print(f"Used numbers: {used_numbers}")
print(f"Is valid permutation: {is_valid}")
