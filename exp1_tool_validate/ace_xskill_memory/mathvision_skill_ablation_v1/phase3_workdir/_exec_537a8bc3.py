
import sys, os, pickle, json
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
import matplotlib.pyplot as plt

# Display the original image to count grid cells visually
plt.figure(figsize=(5, 5))
plt.imshow(original_image)
plt.axis('off')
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
