
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1813.jpg")

# User code
def solve_grid():
    n = 4
    targets = {'B', 'R', 'G', 'Y'}
    
    # Initial grid state
    grid = [
        ['B', None, None, None],
        ['R', 'B', None, None],
        [None, 'G', None, None],
        [None, 'Y', None, None]
    ]
    
    solutions = []
    
    def is_valid(r, c, val):
        if val in grid[r]:
            return False
        for i in range(n):
            if grid[i][c] == val:
                return False
        return True

    def solve(idx):
        if idx == n * n:
            solutions.append([row[:] for row in grid])
            return
        
        r = idx // n
        c = idx % n
        
        if grid[r][c] is not None:
            solve(idx + 1)
            return
        
        for val in sorted(targets): # Sort for consistent ordering
            if is_valid(r, c, val):
                grid[r][c] = val
                solve(idx + 1)
                grid[r][c] = None
    
    solve(0)
    return len(solutions), solutions

count, sols = solve_grid()
print(f"Total number of ways: {count}")
for i, s in enumerate(sols):
    print(f"\nSolution {i+1}:")
    for row in s:
        print(row)
