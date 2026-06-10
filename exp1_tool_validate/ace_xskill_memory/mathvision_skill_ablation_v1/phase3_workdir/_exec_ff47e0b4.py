
import sys, os, json
from PIL import Image
import numpy as np

original_image = Image.open("/home/sun/image_skill_thinker/exp1_tool_validate/ace_xskill_memory/mathvision_skill_ablation_v1/phase3_images/q1813.jpg")

# User code
def solve_grid():
    # Define the grid size
    n = 4
    
    # Define the target set for rows and columns
    targets = {'B', 'R', 'G', 'Y'}
    
    # Initial grid state (0 represents empty)
    # Row 0: B, ., ., .
    # Row 1: R, B, ., .
    # Row 2: ., G, ., .
    # Row 3: ., Y, ., .
    grid = [
        ['B', None, None, None],
        ['R', 'B', None, None],
        [None, 'G', None, None],
        [None, 'Y', None, None]
    ]
    
    solutions = []
    
    def is_valid(r, c, val):
        # Check row
        if val in grid[r]:
            return False
        # Check column
        for i in range(n):
            if grid[i][c] == val:
                return False
        return True

    def solve(idx):
        # Base case: if we've filled all cells
        if idx == n * n:
            solutions.append([row[:] for row in grid])
            return
        
        r = idx // n
        c = idx % n
        
        # If cell is already filled, move to next
        if grid[r][c] is not None:
            solve(idx + 1)
            return
        
        # Try filling with each possible value
        for val in targets:
            if is_valid(r, c, val):
                grid[r][c] = val
                solve(idx + 1)
                grid[r][c] = None # Backtrack
    
    solve(0)
    return len(solutions), solutions

count, sols = solve_grid()
print(f"Number of solutions: {count}")
# print("Solutions:")
# for s in sols:
#     for row in s:
#         print(row)
#     print("---")
