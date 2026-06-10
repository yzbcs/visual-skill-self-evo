# Skill: Die Orientation Path Following

## When to Use
Trigger this skill when:
- A die is rolled along a path of squares
- The question asks how many times the die must traverse the path to return to its initial orientation
- The die has distinct faces (e.g., numbered or colored dots)

## Die State Representation
A die has 6 faces: Top, Bottom, North, South, East, West.
At any moment, the die state is which face number is in each position.

## Direction-Driven State Transitions
When the die rolls one step in a direction, exactly 4 positions change:

- Roll **North** (upward):   old_North → Bottom, Top → North, Bottom → South, South → Top
- Roll **South** (downward): old_South → Bottom, Top → South, Bottom → North, North → Top
- Roll **East** (rightward):  old_East → Bottom, Top → East, Bottom → West, West → Top
- Roll **West** (leftward):   old_West → Bottom, Top → West, Bottom → East, East → Top

Each roll swaps Top↔direction, Bottom↔opposite(direction).

## Code Template
Use `code_interpreter` to simulate die rolling:

```python
# original_image is pre-loaded (for visual reference)

# Die state: {top, bottom, north, south, east, west}
def make_state(top, bottom, north, south, east, west):
    return {'T': top, 'B': bottom, 'N': north, 'S': south, 'E': east, 'W': west}

def roll(state, direction):
    """Roll die one step in given direction. Returns new state."""
    s = state.copy()
    if direction == 'N':
        return make_state(s['S'], s['N'], s['T'], s['B'], s['E'], s['W'])
    elif direction == 'S':
        return make_state(s['N'], s['S'], s['B'], s['T'], s['E'], s['W'])
    elif direction == 'E':
        return make_state(s['W'], s['E'], s['N'], s['S'], s['T'], s['B'])
    elif direction == 'W':
        return make_state(s['E'], s['W'], s['N'], s['S'], s['B'], s['T'])
    return s

# Example: define path from image
# Adjust these based on the actual image:
initial_state = make_state(top=1, bottom=6, north=2, south=5, east=3, west=4)
path = ['E', 'E', 'S']  # Read from image: sequence of directions

# Apply one traversal
state = initial_state
for d in path:
    state = roll(state, d)

after_one = state
print(f"After one traversal: {after_one}")

# Find minimum n such that n traversals return to initial
state = initial_state
for n in range(1, 25):
    for d in path:
        state = roll(state, d)
    if state == initial_state:
        print(f"Returns to initial after {n} traversals")
        break
else:
    print("Did not return within 24 traversals")
```

## Workflow
1. Identify the path shape from the image: sequence of steps (N/S/E/W).
2. Determine the initial die state (which face is Top, which is North, etc.).
3. Simulate using the code template above.
4. The answer is the smallest n where n traversals return to initial state.

## What to Avoid
- Confusing "turning" with rotation in place — turns are just the next step's direction changing
- Only tracking the top face — all 6 positions must return to initial
- Assuming a fixed path without counting from the image

## Output Policy
ANSWER: <your answer>
Reason: <short justification>
