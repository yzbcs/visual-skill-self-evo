# DO NOT USE — path_on_grid skill does not apply to Q739

## Reason: not an obstacle-grid path problem; it's a drawn-route length comparison

Q739 shows a parking lot grid with pre-drawn candidate routes (A, B, C, D).
The question asks: which route is the shortest?
This is a **geometric length comparison** of pre-drawn paths, NOT a
traversable-grid pathfinding problem with obstacles.

The path_on_grid skill's E3/E4 blocked-cell validation does NOT apply here
because the routes are drawn on the grid surface — they are not constrained
by obstacle avoidance in the way an obstacle-grid solver would navigate.

## What applies instead
Route-length comparison skill:
1. Measure/compare geometric length of each drawn route.
2. Count steps or grid cells traversed by each labeled route.
3. Pick the shortest (minimum steps / minimum cells).

## Why path_on_grid misleads
E3/E4 blocked-cell validation was designed for navigating around obstacles.
Applying it to Q739 causes the model to second-guess drawn routes as if they
were obstacle-avoiding BFS solutions, leading to wrong answer selection.

## Classification
- type: route_length_comparison
- convertible: false for path_on_grid skill
- correct framing: geometric length of pre-drawn routes
- prior misclassification: treated as obstacle-grid route validation
