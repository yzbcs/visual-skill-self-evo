# Evidence Index for path_on_grid_v0 Experiences

## E1: King moves require all 8 directions and the right coordinate mode

**Source:** step25a_grid_path_extraction.py + step25a_summary.json (Q1301 holdout failure); Phase 1 C/D debug trace

- **Q1301 extraction results (3/3 rounds):** allowed_moves extracted as `["right", "down", "down_right"]` instead of full 8-directional king moves
- **Symptom:** solver returned a wrong count (non-zero) for all 3 rounds; the count was not the correct shortest-path count
- **Root cause:** VLM saw "king can move to any adjacent square" but only captured monotone subset (right, down, diagonal-down-right), missing 5 other king directions
- **Phase 1 debug addendum:** the first adapted skill also used the wrong coordinate framing: it told the model to count nodes/intersections, while Q1301 asks about movement from square to square. The updated skill requires an explicit `coordinate_mode` gate before solving.
- **Evidence file:** `/results/grid_path_extraction_25a/step25a_summary.json` — Q1301 match_n=0/3

## E2: path_set='all' vs 'shortest' mismatch

**Source:** step25a2b_full.log + step25a_summary.json

- **Q1301:** task asks "minimum number of moves" → requires path_set='shortest'; extraction used 'shortest' but wrong allowed_moves (E1), so even correct path_set semantics failed
- **Q92:** task asks "how many paths" (all paths) → path_set='all' was correct; extraction succeeded 3/3 rounds without a shortest-path mismatch
- **Contrast:** step25b Q739 asks "identify shortest route" (route matching, not pure count) — requires path_set='shortest' plus candidate_routes validation

## E3: Start position in blocked_cells

**Source:** step25b_grid_path_transfer.py + step25b_summary.json (Q739 extraction)

- **Q739 round 1 extraction:** start=[3,1], blocked_cells included `[[1,1],[1,2],[1,3],[2,1],[2,2],[2,3],[3,1],[3,2],[3,3]]` — note [3,1] appears in both start and blocked_cells simultaneously
- **Symptom:** check_q739() computed bfs_shortest=null because start was immediately blocked; all 4 candidate routes reported length=5 but were actually invalid due to blocked cells on the routes
- **Evidence file:** `/results/grid_path_extraction_25b/step25b_summary.json` — Q739: bfs_shortest=null, q739_match=0/3

## E4: Route-option questions require per-route validation

**Source:** step25b_grid_path_transfer.py (Q739 check_q739 function) + later re-analysis

- **Q739 structure (initial classification):** parking lot with S→F movement, 4 candidate routes labeled A/B/C/D; question asks "which route is the shortest?"
- **Initial failure mode:** extraction produced candidate_routes with all routes length=5, but some routes passed through blocked cells. The check_q739() function computed route lengths assuming all listed cells were valid, but did not cross-check against blocked_cells
- **Re-analysis finding:** Q739 is NOT an obstacle-grid path problem. The routes are pre-drawn on the grid surface and the question asks for geometric length comparison, not obstacle-avoiding navigation. E3/E4 blocked-cell validation is the WRONG tool for this question type — applying it leads to wrong answer selection. See NEG_E4.
- **Contrast with Q92:** Q92 has no candidate_routes; just pure path counting
- **Evidence:** step25b_summary.json shows predicted_route="A" (first alphabetically among ties) but wrong route selected; all 4 routes reported same length 5 due to not filtering blocked-cell violations

## NEG_E4: Obstacle-grid skill mis-applied to drawn-route length comparison

**Source:** Visual ablation Phase 1 (Q739 C vs D) — after skill fix

- **Observation:** When Q739 was treated as an obstacle-grid problem with E3/E4 injected, the model produced wrong answers. The E3/E4 blocked-cell validation framework does not apply to questions that ask for geometric length comparison of pre-drawn routes.
- **Correct framing for Q739:** count grid cells or steps along each pre-drawn route A/B/C/D, pick the shortest — no blocked-cell validation needed.
- **Lesson:** E3/E4 are gated experiences for true obstacle-grid path problems only. They should not be activated for route-length comparison or drawn-route questions.

## E5: Grid image visibility is insufficient; question text must ask about paths/movement

**Source:** step24_path_on_grid_preflight.py (ANNOTATIONS classification)

- **Preflight audit of MathVision-Mini:** 67 keyword hits for "path/graph/arrow", manually classified into convertible vs. non-convertible
- **Convertible (10):** Q92, Q1301, Q295, Q1335, Q739, Q33, Q117, Q78, Q537, Q767 — all explicitly ask about network paths, routes, movement, or connectivity
- **Not convertible (4):** Q118 (coloring+connectivity, not pure path), Q293 (grid coloring), Q210 (collinear points, not network graph), Q675 (missing hexagon pattern, not algorithmic path)
- **Key insight:** Q118 has a graph (islands and bridges) but asks about graph coloring to enable walking, not path counting — different task type
- **Evidence file:** `/results/path_on_grid_preflight/step24_preflight.json` — n_convertible=10, n_not_convertible=4, annotations field shows rejection reasons for non-convertible QIDs
