# Spec: Deferred frontier exploration (explorer_mode: deferred)

Status: approved design, to be implemented. Supersedes FA v5 as the proposed method.
Put this file in the package root next to CLAUDE.md and follow it.

## 0. Why (evidence from evaluations 2 and 3)

1. Baselines lose 45-67 % of run time to goals that fail; about 3/4 of those targets were
   blocked or unreachable before the robot set off. Not sending such goals was FA's one
   clearly significant win (time lost 9 % vs 45-50 %).
2. Waiting in place does not pay: 92 % of FA's passage waiting was at phantom passages;
   few real-door waits got through.
3. Giving up loses coverage: WS entered 12/15 available door rooms (by blind timer retries),
   FA v5 3/15; FA v5's early "complete" cost 10-15 points in doors and maze.
4. Inferring doors from map changes is unreliable (SLAM drift, people).
5. Early speed matters: FA reached 87-92 % of the warehouse by 300 s vs 20-48 % for WS/NF.

Design in one line: **only send goals that are reachable now; defer the rest instead of
blacklisting them, re-admit them as soon as a path appears; before finishing, sweep past the
remaining blockages.** No waiting in place, no door models, no tracking in decisions.

## 1. Scope rules

- New module `autonomous_exploration/deferred.py`, pure numpy (+ scipy if present), no ROS.
- `explore_node.py` gets a parameter `explorer_mode`: `weighted` (WS/NF/LF baselines,
  behaviour unchanged), `failure_aware` (FA v5, kept for reproducibility, unchanged),
  `deferred` (new). Do not change baseline or FA v5 behaviour.
- Common navigation stack (map cleaner, RPP, costmaps) unchanged and shared by all methods.
- New `run_trials.py` conditions:
  - `DF`: deferred, all rules on.
  - `DFNS`: deferred without the end-of-mission sweep (complete as soon as nothing is ACTIVE).
  - `DFNG`: deferred without reachability gating (unreachable targets are scored and sent like
    reachable ones; deferral only after a failure). Isolates the value of gating.

## 2. Planning map and reachability

- Use the map Nav2's global planner uses: `/global_costmap/costmap` (OccupancyGrid; 0-98
  inflated cost, 99 inscribed, 100 lethal, -1 unknown). If it is unavailable for > 5 s, fall
  back to the cleaned SLAM map inflated by the footprint's inscribed radius (0.175 m) and log
  `planning_map_fallback`.
- Traversable cell: value in [0, 98]. Unknown and >= 99 are not traversable (conservative:
  frontier cells are seen through free space).
- Each cycle (1 Hz) run ONE 8-connected Dijkstra from the robot cell (straight 1, diagonal
  sqrt 2, times resolution) over traversable cells. If the robot cell is not traversable, start
  from the nearest traversable cell within 0.4 m. This gives path length L(c) to every cell;
  L = inf means unreachable now.
- Performance target: frontier extraction + Dijkstra + scoring < 100 ms on the largest world
  grid (about 463 x 344 cells at 0.05 m).

## 3. Frontiers, regions, goal points

- Frontier extraction and clustering: reuse the existing code (speckle fill, min 12 cells,
  8-connected BFS).
- **Wall frontiers:** a cluster with > 50 % of its cells within 1 cell of an occupied cell is
  marked WALL and never targeted (log `wall_frontier` once per region).
- **Regions:** clusters are matched to persistent regions across cycles. A cluster belongs to
  an existing region if its representative cell (frontier cell nearest the centroid) is within
  1.5 m of the region's anchor; otherwise it starts a new region. Region ids are stable.
  A region with no cluster for 3 consecutive cycles is explored (closed).
- **Goal point:** among cells with L < inf and costmap value <= 50 (comfortable clearance),
  the one nearest (Euclidean) to the representative frontier cell, within 0.6 m. If none,
  the region is unreachable now (DEFERRED). Goal yaw: facing the region's centroid.
- **Score** (the original paper's rule with path length):
  `S = w_s * ln(n + 1) - w_d * L(goal)`, w_s = 1, w_d = 2 (kappa = 0.5).

## 4. Region states

| State | Meaning | Leaves the state when |
|---|---|---|
| ACTIVE | has a reachable goal point | target chosen / becomes unreachable |
| DEFERRED | no path to a goal point now | re-checked every cycle; ACTIVE as soon as a path exists (log `readmit`, reason `path_appeared`) |
| BACKOFF | controller failure (path existed, robot failed) | after 20 s x 2^(k-1), k = failures of this region, capped at 160 s; then ACTIVE/DEFERRED by reachability. Never permanent before the sweep |
| UNOBSERVABLE | reached twice (goal succeeded or robot within 0.5 m of the goal point) while >= 50 % of its cells are still frontier | only the final sweep may revisit it, once |
| WALL | wall-hugging frontier | never |

Only ACTIVE regions are scored. Ties broken by lower region id (deterministic).

## 5. Goal execution and monitoring (1 Hz)

- Selection is event-driven: choose a new target when the current goal succeeds, fails, is
  cancelled, or its region closes (frontier explored en route: cancel and reselect at once,
  log `target_explored`). No periodic re-selection, so no dithering.
- **Deferred en route:** if the current goal point has L = inf for >= 3 s continuously, cancel,
  set the region DEFERRED, log `deferred_en_route`. Not a failure.
- **Blocked by an obstacle:** if the local costmap has lethal cells within 1.0 m of the robot,
  ahead along the plan, that are free in the planning map, and the robot moved < 0.3 m in
  10 s: cancel, set the region DEFERRED for at least 10 s, log `blocked_obstacle`. Not a failure.
- **Stall:** robot moved < 0.3 m in 20 s otherwise: cancel, controller failure, BACKOFF.
- **Goal timeout:** 30 s + 6 s per metre of L(goal) at dispatch: cancel, controller failure, BACKOFF.
- **Nav2 abort:** if L(goal) = inf now: DEFERRED (not a failure); else controller failure, BACKOFF.
- After any controller failure: the existing short recovery (reverse 1.5 s).

## 6. End-of-mission sweep (DF only, not DFNS)

- **Trigger:** no ACTIVE region, but DEFERRED or BACKOFF regions exist, or UNOBSERVABLE regions
  not yet swept.
- **Check point** of a region: the reachable cell (L < inf, costmap <= 50) nearest
  (Euclidean) to its goal point / representative cell, with an unobstructed straight line
  over non-lethal cells to that cell when possible; otherwise the nearest reachable cell.
- Visit check points greedily, nearest path length first. At each: dwell 5 s (observe), then
  re-evaluate all regions. If any region is ACTIVE, leave the sweep and explore normally (the
  sweep re-triggers later if needed).
- Each region gets at most C = 2 sweep checks, at least 60 s apart. BACKOFF regions are
  re-admitted once at their check. UNOBSERVABLE regions get one check.
- **Complete** when nothing is ACTIVE and every remaining region is WALL or has used its C
  checks (or, for UNOBSERVABLE, its one check). Log `complete` with counts per state.
- DFNS: complete as soon as nothing is ACTIVE (log the counts the same way).

## 7. Unchanged pieces to reuse

Startup (wait for Nav2 ACTIVE, start-up spins), recovery motion, frontier extraction,
markers (colour by state: ACTIVE orange, chosen green, DEFERRED red, BACKOFF magenta,
UNOBSERVABLE grey, WALL dark grey), zero-velocity on shutdown.

## 8. Logging (needed for the paper)

- `decisions.csv` rows (t, event, region, state, x, y, L, score, detail) for: dispatch,
  reached, failure (+ cause), defer, deferred_en_route, blocked_obstacle, readmit (+ reason),
  backoff (+ duration), unobservable, wall_frontier, target_explored, sweep_start,
  sweep_check (+ outcome), complete.
- Keep running the existing failure classifier in log-only mode on every failed goal, for
  comparability with earlier analyses (cause in the `failure` row).
- `status.json`: add counts of each event and final region states.
- The per-run final map, path, failure snapshots and room coverage, as now.

## 9. Parameters (defaults)

| name | default |
|---|---|
| explorer_mode | weighted |
| df_size_weight / df_distance_weight | 1.0 / 2.0 |
| df_region_radius | 1.5 m |
| df_goal_search / df_goal_max_cost | 0.6 m / 50 |
| df_wall_fraction | 0.5 |
| df_backoff_base / df_backoff_cap | 20 s / 160 s |
| df_unobservable_reaches | 2 |
| df_defer_confirm | 3 s |
| df_stall_window / df_stall_move | 20 s / 0.3 m |
| df_sweep / df_sweep_checks / df_sweep_dwell / df_sweep_gap | true / 2 / 5 s / 60 s |
| df_gate | true (false = DFNG) |

## 10. Offline tests (must pass before any Gazebo run)

1. Dijkstra lengths exact on synthetic grids (straight, diagonal, unknown and lethal blocked).
2. Gating: frontier behind a closed door is DEFERRED; when the door cells become free it is
   ACTIVE in the same cycle.
3. Region identity stable under small cluster shifts (< 1.5 m); new region beyond.
4. Backoff durations 20, 40, 80, 160, 160.
5. UNOBSERVABLE after 2 reaches with the cluster persisting; not when it shrank below 50 %.
6. Wall-frontier filter on a synthetic wall strip.
7. Goal point never has costmap value > 50; none found -> DEFERRED.
8. En-route deferral cancels without a failure; stall counts as a failure.
9. Sweep: nearest-first order, <= 2 checks per region, >= 60 s apart, resumes normal mode
   on re-admission, complete condition exact; DFNS completes immediately.
10. DFNG sends an unreachable goal and defers only after its failure.
11. Deterministic (same inputs -> same decisions); performance target met.
12. `weighted` and `failure_aware` modes: no behavioural change (test their existing suites).

Break each mechanism on purpose once and confirm a test catches it.

## 11. Development protocol and freeze

- Stop final evaluation 3 gracefully (let running runs finish) when DF is ready for Gazebo.
  Archive its results; they are not used for tuning DF.
- Dev seeds 1001-1010 only. Worlds doors, maze, warehouse; dynamic. Conditions DF, DFNS, WS
  (WS rerun on the current stack for reference). 90 runs, 4 slots.
- **Freeze criteria (all):** no crash/hang; no loop runs (> 200 goals); DF median final
  coverage >= WS median - 2 points in each world; DF door rooms entered >= WS in doors;
  DF time lost to failed goals <= half of WS's; DF coverage at 300 s >= WS's.
- If a criterion fails: ONE revision round aimed at that specific failure, rerun the dev
  check, then freeze regardless. Report the failed criterion honestly.
- Freeze = git commit + tag `df-v1`, parameters recorded in CLAUDE.md. No code changes after.

## 12. Final evaluation (only after the freeze and the owner's go)

- Fresh seeds 4001-4030, never used before. All five worlds, dynamic. Every method rerun so
  comparisons are paired: DF, DFNS, DFNG, WS, NF, EL (+ FA v5 if the owner wants it in the
  paper). 6 conditions x 5 worlds x 30 = 900 runs (+150 with FA v5).
- Analysis: final aligned coverage; coverage at 300/600/900 s; time to 90 % / 95 %; time lost
  to failed goals (share of run); failure causes; rooms available vs entered; completion vs
  timeout; map accuracy; distance. Paired tests (Wilcoxon signed-rank, seeds matched) with
  Holm correction, plus Mann-Whitney for continuity with earlier reports; medians and IQRs.
- What each ablation answers: DFNG vs DF = value of gating (time lost); DFNS vs DF = value of
  the sweep (rooms entered, final coverage); DF vs WS/NF/EL = overall.
