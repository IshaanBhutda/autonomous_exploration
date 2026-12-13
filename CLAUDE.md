# Project handoff: failure-aware frontier exploration (ROS 2 Humble, Gazebo Classic 11)

Owner: Ishaan (final-year Mechatronics, VIT Chennai). Goal: a journal paper. The first version
was desk-rejected by JINT ("no new problem, static environment only, too few experiments");
the plan is to resubmit to JINT as a new manuscript, RAS as fallback.

## Paper framing (decided)
Problem: frontier explorers cannot tell WHY a navigation goal failed (temporarily blocked by a
door/person, geometrically unreachable, or controller failure), so they blacklist on a timer and
either waste time on dead ends or abandon reachable areas. Contributions:
1. failure classification from the map + live lidar at failure time;
2. online prediction of when blockages clear (two-state Markov model per passage, Gamma priors,
   learned only from observation; Kalman tracking of moving obstacles);
3. wait-aware selection S = w_s ln(n+1) - w_d (d + v_bar W): the old break-even rule plus a
   waiting term;
4. (Phase 3) a policy that adapts the weights during a run, trained in a fast 2D simulator on
   procedurally generated maps, tested in Gazebo on unseen worlds;
5. evaluation in 5 worlds, static + dynamic, vs NF, WS (old method) and explore_lite.

## Layout
- `autonomous_exploration/explore_node.py`: the explorer. `failure_aware: true` = FA mode;
  false = WS baseline (unchanged behaviour; classifier still logs failure causes).
- `autonomous_exploration/failure_aware.py`: pure numpy, no ROS. Current/optimistic/live
  reachability, passages (CTMC), tracker, `assess`, `classify_failure`, `safe_goal`.
- `autonomous_exploration/dynamics_node.py` + `dynamics_model.py`: moving people/forklifts
  (random walk on route graphs, stop + turn back for the robot) and doors (exponential
  open/closed times), seeded; uses Gazebo get/set_entity_state.
- `tools/generate_worlds.py` -> `worlds/*.world`, `scenarios/*.yaml`; `tools/check_worlds.py`
  verifies layouts (run after any world change). Worlds: office, maze, hall, doors, warehouse.
- `tools/run_trials.py`: batch runner (conditions NF, LF, WS, WSNE, K025, K1, K2, EL, FA;
  `--world --start --dynamic --seed-base --runs`). Holds a lock: only one batch per machine.
- `tools/trial_logger.py`, `tools/analyze_trials.py`.
- Per run: `runs/<world>_<static|dynamic>_s<k>/<COND>_NN/{status.json, series.csv,
  decisions.csv, dynamics_events.csv, dynamics_poses.csv, launch.log}`.
- Nav2: `config/nav2_params.yaml` uses the rotation shim around DWB (needs
  ros-humble-nav2-rotation-shim-controller); `nav2_params_dwb.yaml` is the fallback.
  Square footprint 0.35 m; global costmap = static + inflation only (0.55 m, scale 3).

## Rules
- NEVER start trials while a batch is running: check `pgrep -af "run_trials|gzserver"` first.
  Two simulations share ROS topics and corrupt each other (this already ruined one night).
  EXCEPTION (1 Dec): `run_trials.py --slot N` (0-9) runs an isolated batch: ROS_DOMAIN_ID
  30+N, GAZEBO_MASTER_URI port 11346+N, env marker AE_SLOT=N on every child; its cleanup
  kills only processes carrying its marker and leaves /dev/shm alone. Batches with
  DIFFERENT slots may run together (shared lock on the machine lock + exclusive slot lock); a
  batch WITHOUT --slot still excludes everything (its cleanup pkills all simulations).
  16 cores: 4 slots at once = load ~5. Example: ~/ctrl_parallel.sh. Several slots may
  write into the same --out folder if they run different --first/--runs ranges
  (pre-create summary.csv's header to avoid a race).
- Do not rebuild/replace the package while a batch is running.
- In wait loops, never use `pgrep -f "<pattern>"` from a shell whose own command line contains
  that pattern: it matches itself and waits forever (cost an hour on 28 Nov). Wait on a PID
  (`tail --pid=N -f /dev/null`) or use `ps -eo pid,args | grep "[r]un_trials"`.
- run_trials kills leftovers with `pkill -f` on KILL_PATTERNS (incl. 'gzserver'): a wrapper
  shell whose command line contains such a word (e.g. a `pgrep -x gzserver` loop) gets killed
  at the start of a run, so later steps never run (30 Nov). Put multi-step batches in a script
  file (bash ~/x.sh) instead of an inline loop.
- Baseline behaviour (WS/NF/LF) must not change; FA-only changes go behind `failure_aware`.
- After changing worlds: `python3 tools/generate_worlds.py && python3 tools/check_worlds.py`.
- Same seeds for every method (run i uses seed_base + i, default 1000 + i).
- Seeds 1001-1010 (doors) are DEVELOPMENT ONLY: tune on them, never report them. Paper
  results use fresh seeds 2001-2030 (`--seed-base 2000 --runs 30`) on all 5 worlds, run
  once after the code is frozen.

## Status (27 Nov 2026)
- Phase 0 (literature, problem) done. Phase 1 (worlds, dynamics, tooling) done.
- Phase 2 (FA) implemented and iterated in Gazebo: footprint, rotation shim, slippery walls,
  lower wheel torque (flipping), live-scan clearing of stale SLAM marks, trail passages,
  pre-emption of blocked goals, stall cancel (0.3 m / 15 s), safe goal points (0.35 m
  clearance), recent-obstacle memory in classification, 1.5 m failure regions, final retry pass.
- Batch running on 27 Nov evening: doors world, dynamic, FA then WS, NF, EL x 10 (seeds
  1001-1010), log in `tools/overnight.log`. The FA runs in it used the code BEFORE the latest
  fixes (results: 7/10 complete in 860-1190 s, 3 timeouts, run 4 stopped at a quarter of the
  map). After the batch: move FA_* to ~/fa_v1, drop FA rows from summary.csv, install the
  newest package, rerun FA x 10 on the same seeds.
- The newest code (the 4 fixes) was NOT in src/ on 27 Nov; it is staged in ~/ae_new (from
  ~/Downloads/autonomous_exploration_phase2.zip). ~/fa_rerun.sh (log ~/fa_rerun.log) waits for
  the batch, then archives FA v1, swaps ~/ae_new into src/ (old src backed up to
  ~/ae_src_backup_*), builds and reruns FA x10. It aborts unchanged if WS/NF/EL < 10 runs.
- 28 Nov: FA v2 (the zip) did worse: 4/10 done. safe_goal parks the robot where it can't see
  a frontier near (12.3, 0.6), so it loops on "reached" (seeds 1002/3/7/9); stall cancel
  counted waits beside people as failures (1004/5/8). v2 runs in ~/fa_v2. FA v3 adds
  "unobservable" (region reached 2x and frontier persists -> exclude) and blames stalls with
  a confirmed track within 1.5 m on blocked_obstacle (no failure); stall rule 0.3 m / 20 s.
  FA v3 (runs in ~/fa_v3): loops gone, but 1004/1005/1007 finished early at 28-48 %
  coverage: a door closed since the start is never seen open, so it looks like wall and the
  frontiers beyond it are rejected without a goal ever being sent (final pass needs failures).
  FA v4: logs every rejection once ('reject' rows: geometric / given_up / no_safe_goal) and,
  before finishing, waits fa_final_check_wait (default 2 x fa_prior_blocked = 60 s) next to
  each untried rejected frontier ('final_check' rows). FA v4 rerun started 28 Nov 19:10,
  log ~/fa_v4.log. v4 fixed the early finishes (1004/1005 now >100 % coverage) but 1007
  deadlocked: robot and person stop for each other, 62 blocked_obstacle cancels.
- FA v5: 3 consecutive blocked_obstacle cancels on one region (1.5 m) -> temporary exclusion
  (record_failure(count=False), 'give_up_obstacle' row); reset when the region is reached.
  ~/fa_v5.sh (log ~/fa_v5.log) waits for v4, archives it to ~/fa_v4, builds, reruns FA x10.
- FA v5 (runs in ~/fa_v5): deadlock fixed, but final checks ate the rest of the run after the
  map was done (5 of 7 timeouts). FA v6: final checks get a total budget fa_final_check_budget
  (default 2 x wait = 120 s, driving included) and only frontiers >= fa_final_check_min_len
  (0.7 m = footprint + clearance) are checked. FA v6 rerun started 29 Nov 03:35, ~/fa_v6.log.
- FA v6 (29 Nov): 7/10 complete but median coverage 71 % of ground truth; budget cut final
  checks short (1003/1004/1005 early finish again). NO FA version differs significantly from
  another (coverage MWU p 0.08-0.79, Kruskal-Wallis v1-v6 p=0.09); same seed is not
  reproducible (seed 1010 planner failures 0 / 529 / 9 in v4 / v5 / v6). Stop judging fixes on
  10 Gazebo runs. Noise-floor test: v6 code x3 on seed 1001 -> runs/doors_dynamic_noise_r{1,2,3},
  log ~/noise_floor.log (started 29 Nov 06:50).
  RESULT: same code + seed 1001, 3 repeats: complete 457 s / timeout / complete 982 s
  (batch run: timeout); failed goals 2 / 35 / 8; Nav2 no-path 1 / 424 / 96; coverage 72 / 62
  / 68 %. Runs diverge by the 2nd goal (SLAM / ROS timing), not from our code; dynamics stay
  in step (+-0.2 s). Coverage SD ~15-22 points -> ~24 runs/method to detect 15 points,
  ~54 for 10 points (80 % power). Seeds pair the world, not the run.
- Offline tests (29 Nov): `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest test -q
  -p no:cacheprovider` (env var: a user-installed anyio plugin breaks pytest 6.2). 36 tests:
  test/test_failure_aware.py (scenarios: doors, narrow gap, person, CTMC, tracker, safe_goal,
  final check; mutation-checked) and test/test_analyze_failures.py. Every FA change must pass.
- Classifier accuracy: failure/preempt rows now carry robot=(x;y);goal=(x;y) (log only, all
  modes). tools/analyze_failures.py <run folders> labels each failure from world geometry +
  dynamics_poses.csv (window 0 and 10 s) and prints a confusion matrix. Runs before 29 Nov
  have no robot pose and are skipped. Check run: runs/doors_dynamic_check (WS, seed 1001).
- Seeds 1006/1010: hundreds of Nav2 "failed to generate a valid path" (and worldToMap failed)
  for goals the explorer thinks reachable -> stall cancels. Baselines hit it too (WS 609/552).
  Root cause NOT confirmed; suspect Nav2's static-layer map (stale marks of people/doors)
  disagreeing with FA's live-scan-cleared map.
- B1 (29 Nov, FA only): before each frontier goal, ComputePathToPose on Nav2's own costmap
  (fa_plan_check, default on). No path -> 'reject','no_nav2_path' row, 30 s exclusion, goal
  not sent; fa_plan_reject_limit (3) refusals in a region (1.5 m) = one counted failure; reset
  when the region is reached / on the final pass. Planner silent > fa_plan_check_timeout (5 s)
  -> 'plan_check','timeout' row, goal sent anyway. v6 code backed up at
  ~/explore_node_v6_backup.py. Check run: runs/doors_dynamic_b1check (FA, seed 1010),
  log ~/b1_check.log.
  RESULT: timeout, 64 % coverage, 2 failed goals, 38 planner refusals. From t~740 to 1500 the
  robot sat at (17.4, 7.2) (0.25 m from a wall, after staging next to a person) and Nav2
  refused EVERY goal from there, incl. ones truly reachable with all doors closed -> start-side
  problem (robot boxed in on Nav2's costmap), not goal-side. Staging goals are not checked and
  failed staging goals are never counted, so FA re-staged to (7.58, 2.63) every ~30 s (196
  planner failures). B1 alone does not fix 1006/1010; proposed B1b: N refusals of distinct
  goals from one pose -> start-pose recovery (clear costmap + move to the highest-clearance
  free cell nearby), and plan-check / count staging goals too.
- B1b (29 Nov, FA only): note_refusal(): a plan-check refusal, or a goal ABORTED with the
  robot moved < 0.2 m, is a "start refusal". fa_stuck_refusals (3) different goals (> 1 m
  apart) refused from one spot (0.5 m) within 120 s -> 'stuck' row; clear global + local
  costmaps; FailureAware.escape_point() (most clearance within 1 m, straight line keeps the
  robot radius clear, None if not clearly better) -> turn + drive at 0.1 m/s ('escape_turn',
  'escape_drive' motions; stops if lidar < 0.25 m ahead); no point -> back up. Failed
  waiting-spot goals counted per target: fa_stage_fail_limit (2) -> 'give_up_stage' row,
  30 s exclusion. Staging goals are NOT plan-checked (an abort is the same signal). 44 tests.
  Check run: runs/doors_dynamic_b1bcheck (FA, seed 1010), log ~/b1b_check.log.
  RESULT: complete at 1227 s but only 38 % coverage, 40 m driven; 77 refusals, 22 'stuck'
  rows (13 escapes of 0.15-0.38 m, 9 back-ups), none helped. 95 of 99 refusal/stuck rows had
  the robot in the north rooms (y > 7.7) behind door_n0/door_n1 while the door was truly
  OPEN (64) or the robot was boxed in by n1 open/n0 closed. => B1b's premise is wrong: it is
  not the start pose. Best explanation: SLAM keeps the closed-door marks after the door opens;
  Nav2's global costmap is static layer only, so the doorway stays lethal for Nav2, while FA
  (live-scan clearing) sees it open. Escape motions can't fix that. Not confirmed by recording
  /map or the costmap yet. Decision pending: fix the costmap feed (FA-only or all methods).
- Since then: escape OFF by default (fa_stuck_refusals 0; the staging-fail limit and B1 plan
  check stay on). fa_dump_refusals (default on, FA only): each planner refusal saves
  <run>/refusals/rNNN.npz (Nav2 global costmap, SLAM map, FA occ/recent/live, robot, goal).
  tools/analyze_refusals.py <run dirs> labels each refusal start_enclosed / goal_lethal /
  door_closed_true / stale_door:<name> / other / reachable, with doorway cell stats while the
  door is truly open. Check run: runs/doors_dynamic_costmapcheck (FA, seed 1010),
  log ~/costmap_check.log.
  RESULT (29 Nov): complete 1142 s, 71 % coverage, only 4 refusals this time (run diverged).
  3 of 4 = start_in_lethal:stale at robot (16.63, 6.83): SLAM holds an L-shaped outline of
  person_1 (0.45 m box, there until t=416) 0.1 m from the robot centre, truly free space; its
  inflation makes the robot's cell inscribed in Nav2's costmap, so NavFn cannot leave it
  (preceded by a 'stalled' pre-empt at 434). Same dump: SLAM still has the CLOSED door_s2
  rectangle across the doorway while the door is truly open (FA's view had cleared ~half).
  => ROOT CAUSE CONFIRMED: stale SLAM marks (people, doors) in Nav2's static-only global
  costmap; FA's live-scan view disagrees.
- MAP CLEANER (30 Nov, ALL methods, user's decision): new node map_cleaner
  (autonomous_exploration/map_cleaner.py + map_cleaner_node.py, started by explore.launch.py
  for every explorer incl. explore_lite). /map + /scan -> /map_clean: SLAM map with an
  occupied cell set free iff the lidar has seen through it (or the robot stood on it, 0.2 m)
  more recently than a beam ended in/next to it. Never adds marks; unknown stays unknown.
  Nav2 global static_layer map_topic: /map_clean (nav2_params.yaml and _dwb). Frontier
  detection (ours and EL) still uses /map. test/test_map_cleaner.py (6 tests, 51 total).
  => Nav2 behaviour changed for every method: ALL earlier runs (WS/NF/EL/FA v1-v6) are on the
  old setup and are not comparable with runs from now on; rerun baselines too.
  Check: runs/doors_dynamic_cleancheck (WS then FA, seed 1010), log ~/clean_check.log.
  RESULT: Nav2 "no valid path" WS 43 (was 552 on this seed), FA 1 (was 0-529). WS complete
  789 s, 58 % coverage, 13 failed goals; FA complete 813 s, 68 %, 1 failed goal, 1 refusal
  (label 'reachable', at t~19 s startup). /map_clean has 1 subscriber (global costmap),
  cleaner logged 84-176 stale cells removed. First WS startup hung at "Configuring
  controller_server" (old flake: 4 of 5 earlier launch_failed logs; retry worked).
  Open: both finish at 58-68 % ("complete" with frontiers rejected geometric / no_safe_goal).
- Coverage analysis (30 Nov, cleancheck runs, no new sim). doors world = corridor + open-plan
  area (123 m^2, no doors) + 4 door rooms of ~30 m^2: SE via door_s2, NW via door_n0,
  N-mid via door_n1; NE room is open to the corridor. The gap is WHOLE ROOMS never entered:
  WS entered none of the door rooms (58 %); FA missed SE + NW = 59 m^2 ~ 28 % (68 %).
  Doors were open often (door_s2 open 400-500 s and 592-724 s; door_n0 six times).
  * FA NW room: frontier points (2.27, 7.67), (2.22, 7.78), (1.59, 7.9) rejected 'geometric'
    (t = 65, 271, 298, 729), at 65 with door_n0 OPEN. The point (frontier cell nearest the
    centroid) sits on/near the jamb (doorway x 2.45-3.55); reachability is tested to that one
    point (+0.35 m search) only.
  * FA final check spent its whole 120 s budget on (-0.59, 6.41), OUTSIDE the building (west
    wall is continuous, 0.125 m; SLAM puts free cells beyond it). FA even "reached"
    (-0.68, 2.36) (Nav2 tolerance). The safety net never looked at NW / SE.
  * FA SE room: (14.79, 5.73) 'given_up', (11.2, 4.6) given_up / no_safe_goal near the end;
    cause not traced.
  * WS: robot at (3.7, 4.4), 0.8-1.0 m from any wall, made no progress 78-420 s (7 timeouts in
    a row, controller "Failed to make progress" x50, 5 m driven in 330 s); the exclusions
    piled up and it declared complete. Cause unknown (no costmap dump in WS mode).
  * No final map / trajectory is saved per run: room-level attribution had to use goal and
    failure poses. tools: rooms = components of free space with doors closed.
- Fixes A/B/C (30 Nov, from the coverage analysis):
  A (FA only) FailureAware.frontier_goal(): up to 10 cells of each frontier cluster (>= 0.3 m
    apart, nearest the centroid first) are assessed; best kind wins (open with safe goal >
    blocked > no_safe_goal > given_up > geometric). Same point as before whenever the centroid
    point is fine. Points in excluded regions / too close are skipped. Fixes rejections of
    door-room frontiers whose centroid point sits on a jamb (mechanism inferred, not seen in a
    map: the test world needed a 0.2 m wall to reproduce it).
  B (FA only) final_check: given_up frontiers get one last look even if tried; the budget is
    split equally over the remaining targets ('final_check','target' row with share;
    'share' row when it runs out). Budget total unchanged (120 s). Note: in cleancheck the
    outside-the-building frontier was the ONLY untried target, so A matters more than B.
  C (ALL modes, log only) trial_logger writes trajectory.csv (TF map->base_footprint, 1 Hz)
    and final_map.npz; explore_node param dump_failures (default on) saves
    refusals/fNNN.npz (Nav2 costmap + SLAM map, robot start/now, cause) at every failed
    frontier goal, any mode; analyze_refusals.py reads r* and f*. New
    tools/analyze_coverage.py: per-room mapped % and entered (rooms = reference free space
    split by closed doors). 63 tests. Check: runs/doors_dynamic_abccheck (WS, FA, seed 1010),
    log ~/abc_check.log.
  abccheck WS RESULT: timeout, 81 % mapped (main 98, SE 99 entered, NW 21, N-mid 51 not
  entered), 20 failed goals. From t=847 to 1500 stuck in the OPEN corridor at (13.3-14.2,
  6.2-7.0), nothing within 1.5 m; 9 goals cancelled after 60-80 s, controller "Failed to make
  progress" x100, odom +1.2 m/min while the map pose stays put; global costmap HAS a path
  (19/20 'reachable') -> controller-side cause.
  abccheck FA RESULT: complete 828 s but 54 % mapped (main 70, N-mid 98, NW/SE 0). Same
  controller-side stall: 556-577 at (10.4, 8.4), 632-779 at (10.6, 4.85), 7 'stalled'
  pre-empts towards (14-15, 6-7), global costmap path exists; then exclusions -> complete.
  A/B barely exercised (no jamb rejects this run; final check had 1 target). The stall is now
  the main coverage loss for BOTH methods.
  Check with local dumps: runs/doors_dynamic_localcheck (WS, FA, seed 1010),
  ~/local_check.log.
  localcheck RESULT (local dumps): WS timeout 72.7 % (main 97, SE 98, NW 1, N-mid 18), stalled
  341-599 at (12.75, 6.5) and 1073-1462 at (13.1-13.6, 6.5), EVERY stalled goal in the N-mid
  room (door_n1). FA timeout 66.4 %, all 4 rooms entered but partly mapped, 22 failed goals.
  Local costmap at the stalls is CLEAN: robot_cost 0, nearest lethal 0.5-0.75 m, phantom
  share low -> not stale local marks. Global costmap: door_n1 doorway solid (stale closed
  door; the robot at x~13 sees it only at grazing angle, so the cleaner cannot clear it), and
  everything north of the corridor wall incl. the NE/N-mid dividing wall (true wall x=12) is
  UNKNOWN (-1); allow_unknown: true lets NavFn plan via the NE room opening (frame_n2,
  0.84 m, x 14.58-15.42; robots DO pass it) and through the unknown dividing wall: a route
  that does not exist. Not yet proven that this phantom route is what the controller fails
  on (the global /plan is not logged). Candidate fixes (Nav2 config = all methods, user's
  call): allow_unknown false / plan through unknown only near the goal; log /plan in dumps.
- Dumps (1 Dec) also hold the last global plan per topic ('plan' = planner incl. FA plan
  checks; 'received_global_plan' = what DWB follows), 30 s of /cmd_vel and /odom (5 Hz).
  analyze_refusals prints plan: length, % on TRUE walls (door states at t), % on SLAM-unknown,
  age; motion: 20 s cmd |v| |w|, net / path displacement, turning. 71 tests.
  Check: runs/doors_dynamic_plancheck (WS, seed 1010), ~/plan_check.log, script
  ~/plan_check.sh.
  plancheck RESULT (WS, seed 1010): complete 1367 s, 71.4 % (main 97, SE 97, NW 5, N-mid 5),
  28 failed goals. Two different stalls:
  (1) 95-430 s, corridor x 4-13: controller commands v = 0.00 and |w| 0.4-0.6 for 20 s,
      robot SPINS in place (turned 210-460 deg, net < 0.2 m) and never drives, also on
      plans that are fine (0 % on true walls, local costmap clear, nearest lethal up to
      0.77 m). => cause is the controller (rotation shim / DWB), NOT the plan. The phantom
      route through the unknown NE/N-mid wall IS real (N-mid goals: plan crosses the true
      wall at (12.06, 8.27), 55 % unknown) but it is not what makes the robot spin.
  (2) 1048-1380 s: robot at (0.54, 2.3) against the west wall (local robot_cost 70-87,
      nearest lethal 0.05 m); cmd |w| 0.4-0.9 but it barely turns (square footprint against
      the wall); global planner gives no new plan (start_in_lethal; last plan 25-360 s old).
      11 goals failed there until 'complete'.
  analyze_refusals: 'opening'/'closing' door states count as closed (KeyError fix).
  DWB had legal trajectories nearly always (only 2 "No valid trajectories out of 819").
- DWB evaluations (1 Dec): publish_evaluation: True in both nav2 param files (output only,
  all methods; watch "Control loop missed its desired rate" counts: was 20 in plancheck).
  Explorer keeps raw /evaluation bytes (<= 2 Hz, 20 s) and decodes them only into dumps
  (eval_summary: chosen vs best legal forward trajectory, weighted critic scores, illegal
  counts per critic). analyze_refusals prints dwb=...: evals received (none while the
  rotation shim turns on its own), % best = spin, % with a legal forward trajectory, critic
  that most penalises forward. dwb_msgs added to package.xml. 73 tests (test_eval_summary.py
  needs ROS sourced, else skipped). Check: runs/doors_dynamic_evalcheck (WS, seed 1010),
  ~/eval_check.log, ~/eval_check.sh.
  RESULT: complete 673 s, 70.9 % (main 98, SE 99, NW 0, N-mid 0), 6 failed goals, all 6 with
  DWB evaluating (so DWB itself, not the shim alone): best = spin in place 74-100 % of
  cycles while a LEGAL forward trajectory existed in 100 % of them; forward lost by only
  0.1-1.2 (totals ~20-45) on PathDist (+1.0) / PathAlign (+0.4..2.0), GoalDist/GoalAlign
  favouring forward by less. Best legal forward was a crawl (v 0.06-0.11, |w| 0.6-1.0, turning
  the OTHER way from the spin); spins of 330-480 deg without settling. Plans fine (0 % on
  true walls), local costmap clear (BaseObstacle 0 for both). => DWB critic balance (strong
  path-following critics, end-of-trajectory scoring over sim_time 1.5 s, Oscillation lock
  on rotation direction) makes spinning win near-ties. Control loop missed-rate count 10
  (plancheck 20): logging did not slow the controller. Installed alternatives:
  nav2_regulated_pure_pursuit_controller, nav2_mppi_controller. Controller change = all
  methods, user's decision.
- CONTROLLER = RPP (1 Dec, ALL methods, user's decision): config/nav2_params.yaml FollowPath
  is now RegulatedPurePursuitController (0.4 m/s, lookahead 0.3-0.9 m, rotate to heading
  > 0.6 rad at 1.0 rad/s as the shim did, collision detection 1 s, cost/curvature speed
  regulation). Old setup kept verbatim in config/nav2_params_shim_dwb.yaml; run_trials
  --nav2-params <file> selects it. => all runs before 1 Dec are on shim+DWB, not comparable.
  analyze_refusals prints "failed goals: N, of them stalls (net motion < 0.3 m in the last
  20 s)": DWB WS seed 1010 = 6/6 (evalcheck), 24/28 (plancheck).
  Check: runs/doors_dynamic_rppcheck (WS, seed 1010), ~/rpp_check.log, ~/rpp_check.sh.
  rppcheck RESULT: complete 1127 s, 61.5 % (main 75, N-mid 97 entered, NW 28, SE 0), 32
  failed goals. RPP drove fine (no spinning): 0 controller stalls. Lost the run another way:
  entered the N-mid room at 216 s, door_n1 closed at 218 s and reopened at 334 s, but the
  robot (far corner, x~11.5 y~11-12.7) never saw the doorway again, so Nav2's map kept the
  door closed (stale; the cleaner needs line of sight). WS kept failing goals outside and
  BACKED OUT blind after each (recovery_speed -0.15 m/s x 1.5 s, no rear check, 32 times)
  until pinned against the wall (robot_cost 70-87, nearest lethal 0.05 m: start_in_lethal),
  trapped 216-1144 s. RPP "collision ahead" x64.
  analyze_refusals stall count now split: stalls WITH a fresh plan (< 5 s old: controller)
  vs WITHOUT (planner failing: trapped / own cell lethal). DWB seed 1010: evalcheck 6/0 of
  6, plancheck 11/13 of 28; RPP rppcheck 0/24 of 32.
  Open, all methods: (a) the blind back-out pins robots against walls (WS behaviour = user's
  call); (b) a door that reopens out of sight stays closed in Nav2's map.
  Comparison batch running: WS x {RPP, shim+DWB} on dev seeds 1001-1005,
  runs/doors_dynamic_ctrl_rpp and runs/doors_dynamic_ctrl_dwb, ~/ctrl_compare.log,
  ~/ctrl_compare.sh (started 1 Dec ~00:57, ~4-5 h).
  RESULT (WS, seeds 1001-1005; RPP 1-3 sequential, rest in 4 parallel slots):
    seed  RPP: result  cov%  failed ctrl/noplan | DWB: result  cov%  failed ctrl/noplan
    1001  complete 70.4 11  10/0  | complete 59.0 26   2/12
    1002  complete 73.6 20   1/9  | complete 84.0  9   4/2
    1003  complete 89.1 14   0/6  | timeout  86.3 19  12/2
    1004  timeout  88.4 31   5/15 | timeout  81.9 26   6/9
    1005  timeout  80.7 11   0/10 | timeout  57.6 32  12/15
  RPP: cov median 80.7 (mean 80.4), failed 87, controller stalls 16 (10 of them = 1001,
  pinned against the south wall, "collision ahead"); DWB: median 81.9 (mean 73.8), failed
  112, controller stalls 36. RPP covers more on 4/5 seeds and has fewer controller stalls on
  4/5; n = 5, not significant. No-plan stalls equal (40 / 40): pinning by the blind back-out
  and trapped-behind-door dominate both. RPP 1005: 821 goals (WS instant-reach loop).
  Parallel slots did not visibly degrade the controller (missed-rate counts 4-25 parallel
  vs 7-62 sequential).
- 1 Dec: FA v3 fixes confirmed in code (explore_step: reach_count >= 2 -> 'unobservable';
  check_preempt: < 0.3 m in 20 s = 'stalled' failure unless a confirmed track is within
  1.5 m -> 'blocked_obstacle', no failure) and now tested (4 PreemptStub tests,
  mutation-checked). analyze_coverage.py: per run, rooms AVAILABLE (main always; a door room
  if its door was open, per dynamics_events.csv, while the robot was within 8 m of it, per
  trajectory.csv) vs entered; mapped share of the available area; coverage (free /
  reference) at 300/600/900 s after the first goal; longest run of identical dispatches
  (loop run = >= 10 in a row); per-folder+condition table (>= 95 % and >= 90 % of available,
  failed goals, loops). No run so far reaches 95 % (best 89 %: corners never seen). 81 tests.
  Dev batch: FA + WS x 10 (seeds 1001-1010), doors dynamic, current code (cleaner, RPP,
  A/B/C), 4 slots: runs/doors_dynamic_dev2, ~/dev2.sh, ~/dev2_slot{0-3}.log.
  FINAL EVALUATION NOT TO START until the user confirms the code freeze.
  dev2 RESULT (FA vs WS x 10, RPP + cleaner + A/B/C): cov@300/600/900 median FA 63.5/77.6/81.5
  (n=10, FA_04/10 from series.csv) vs WS 54.8/68.9/68.9; final mapped FA 80.0 (n=8) vs WS 75.1;
  >= 95 % of available: FA 1/8 (FA_08, 97.5 %), WS 0/10; rooms entered/avail FA 20/31, WS 24/38;
  failed goals FA median 5.5 (sum 67) vs WS 14.5 (166); loop runs FA 0, WS 1 (WS_04, 800 repeats).
  FA_04 and FA_10 = wall_timeout (sim only at 1176 s after the wall limit, RTF ~0.5; logger
  killed -> no final_map.npz; final map is only written in finish()). FA_07 = BUG: after the
  first goal (0.7 m) every goal was refused by the B1 plan check from (1.71, 6.58) (24 refusals,
  dumps label them 'reachable'), each 3 refusals counted as a failure, final pass, 'complete' at
  3.6 %. WS_08 also finished early (22.8 %). Note: cov@T uses series.csv 'free' (all free cells,
  can include cells outside the building), final uses the map inside the reference area.
  Diagnosis: FA_07 was NavFn "failed to create a plan from potential when a legal potential
  was found" for every goal from (1.71, 6.58) although robot and goal cells were free (cost 0)
  in the dumped costmap; the robot never moved, so SLAM never grew the map. The 3 wall_timeouts
  (FA_04, FA_10, WS_05) were a laptop SUSPEND 04:29-04:50 (sim time frozen, wall clock not).
  Fixes (1 Dec): FA param fa_plan_override (2): after 2 planner refusals from one spot (0.5 m,
  120 s) the next goal is sent anyway ('plan_check','override' row); Nav2's recoveries and the
  goal result decide (3 tests, 84 total). run_trials: re-execs itself under systemd-inhibit
  (sleep:idle:lid), limits on time.monotonic (excludes suspend), new outcome 'sim_hung' (no
  series row for --hang-limit 300 wall s), wall_timeout only at startup + 4 x timeout.
  trial_logger saves final_map.npz every 60 sim s too. Confirmation: FA x 10 seeds 1001-1010,
  4 slots, runs/doors_dynamic_dev3, ~/dev3.sh, ~/dev3_slot{0-3}.log (started 1 Dec 05:48).
  dev3 RESULT: 10/10 valid runs (6 complete, 4 timeout; no wall_timeout / sim_hung / startup
  failure; every run has a map). cov@300/600/900 median 71.2/79.4/79.4, final 79.5, >= 95 % of
  available 1/10 (>= 90 %: 2/10), rooms 31/40, failed goals median 3.5 (sum 40), 0 loop runs.
  Seed 1007: 81.2 % (was 3.6 %). The override never fired (0 'override' rows): untested in
  Gazebo. Same as dev2 FA within noise. Waiting for the user's freeze decision and final scope.
- CODE FROZEN (user, 30 Nov 07:10): snapshot ~/ae_freeze_20261130_0710.tar.gz (md5 of all
  .py/.yaml/.world/.xml: 7bfcadf6bcbeff72b6b088d88a7dd828). NO code/config/world changes and NO
  rebuild until the final evaluation is done (any change invalidates it).
  FINAL EVALUATION (user's scope: dynamic only, all 5 worlds): FA, WS, NF, EL x seeds
  2001-2030 = 600 runs, 4 slots, ~55 h. Driver ~/final_eval.py (detached with setsid nohup;
  seed-major order so stopping early keeps equal seeds per method; re-running it resumes, done
  runs are skipped). Output runs/<world>_dynamic_final/<COND>_NN; log ~/final_eval.log, per
  job ~/final_logs/. Started 30 Nov 07:11. Stop: kill the final_eval.py PID, then each
  run_trials (slot cleanup). Analyse: analyze_coverage.py runs/<world>_dynamic_final/*_*.
  PAUSED 30 Nov 07:40 (driver killed; the 4 jobs in flight were left to finish): office is
  broken for EVERY method. FA/WS/NF: first goal 0.38 m away, robot moves 0.14 m (< SLAM
  minimum_travel_distance 0.2 -> no map update), map = the single first scan (1148 free cells;
  360-beam lidar is sparse beyond ~3 m in the big start room), every frontier fragment below
  min size -> 'complete' after 3 s. EL: 11376 goals, 0.07 m moved (same frozen map). Office
  results (runs/office_dynamic_final/*_01) are INVALID; delete before resuming (run_trials
  skips 'complete' runs). doors and warehouse seed 2001 OK. maze/hall untested on this setup.
  Fix needs the user's decision (breaks the freeze).
  User approved fix + sanity + restart. Start-up spin (autonomous_exploration/warmup_spin.py,
  launch arg warmup, explorer starts on its exit) was built and tried: it does NOT help:
  slam_toolbox gates new scans on distance travelled only, so turning in place adds nothing
  (office map 1148 -> 1182 cells). Kept, default warmup:=false. Real cause: slam_toolbox
  min_pass_through default 2 (a cell is free only after 2 beams); 360 beams give ~1 beam per
  cell beyond ~1.5 m -> speckled first map in EVERY world (doors 1038 cells, warehouse 845).
  FIX (all methods): config/slam_toolbox.yaml min_pass_through: 1. Office first map 2219 cells
  and FA explores (27766 cells 36 s after the first goal). SLAM changed for every method ->
  all earlier runs (dev2/dev3 too) are not comparable with the restarted final evaluation.
  Sanity pass: 5 worlds x 4 methods, seed 1001, 300 s, runs/<world>_dynamic_sanity, ~/sanity.sh.
  Sanity RESULT: 20/20 valid (no hang / cut-off / startup failure / loop). Mapped at 300 s
  FA/WS/NF/EL: office 99.4/98.3/99.5/98.6 (all complete in 114-237 s), hall 99.4/99.1/86.6/94.5,
  maze 35.2/51.4/55.6/83.4 (maze needs its 1500 s), doors 60.5/71.2/52.4/68.2, warehouse
  90.2/25.7/48.3/94.9. Runs now reach ~99 %: the old "~89 % ceiling, corners never seen" was
  min_pass_through 2, not geometry.
- RE-FROZEN 30 Nov 09:04: ~/ae_freeze_20261130_0904.tar.gz (md5 of .py/.yaml/.world/.xml
  6967f7b6d301e7c3a6907c60118dd33d). First (invalid) final runs archived in
  ~/final_invalid_20261130. FINAL EVALUATION RESTARTED 30 Nov 09:04 (same driver, scope and
  folders as above), ETA ~2 Dec afternoon. No code/config/world change or rebuild until done.
- FA doors interim diagnosis (30 Nov 18:30, final runs FA_01-09, offline only): FA's loss is
  the east end (x > 12, 33 % of the reference area): FA maps < 31 % of it in 4/9 runs
  (03/04/07/08), NF never < 57 %. Two FA-only mechanisms in failure_aware.py:
  (a) stale person_1 marks in the corridor junction (x 9.5-11, person pauses at (10.5, 6.5))
      cut FA's traversable region: east frontiers rejected 'geometric' (FA_08), or safe_goal
      (nearest reachable cell within 0.8 m, Euclidean) snaps across the 0.125 m corridor wall
      into the room below; reached twice without seeing the frontier -> 'unobservable' ->
      excluded -> complete at 257 s, 50 % (FA_03).
  (b) far frontiers seen only as sparse lidar rays (FA_04 corridor end x 13-18): no cell with
      0.35 m clearance within 0.8 m -> 'no_safe_goal', never approached; the 120 s final-check
      budget runs out -> complete at 357 s, 69 %. NF/WS/EL just send the point (allow_unknown).
  FA_07 (timeout, 30 % east) not traced. Fix = FA-only (baseline runs stay valid) but breaks
  the freeze; must be developed on dev seeds, then FA rerun on 2001-2030. User's decision.
- FA FIX (user: option 2, 30 Nov 21:08; FREEZE LIFTED for FA-only code). Final-eval driver
  stopped at 159/600 (seed 2011 in progress); the baseline runs (WS/NF/EL) stay valid, the FA
  final runs must be deleted and rerun after the re-freeze. Changes (failure_aware.py +
  explore_node.py, FA only; 90 tests, mutation-checked):
  1. line_of_sight(a, b): no occupied cell on the segment (unknown allowed).
  2. safe_goal -> _parking(): the parking cell must SEE the frontier (fixes FA_03), and the
     robot's reachable area is taken from the 'current' view (robot radius), clearance only
     at the parking cell. Before, both used the 0.35 m clearance, which cut the robot off at
     every doorway on SLAM's map: from inside a room every outside frontier was 'no_safe_goal'
     (FA_04 replay: all 5 corridor-end frontiers now get a parking spot).
  3. approach goals (fa_approach_dist 3.0, <= 0 off): a frontier rejected 'geometric' or
     'no_safe_goal' is approached once (1.5 m region): the reachable roomy point within 3 m
     that sees it, if >= 0.5 m nearer than the robot. Dispatch kind 'approach' (goal_kind
     'approach': stall pre-emption yes, 'geometric' pre-emption no); reach counts / the
     unobservable rule apply as for frontier goals.
  Dev check: ~/dev4.sh (waits for the in-flight final runs, builds, tests) -> ~/dev4.py: FA + NF
  x seeds 1001-1010 on doors + maze, runs/<world>_dynamic_dev4, log ~/dev4.log.
  dev4 doors FA_03 = explorer CRASH at 209 s (IndexError in _traversable('live'): live_pts
  from the previous map frame outside the new grid; latent FA bug, seen only once in all runs).
  Fixed in src (bounds filter + test, 91 tests) AFTER dev4 started: not in dev4's install;
  rebuild when dev4 is done. dev4 doors FA_03 is invalid.
  Waiting budget (user asleep, told me to decide): fa_max_total_wait 300 -> 120 s, fa_max_wait
  180 -> 120 s (explore_node defaults). Evidence: of all FA passage waits (doors final + dev4,
  maze final + dev4) only 3 ended with the robot going through (24 / 97 / 181 s), 20+ ran the
  full 300 s; maze has NO doors (2 people): its waits are at phantom passages (SLAM stripes /
  flicker behind walls, e.g. dev4 maze FA_01 waited 726-1027 s at (7.45, 9.65)).
  Dev check 2: ~/dev5.sh (after dev4: rebuild, tests) -> ~/dev5.py: FA x seeds 1001-1010 on
  doors + maze, runs/<world>_dynamic_dev5, ~/dev5.log. Rule fixed BEFORE the results: keep 120 s
  if maze FA median final >= dev4's and doors not > 5 points below dev4's; else revert to
  180/300 (keep the crash fix). Then re-freeze, archive the FA final runs, resume final eval.
  dev4 RESULT (1 Dec 01:11; FA = fixes 1-3, old 180/300 waits, no crash fix): final mapped
  median doors FA 84.4 (9 valid, FA_03 crash excluded; 84.1 incl.) vs NF 78.9; maze FA 68.7 vs
  NF 74.3. Failed goals sum doors FA 73 / NF 168, maze 53 / 153. Doors FA no longer loses the
  east end (old-code paper-seed interim median 76.5). => dev5 reference: doors 84.4, maze 68.7.
  Measurement note: maze cov@900 (series 'free', all free cells) is 88-108 % while final
  mapped (inside reference) is 54-83 %, for every method: likely SLAM map drift/misalignment
  vs ground truth in the maze's repetitive corridors, or free cells outside the walls. Check
  before reporting maze numbers (affects all methods alike).
  CHECKED (offline, maze dev4 + final): SLAM free cells / reference is 0.8-1.3 for nearly every
  run, but the share of them that lands ON the reference area drops with distance driven:
  0.93-0.99 for runs < ~110 m (all EL, short NF/WS), 0.5-0.8 for runs > ~150 m (most FA/NF/WS
  timeouts); a +-0.3 m shift search does not recover it => the SLAM map is distorted (drift /
  wrong loop closures), not just offset. "final mapped" therefore mixes exploration with SLAM
  map quality and penalises long runs. Options for the paper (user's call): score after a rigid
  alignment (ICP) of the final map, report explored area (SLAM free / reference) and map
  accuracy separately, or keep as is and say so. DECIDED 1 Dec: both (see METRICS below).
  dev5 RESULT (FA, 120/120 waits + crash fix): doors median final 77.1 (rooms entered 27/40,
  failed sum 39), maze 72.1 (failed 47), no crash in 20 runs. Rule: maze 72.1 >= 68.7 OK, doors
  77.1 is 7.3 points below 84.4 -> REVERTED to fa_max_wait 180 / fa_max_total_wait 300.
  Final FA code = dev4 code + crash fix. 91 tests.
- RE-FROZEN 1 Dec 02:48: ~/ae_freeze_20261201_0248.tar.gz (md5 of .py/.yaml/.world/.xml
  8c18df0fa0b1e3ea6263ed61db18c396). Old FA final runs (54, pre-fix) archived in
  ~/final_FA_old_20261201_0248/<world>/ (incl. summary_before.csv); FA rows removed from the
  final summary.csv files. Final eval resumed 1 Dec 02:49 via ~/resume_final.sh (log
  ~/resume_final.log): FA from seed 2001, baselines from 2011 (159 baseline runs kept).
  441 runs left, ETA ~2 Dec 16:00. Report: the FA fix followed an interim look at FA's paper
  runs on seeds 2001-2009 (doors); it was developed and chosen on dev seeds only.
  No code/config/world change or rebuild until done.
- METRICS (1 Dec, user's decision: "report both explored area and aligned map accuracy").
  tools/analyze_coverage.py (analysis only; nothing in a run imports it, so the freeze is
  intact; the freeze md5 now differs only by this file + test/test_analyze_coverage.py; old
  version ~/analyze_coverage_pre_align.py). Per run:
    explored  SLAM free cells / reference, no alignment (> 100 % when a drifted map holds
              corridors twice)
    final     coverage of the reference after a RIGID alignment of the final map (rotation about
              the map centroid +-15 deg in 0.5 then 0.1 deg steps, every 0.05 m shift within
              +-4 m via FFT cross-correlation; maximises the share of SLAM free cells on true
              free space dilated 0.1 m; identity kept unless >= 0.5 points better). Rooms,
              'available', >= 95 % use the aligned map (trajectory transformed too). (raw) =
              old unaligned number.
    accuracy  share of SLAM free cells on true free space (0.1 m tol.) after alignment (raw too)
  ~7 s per run. Maze overlays: NF_09 raw map was ~3 m off (accuracy 82 -> 96 % aligned);
  FA_10's map is broken (a rotated second copy of the maze), accuracy stays 69 %: alignment
  fixes offsets, accuracy exposes real distortion. 2 tests (mutation-checked), 93 total.
  dev4/dev5 with the new metrics (~/align_dev45.txt), medians explored / final aligned (raw) /
  accuracy: doors dev4 FA 86.2 / 84.1 (84.1) / 99.6, NF 83.2 / 80.1 (78.9) / 100.0; dev5 FA
  80.4 / 78.9 / 100.0. maze dev4 FA 93.3 / 77.4 (68.7) / 95.4, NF 94.5 / 85.1 (74.3) / 97.0;
  dev5 FA 87.8 / 79.3 / 93.9. Doors maps are accurate (alignment changes nothing); maze maps
  are not. The dev5 revert holds on aligned numbers too (doors 78.9 vs 84.1, -5.2).
- FINAL EVALUATION DONE 2 Dec 07:04: 600/600 runs (440 complete, 160 timeout, no crash /
  hang / startup failure). Analysis: ~/final_analysis/{per_run.py -> <world>.csv, stats.py ->
  summary.md} (MWU FA vs each baseline per world, Holm over 3; Cliff's delta; pooled Wilcoxon
  paired by world+seed). Headlines (medians):
  * Coverage (final, aligned): NO significant difference FA vs any baseline in any world
    (doors FA 82.1 / WS 83.3 / NF 83.6 / EL 79.5; maze 76.9 / 76.8 / 83.9 / 84.8, FA vs EL
    p_Holm 0.06; office, hall ~99 all; warehouse 95-98 all). Pooled: no difference.
  * Failed goals: FA far fewer where failures happen: doors 2.5 vs WS 15 / NF 21.5, maze 4 vs
    19 / 10.5, warehouse 8 vs 14 / 10 (all p_Holm < 0.05, delta -0.3..-0.6). (EL untracked.)
  * Speed: warehouse cov@600 FA 99.6 vs WS 95.6 / NF 95.7 (p_Holm < 0.001, delta +0.55/+0.60),
    cov@300 91.9 vs 43 / 40; hall cov@600 vs NF p_Holm 0.04.
  * Against FA: maze map accuracy 96.0 vs NF 98.4 / EL 99.7 (p_Holm 0.02 / 1e-4), FA drives
    farther; completes in doors only 11/30 (WS 22, NF 24) and maze 9/30 (EL 30): FA is still
    working at the 1500 s timeout (waits / final checks) where others declare done; FA
    completion time longer in maze (969 vs 535-638 s).
  * Loops (>= 10 identical dispatches): FA 2/150 runs, WS 10, NF 16, EL 0.
  Not yet done: failure-cause breakdown, time lost to failed goals, why FA times out in
  doors/maze. The FA fix followed an interim look at paper seeds (see FA FIX entry).
  Follow-up (2 Dec, no code change; ~/final_analysis/extra.py, make_summary.sh rebuilds
  summary.md): (1) time lost to failed goals (goal start -> failure row): FA 9.0 % of run time
  pooled vs WS 49.7 / NF 45.0 (every world with failures p_Holm < 1e-6), BUT FA spends 44-53 %
  of run time staging + waiting + re-checking in doors / warehouse / maze (14 % hall): FA
  trades failing for waiting, at equal final coverage. (2) FA timeouts (doors 19/30, maze
  21/30), last 300 s: doors mostly waiting at a passage (50 %) / staging for one (21 %); maze
  waiting at a passage 35 % (maze has NO doors: phantom passages), driving to frontiers 24 %.
  (3) causes: FA 47 % controller, 45 % unobservable (hall 98 %: not nav failures), 1 %
  dynamic_passage; WS/NF 45 % dynamic_passage, 28 % geometric, 19 % controller. (4) doors door
  rooms entered/available FA 51/90, WS 62/89, NF 59/90, EL 38/85 (per run n.s.); warehouse
  roller room FA 24/29, WS 21, NF 15, EL 14. (5) warehouse cov@300 FA 91.9 vs WS 43.2 / NF 39.8
  p_Holm 0.024 / 1.5e-4 (EL n.s.). Suggested next: share of FA passage waits that end with the
  robot passing (dev data said ~3 of 20+).
  DONE (2 Dec, ~/final_analysis/waits.py -> summary.md section (5), waits_episodes.csv): 181 FA
  passage waits, 33047 s; only 12 end with the robot through (57 give up, 84 switch, 22 run
  end). Passage centroid is NOT logged, so door = closed door segment within 1 m of the line
  waiting robot -> target: 23 door waits, 158 phantom = 92 % of passage-wait time (73 % even at
  3 m). Phantom waits = 23-26 % of FA run time in doors / warehouse / maze.
- FA v4 (2 Dec, user's spec, FA-only, params): phantom filter (fa_confirm_passages: >= 3 lidar
  endpoints in passage cells +1 cell within 2 s, valid 60 s; unconfirmed/expired passages are
  dropped from FA's navigation view occ_nav, raw occ kept for passage learning; target with no
  confirmed passage -> open or geometric; 'passage' rows confirmed/unconfirmed/expired with
  centroid); fa_max_wait 60 (expected wait above -> 'reject','wait_too_long', 30 s exclusion in
  blocked_excl), fa_max_total_wait 120, fa_obstacle_max_wait 180 (obstacles as v3); waiting
  spot FailureAware.wait_spot (LOS to passage, <= 2 m, >= 0.6 m); per-scan open check ->
  'opened' row with delay; stopping rule final_wait_step (one final wait per confirmed passage,
  min(2 x mean blocked, fa_final_wait_cap 120)); final_check no longer re-checks given_up;
  fa_wait false = FANW (run_trials condition). status.json: goals_failed_nav, unobservable.
  analyze_coverage / final_analysis report failed goals WITHOUT unobservable. 116 tests
  (test/test_fa_v4.py, mutation-checked). v3 sources: ~/explore_node_v3_backup.py,
  ~/failure_aware_v3_backup.py; frozen v3 tarball ~/ae_freeze_20261201_0248.tar.gz.
  v3 dev reference: dev4 (doors/maze) + runs/{warehouse,doors}_dynamic_devv3 (2 Dec).
  Smoke: runs/doors_dynamic_v4smoke (300 s, OK). Note: the CTMC counts the ongoing blocked
  spell, so a passage seen blocked > ~30 s already has expected wait > 60 s -> not waited for.
  Dev batch FA + FANW x doors/maze/warehouse x seeds 1001-1010: runs/<w>_dynamic_devv4,
  ~/devbatch.py devv4 ~/devv4_jobs.txt, log ~/devv4.log (started 2 Dec 09:31).
  Report: python3 ~/final_analysis/devcompare.py. Then (if no regressions) git init + commit +
  tag fa-v4; paper-seed run 3001-3030 only after the user confirms the freeze.
  dev v4 RESULT (2 Dec 13:06, 60/60 valid; ~/final_analysis/dev_v4.md): doors v4 better than v3
  (9/10 complete vs 5, cov@900 90.7 vs 82.1, final 88.7 vs 84.1, time lost ~same), maze ~same
  (9/10 complete vs 2), but WAREHOUSE REGRESSED on time lost (median 168 vs 62 s, p 0.064, failed
  96 vs 43): robot pinned on the west wall strip chasing frontiers at x < 1.9 that v3 waited at
  (as phantoms). Confirmation passes walls/people: 34/289 confirmed passages at doors (doors),
  9/395 (warehouse), 0/324 (maze). NOT frozen, no git commit; waiting for the user's decision.
- FA v5 (2 Dec, user's spec; commit + tag fa-v5 after the dev check whatever the result unless
  crash / stuck loop; seeds 3001-3030 only on the user's go): FailureAware live_passages (FA
  only, fa_live_passages): per cell hit_t, n_cover, n_hit, t_cov_first/last from each scan;
  changeable = seen free AND hit, no static cell (hit >= 80 % of covering scans, covered >= 30 s)
  within 0.15 m, plus seen-free SLAM cells within 0.1 m of a hit cell (passage_ext: the lidar hits
  only a door's near face; without it a cleared passage keeps a 1-cell wall); passages recomputed
  per map update / 1 s; blocked = live hit in the last 2 s (live_blocked; CTMC learns only while
  covered); open passage cells free, blocked ones occupied in occ_nav; other SLAM marks = map
  alone. v4 confirmation kept in code, off (fa_confirm_passages false). Wall-hugging frontier
  filter fa_wall_frontier_frac 0.5 ('reject','wall_frontier'). 'passage' rows: new / blocked /
  open. 127 tests (test/test_fa_v5.py with a ray-marched lidar), mutation-checked. v4 sources
  ~/explore_node_v4_backup.py, ~/failure_aware_v4_backup.py. FANW (v4 and v5) declares complete
  as soon as only blocked targets remain (no final waits): finishes early by design.
  Dev batch: runs/<w>_dynamic_devv5 (FA, FANW), ~/v5_run.sh, ~/v5_run.log, ~/devv5.log
  (started 2 Dec 16:22). Report: ~/final_analysis/devcompare.py (v3/v4/FANW/v5/FANW5).
  Dev v5: 60/60 valid, no crash; 1 loop run (doors FANW_07: robot pinned at (11.98, 0.22) from
  ~600 s, goal re-sent 11x because dynamic_obstacle failures are not excluded: v3 behaviour).
- FROZEN: git repo initialised here (2 Dec), commit 1de91e2, annotated tag fa-v5 (tools/runs and
  logs git-ignored). NO code/config/world change or rebuild until final evaluation 3 is done.
  FINAL EVALUATION 3 (user, option A): FA, FANW, WS, NF, EL x 5 worlds x seeds 3001-3030, dynamic,
  4 slots = 750 runs -> runs/<world>_dynamic_final3. Driver ~/final3_eval.py (seed-major,
  resumable), log ~/final3_eval.log, per job ~/final3_logs/. Started 2 Dec 18:54, ETA ~4-5 Dec.
  Analysis to do: same as 2001-2030 (~/final_analysis) + time lost, passage waits phantom vs real
  door (v5 logs the passage centroid), rooms available vs entered, cov@300/600/900, MWU FA vs
  each other condition with Holm.
  dev v5 RESULT (~/final_analysis/dev_v5.md, read after the final eval had started): v5 finishes
  EARLY and covers less: final aligned doors 71.3 (v3 84.1, v4 88.7), maze 68.9 (v3 77.4),
  warehouse 96.7 (v3 96.4); FANW5 doors 65.2, maze 60.6. Time lost lower (0-113 s) mostly because
  runs end sooner. Mechanism (final3 doors FA_01, complete at 152 s, 50 %): the person's corridor
  path becomes one big live passage (seen free + hit), blocked whenever the person was hit in
  the last 2 s -> nearly every target 'wait_too_long' -> stopping rule final wait -> given_up ->
  complete. Real-door share of passages: doors 8 %, warehouse 3 %, maze 0 %. Asked the user
  whether to keep FA/FANW in final eval 3 (baselines are valid either way).
- 3 Dec: final eval 3 interim (seeds 3001-3005, no tests): FA v5's early finishes cost coverage in
  doors (FA 71.2 vs WS 81.2, door rooms 3/15 vs 12/15) and maze (71.7 vs WS 84.6 / NF 88.6); same
  as baselines in office / hall / warehouse. Stray gzserver (old final eval, seed 2004) killed.
- DEFERRED EXPLORER (3 Dec, user's spec DEFERRED_EXPLORER_SPEC.md in the package root; supersedes
  FA v5 as the proposed method). autonomous_exploration/deferred.py (pure numpy + scipy: Dijkstra
  on Nav2's global costmap, regions ACTIVE / DEFERRED / BACKOFF / UNOBSERVABLE / WALL, sweep) and
  deferred_node.py (DeferredExplorer(RoverExplorer): ROS glue). explore_node param explorer_mode
  (weighted / failure_aware / deferred; main() reads it with a probe node). run_trials conditions
  DF, DFNS (df_sweep false), DFNG (df_gate false); string params allowed. trial_logger copies
  <run>/df_state.json (event counts, region states) into status.json as df_*. DF decisions.csv
  columns: t,event,region,state,x,y,L,score,detail. Fixed implementation choices the spec leaves
  open (deferred.DFParams, marked impl): reach judged 2 s after the reach (SLAM update 1 s);
  "ahead along the plan" = within 0.35 m of the /plan ahead of the robot (else robot->goal line);
  sweep check points with line of sight searched within 3 m. A Nav2 abort with no path is logged
  as a 'failure' row (handling=deferred) and counted as a failed goal (not a backoff). 34 tests in
  test/test_deferred.py (spec section 10), 23 mutants caught, 161 tests total; cycle 67-84 ms on
  the largest real map (maze 395 x 450). Dev in git worktree ~/ae_df (branch df-dev, commit
  87dbae7), fast-forwarded into src after final eval 3 stopped.
  FINAL EVAL 3 STOPPED 3 Dec 08:13 (driver killed, in-flight runs finished 08:28): 263 of 750 runs
  (seeds 3001-3010 complete for all, part of 3011); archived ~/final3_archive_20261203.tar.gz
  (folders left in place); not used for tuning DF.
  Smoke (runs/doors_dynamic_dfsmoke, 300 s, DF/DFNS/DFNG): all valid, costmap used (no fallback).
  DF DEV CHECK running: DF, DFNS, WS x doors/maze/warehouse x seeds 1001-1010 = 90 runs, 4 slots,
  runs/<w>_dynamic_devdf, ~/devbatch.py devdf ~/devdf_jobs.txt, log ~/devdf.log (start 08:36).
  Report: python3 ~/final_analysis/devdf.py > ~/final_analysis/dev_df.md (freeze criteria table).
  Report to the user BEFORE tagging df-v1; seeds 4001-4030 only on the user's go.
  DEV CHECK RESULT (3 Dec 13:50, 90/90 valid, ~/final_analysis/dev_df.md): all criteria met
  EXCEPT loop runs: DF warehouse DF_01 (6518 goals), maze DF_07 (5804), DFNS warehouse DFNS_10
  (7596); WS had 6 (known baseline issue). Cause: goal inside Nav2's tolerance -> instant
  success -> re-dispatch every 0.1 s, each reach restarted the 2 s settle time, so the reach was
  never judged and UNOBSERVABLE never triggered. Medians DF vs WS: final doors 84.3/75.6, maze
  81.7/83.4, warehouse 98.1/98.3; door rooms 23/30 vs 17/29; time lost 55/105/21 s vs
  457/581/268 s; cov@300 71.6/79.8/93.8 vs 59.2/76.9/87.7.
  REVISION ROUND (spec section 11, one only): commit 637d002 (df-dev, ff into src, rebuilt): a
  region with a pending reach is not selected until judged (wait if it is the only ACTIVE one);
  a later reach keeps the first settle time. 2 tests, 163 total. Rerun DF + DFNS only (WS code
  unchanged, WS runs reused): runs/<w>_dynamic_devdf2, ~/devdf2_jobs.txt, log ~/devdf2.log
  (start 13:59). Report: python3 ~/final_analysis/devdf.py devdf2 > ~/final_analysis/dev_df2.md.
  Then freeze regardless (tag df-v1) -- but report to the user first.
  REVISION RESULT (3 Dec 16:45, 60/60 valid, ~/final_analysis/dev_df2.md): 0 DF/DFNS loop runs
  (max nav goals 112), no crash. DF vs WS: final 82.6/82.5/97.7 vs 75.6/83.4/98.3; door rooms
  22/28 vs 17/29; time lost 41/73/24 s vs 457/581/268 s; cov@300 71.2/83.0/94.8 vs
  59.2/76.9/87.7. All DF criteria met; the only loop runs left are WS's own (6). Awaiting the
  user's OK to tag df-v1.
- DF FROZEN (user, 3 Dec): annotated tag df-v1 on commit 637d002 (code); this CLAUDE.md entry is a
  docs-only commit after it. NO code/config/world change or rebuild after this, except a bug
  fix for a crash/hang in the office/hall smoke (-> tag df-v1.1, told to the user first).
  DF PARAMETERS (deferred.DFParams; node params df_<name>, spec section 9 defaults):
    score S = size_weight ln(n+1) - distance_weight L: size_weight 1.0, distance_weight 2.0
    region_radius 1.5 m (region identity), goal_search 0.6 m, goal_max_cost 50,
    wall_fraction 0.5 (wall-hugging frontier -> WALL), backoff_base 20 s x 2^(k-1), cap 160 s,
    unobservable_reaches 2 (with >= 50 % of cells still frontier), defer_confirm 3 s (en route),
    stall 0.3 m / 20 s, goal timeout 30 + 6 L s, sweep on (DFNS off), sweep_checks 2,
    sweep_gap 60 s, sweep_dwell 5 s, gate on (DFNG off). Spec constants: close_cycles 3,
    start_search 0.4 m, reach_radius 0.5 m, blocked-obstacle rule = local lethal cells within
    1.0 m on the plan and < 0.3 m moved in 10 s -> DEFERRED >= 10 s. Planning map = Nav2 global
    costmap (traversable 0..98); fallback inflate_inscribed 0.175 m after df_costmap_timeout 5 s
    without a costmap (never triggered in the dev checks).
  KNOWN LIMITATIONS (choices the spec left open; fixed in df-v1, report in the paper):
    1. A reach is judged 2 s after arrival (reach_settle; SLAM updates at 1 Hz). Since the
       revision round, a just-reached region is not re-selected until judged.
    2. "Ahead along the plan" = an obstacle within 0.35 m of Nav2's current /plan ahead of the
       robot (robot->goal line when no plan) (plan_corridor).
    3. Sweep check points: a cell with line of sight to the region is searched within 3 m
       (los_search); otherwise the nearest reachable cell.
    4. A Nav2 abort with no path now (L = inf) is logged as a 'failure' row (handling=deferred)
       and COUNTED as a failed goal, but the region is deferred, not backed off.
    5. WALL is permanent: a wall-hugging frontier is never revisited, not even by the sweep.
    6. Goal-point search is Euclidean (within 0.6 m of the frontier, cost <= 50): the point can
       lie on the other side of a thin wall from its frontier.
  Smoke (frozen df-v1, DF 300 s, seed 1001, runs/{office,hall}_dynamic_dfsmoke): office complete
  110 s, hall timeout; no crash (tracebacks only after ctrl-c) -> no df-v1.1.
  FINAL EVALUATION 4 (user's go, 3 Dec): DF, DFNS, DFNG, WS, NF, EL x 5 worlds x seeds 4001-4030,
  dynamic, 4 slots, seed-major = 900 runs -> runs/<world>_dynamic_final4. Driver ~/final4_eval.py
  (resumable), log ~/final4_eval.log, per job ~/final4_logs/. Started 3 Dec 18:16, ETA ~5-6 Dec.
  Watcher ~/final4_watch.py: alarms (crash, hang/other result, DF/DFNS/DFNG > 200 goals; EL exempt)
  -> tell the user at once; seen alarms in ~/final4_alarms_seen.txt.
  Analysis (user): spec section 12, every metric WITH and WITHOUT loop runs, plus a separate
  preliminary-study table from final eval 3 seeds 3001-3010 (FA v5 vs WS/NF/EL, all 5 worlds).
  FINAL EVAL 4 DONE 5 Dec 17:05: 900/900 valid (752 complete, 148 timeout), no crash / hang, 0
  DF/DFNS/DFNG loop runs; 25 WS/NF loop runs (warehouse 14, maze 9, doors 2). Analysis:
  ~/final_analysis/final4_runs.py (-> final4_runs.csv, prelim3_runs.csv) and final4_report.py
  (-> final4.md: descriptive + DF vs each condition, Wilcoxon paired by seed + MWU, Holm over the 5
  comparisons per metric and world; all valid runs AND without loop runs; preliminary FA v5 study).
  Headlines (DF vs WS, median paired diff, Wilcoxon p_Holm): final coverage doors +7.1 (0.024),
  warehouse +0.9 (n.s.), maze -6.3 (0.015), office/hall equal; time lost share pooled -27 points
  (4e-19), every world with failures p < 1e-4; door rooms doors DF 78/89 vs WS 67/89 (per-run n.s.).
  Ablations: DFNG (no gating) = same coverage, time lost +17 points pooled (3e-15) -> gating saves
  time; DFNS (no sweep) = doors -13.3 coverage, door rooms 38/85 vs 78/89 -> sweep enters rooms, but
  maze DFNS +7.8 over DF (DF drives 175 vs 86 m, map accuracy 97.4 vs 99.5; cov@600 90 vs 96).
  Excluding loop runs changes no conclusion. Prelim FA v5 (3001-3010): coverage below baselines in
  doors (-10..-11) / maze (-7..-14, n.s. at n=10), time lost -25..-32 points pooled.
  MAZE TRACE (10 Dec, logs only, no code change; ~/final_analysis/maze_trace.py -> maze_trace/report.md,
  maze_flips.png, xcheck*.py). DF maze: 175 m vs DFNS 86 / WS 108; 11 timeouts (234 m, final 78.9).
  Time: explore 37 %, DF-cancelled goals 36 % (blocked_obstacle 7600 s + deferred_en_route 3584 s),
  sweep 13 %, failed 10 %. First sweep at 360 s with 90 % (series) coverage; after it +0.3 points
  median for 55 m; 19/208 sweep checks gave >= 1 m^2; 88/208 ended blocked_obstacle. Accuracy vs
  distance rho -0.60 (DF), -0.75 all conditions (SLAM property). blocked_obstacle in maze = mostly
  FALSE: no person within 1.5 m in 87 %; replaying _obstacle_ahead on failure dumps fires 179/289
  (persons 12) because local and global costmaps are misregistered (overlap 0.66 maze vs 0.92 doors),
  so walls in the local costmap land on 0..98 cells of the planning map. Reachability flicker (defer/
  readmit within ~2 s) equally large in doors -> not the cause; slot/branch not the cause.
  Likely cause = DF's obstacle test assumes registered local/global maps (implementation flaw, triggered
  by maze SLAM drift) + sweep adds nothing in maze but more driving -> more drift (feedback loop).
  Suggested minimal change (NOT implemented, df-v1 frozen): count a local lethal cell as an obstacle
  only if no planning-map cell >= 99 lies within ~0.3 m of it (misregistration tolerance).
- Dumps now also hold Nav2's LOCAL costmap (odom frame), robot pose in it, and the last
  scan (all modes); analyze_refusals prints local: robot_cost / near (nearest lethal) /
  phantom (share of lethal cells within 0.6 m without a lidar return within 0.1 m).
  test/test_analyze_refusals.py; 67 tests.
- Coverage reference: tools/reference_area.py -> tools/reference_cells.yaml (ground-truth free
  cells, doors open, from start 0); analyze_trials.py uses it by default. doors = 82490 cells;
  the old median-based 60545 was ~27 % low. Best runs reach ~90 % of ground truth (corners and
  furniture shadows are never seen), so use T80 / final coverage, not ">= 95 %".
- run_trials' console "failed=" = nav_aborted + nav_canceled (includes FA's own pre-empts);
  use goals_failed from summary.csv / status.json for failed goals.
- Known baseline issue: WS seed 1005 loops on an instantly reached goal (1130 goals).
- EL "complete" = explore_lite went idle, often with an unfinished map; judge EL on coverage.
  EL goals are only in nav_goals (goals_sent/failed are 0).

## Next
1. Compare FA (rerun) vs WS/NF/EL in doors/dynamic; then the other 4 worlds, static + dynamic.
2. analyze_trials.py: add Mann-Whitney U, medians, failure-cause breakdown, time wasted on
   failed goals, wrongly abandoned areas (ground truth from dynamics_events.csv).
3. Phase 3: 2D grid simulator (or Explore-Bench's), adaptive-weight policy (PPO), train on
   generated maps only, test in Gazebo.
4. Rewrite the paper around the new problem statement.
- DF-V2 (10 Dec, user-approved; branch df-v2 from main, df-v1 tag unchanged). Two rules only, sweep
  unchanged: (1) df_obstacle_wall_clearance 0.3 m: a local lethal cell counts for blocked_obstacle
  only if no planning-map cell >= 99 lies within 0.3 m (else the 20 s stall rule applies);
  (2) df_obstacle_repeat_window 120 s: a 2nd blocked_obstacle cancel of the same region (explore or
  sweep goal) within 120 s = controller failure ('failure' row why=blocked_repeat: failed goal, time
  lost, BACKOFF for explore goals, nav_failed for sweep checks); the pair is then used up. Both <= 0
  = df-v1. test/test_df_v2.py (8 tests, 6/7 mutants caught, survivor equivalent), 171 total.
  Replay on final4 failure dumps (~/final_analysis/maze_trace/replay_v2*.py, real _wall_near):
  maze DF fires 179 -> 150 (person 12 -> 10), doors 65 -> 25 (8 -> 6). Every firing cell is backed
  by a current lidar return; in maze they lie a median 0.65 m from planning >= 99 (doors 0.25 m),
  i.e. the maze misregistration is larger than 0.3 m, so rule 1 barely helps there. Backstop on v1
  logs: maze DF 225 of 595 blocked cancels would become failures (22/30 runs), doors 14 of 92.
  User OK (10 Dec): src/ switched to branch df-v2 (worktree ~/ae_df detached), rebuilt, 171 tests.
  Orphan gzserver from final eval 4 (hall WS seed 4019) killed. DEV CHECK df-v2: DF + DFNS x doors/
  maze/warehouse x seeds 1001-1010 -> runs/<w>_dynamic_devdfv2, ~/devbatch.py devdfv2
  ~/devdfv2_jobs.txt, log ~/devdfv2.log (start 10 Dec 19:57, ~3 h). WS reused from
  runs/<w>_dynamic_devdf (only deferred*.py changed since 87dbae7). Report:
  python3 ~/final_analysis/devdf.py devdfv2 > ~/final_analysis/dev_dfv2.md (adds: doors final and
  door rooms >= df-v1 dev (devdf2), blocked / blocked_repeat counts). Report to the user before
  any tag.
  DEV CHECK df-v2 RESULT (10 Dec 22:29, 60/60 valid, no crash/hang, 0 DF/DFNS loop runs;
  ~/final_analysis/dev_dfv2.md). DF-v2 vs WS medians: final doors 91.7/75.6, maze 85.0/83.4,
  warehouse 96.1/98.3 (FAIL by 0.2 of the -2 margin); cov@300 69.7/59.2, 79.7/76.9, 81.9/87.7
  (warehouse FAIL); time lost 69/136/98 s vs 457/581/268 s; door rooms 27/30 vs 17/29. Extra
  criteria pass: doors final 91.7 vs df-v1 dev 82.6, door rooms 27/30 vs 22/28. Loop criterion fails
  only on WS's own runs (6, as at df-v1). Rules fired: maze DF blocked 53 + sweep-blocked 17,
  blocked_repeat 38, stall 21; doors 5/7/4/18; warehouse 8/2/3/43.
  Warehouse trace: seeds 1003/1004/1001 cov@300 19-37 % (df-v1 dev 93-100): robot sits at
  (0.6-1.6, 6.5-6.7) for minutes, DF alternates 2-3 regions at x 0.4-1.9, y 8-9 (west strip),
  each ending in a 20 s stall. Not the v2 rules (0-1 blocked events there). Same trap exists in
  df-v1: final4 DF warehouse 101 dispatches to that strip, 83 stalls; 6/30 final4 DF runs had
  cov@300 < 40 (WS 12/30); df-v1 dev 0/10, df-v2 dev 3/10 -> likely sampling noise at n = 10.
- DF-V2 FROZEN (user, 11 Dec): annotated tag df-v2 on commit e32d56a (code; later commits are docs
  only). src/ is on branch df-v2 and built from it. NO code/config/world change or rebuild after this.
  DF-V2 PARAMETERS = the df-v1 parameters (see DF FROZEN above, all unchanged, sweep unchanged) plus
    obstacle_wall_clearance 0.3 m (df_obstacle_wall_clearance): a local lethal cell counts for
      blocked_obstacle only if no planning-map cell >= 99 lies within 0.3 m of it; else the slowdown
      falls through to the 20 s stall rule;
    obstacle_repeat_window 120 s (df_obstacle_repeat_window): a 2nd blocked_obstacle cancel of the same
      region (explore or sweep goal) within 120 s = controller failure (failure row why=blocked_repeat,
      failed goal, time lost; BACKOFF for explore goals, nav_failed outcome for a sweep check); the pair
      is then used up (the next block starts a new pair).
  The df-v1 known limitations 1-6 still apply.
  DEV-CHECK DEVIATION (accepted by the user, report in the paper): df-v2 failed two spec criteria in
  warehouse: final coverage 96.1 vs WS 98.3 (margin -2, missed by 0.2) and cov@300 81.9 vs 87.7. Trace:
  three seeds (1001/1003/1004) reached only 19-37 % at 300 s; the robot sat near (1, 6.6) while DF
  alternated 2-3 regions on the west-wall strip (x 0.4-1.9, y 8-9), each ending in a 20 s stall; the
  blocked_obstacle rules fired 0-1 times there. The west-strip stall trap is present in df-v1 too:
  final eval 4 DF warehouse sent 101 goals to the strip (83 stalls), and 6/30 df-v1 runs had cov@300
  < 40 % against WS 12/30 (df-v1 dev 0/10, df-v2 dev 3/10): sampling noise at n = 10 most likely.
  Loop-run criterion failed only on WS's own runs (6), as at df-v1.
  FINAL EVALUATION 5 (user's go, 11 Dec): DF, DFNS, DFNG (df-v2) + WS, NF, EL x 5 worlds x seeds
  5001-5030, dynamic, 4 slots, seed-major = 900 runs -> runs/<world>_dynamic_final5. Driver
  ~/final5_eval.py (resumable), log ~/final5_eval.log, per job ~/final5_logs/. Started 11 Dec 00:45,
  ETA ~13 Dec. Watcher ~/final5_watch.py (alarms: crash, hang/other result, DF-variant > 200 goals;
  EL exempt) -> tell the user at once; otherwise a short update each morning. No office/hall smoke
  this time (not requested; df-v2 changes only the blocked_obstacle test).
  Analysis (user): spec section 12, every table with and without loop runs; plus the false
  blocked-obstacle rate and, in warehouse, the count of runs with cov@300 < 40 % for every method;
  preliminary study = final eval 3 seeds 3001-3010 (FA v5 vs WS/NF/EL); appendix table = df-v1's final
  eval 4 results, marked as the version before the fix.
  FINAL EVAL 5 DONE 12 Dec 22:18: 900/900 valid (755 complete, 145 timeout), no crash / hang, 0 DF-variant
  loop runs; 24 WS/NF loop runs (WS 13, NF 11). Analysis: ~/final_analysis/final5_runs.py (-> final5_runs.csv,
  final4_blocked.csv) + final5_report.py (-> final5.md: all tables with and without loop runs, false
  blocked-obstacle rate, warehouse cov@300 < 40 % counts, prelim FA v5 table, appendix df-v1 eval 4).
  False blocked = no person/forklift and no not-open door within 1.5 m of the robot (trajectory.csv, map frame).
  Headlines (DF vs WS, median paired diff, Wilcoxon p_Holm): final doors +6.9 (5e-4), warehouse +1.7 (0.04;
  without loop runs +1.2, n.s.), maze +0.3 (n.s.; df-v1 eval 4 was -6.3, p 0.015), office/hall equal, pooled
  +0.3 (0.017; without loops n.s.); time lost share pooled -25 points (1e-18), every world with failures
  p < 1e-3; door rooms DF 77/90 vs WS 60/90. Maze is NOT fixed: DF vs EL -10.6 (6e-5), vs DFNS -2.8 (n.s.;
  df-v1 -7.8 sig.); DF still drives 170 m (df-v1 175, WS 95, DFNS 87); maze baselines also scored lower on these
  seeds (WS 79 vs 88 in eval 4), so part of the closed WS gap is seed variation. Maze false blocked rate still
  90 % (418/465; df-v1 87 %, 516/595): the 0.3 m clearance does not catch the maze misregistration (as the dump
  replay predicted); the backstop turned 164 maze blocks into failures. Doors false rate 41 % (16/39) vs df-v1
  49 % (45/92). Warehouse cov@300 < 40 %: DF 8/30, DFNS 4, DFNG 6, WS 11, NF 19, EL 0 (eval 4: DF 6, WS 12).
- PAPER ASSETS (13 Dec, analysis only, no package change; code still at tag df-v2). ~/paper_assets/:
  make_assets.py -> figures/*.pdf (300 dpi) + CSV behind each (coverage over time median+IQR, time-lost
  boxplots, worlds top-down, DF vs WS trajectory per world with deferred regions; seed rule: both valid
  non-loop runs closest to their world medians), tables/*.csv + *.tex (section-12 metrics, ablation, door
  rooms, false blocked rate, warehouse slow starts, region states at end; with AND without loop runs;
  prelim FA v5 and df-v1 appendix tables), numbers.md (every number with seeds, n, test).
- SCREENSHOTS (13 Dec, illustration only, fresh DF runs; NOT results). ~/paper_assets/screenshots.zip =
  ~/paper_assets/screenshots/ (captions.txt gives seed, times, region, what each image shows; meta/ holds
  camera poses and selections; tools/ the scripts). Scripts in ~/paper_assets/screenshot_tools/, runs and
  bags in ~/paper_assets/screenshot_runs/ (not in the zip).
  Gazebo scenes (seed 5007, doors/warehouse/maze): gz_capture.py spawns a gazebo_ros camera (1920x1080,
  45 deg down) into the running headless gzserver of a run_trials --slot run (same ROS_DOMAIN_ID), polls
  /get_entity_state and moves the camera with /set_entity_state when the condition holds; a pose is used
  only if the rover and targets project inside the frame and a 3D ray test against walls/furniture/closed
  doors shows them unoccluded. Picks: doors t 358.5 (door_s2 closed, person in corridor, rover; matches the
  final5 seed-5007 dynamics log), warehouse t 454.8 (roller door part-open 1.56 m, forklift_1, rover in the
  office doorway; second run, the first ended at 349 s with the rover stuck on the west strip), maze
  overview t 431.7. Moving obstacles react to the robot, so warehouse/maze states differ from final5 logs.
  Office + hall added 13 Dec (same seed, oh.sh; capture modes office_close / hall): office t 281.2 rover
  beside person_1 in the central room (whole-office overviews leave the rover a few pixels: alternates),
  hall t 60.0 rover facing person_3 among the pillars. All 5 worlds now have a Gazebo shot.
  RViz2 sequence: rviz_seq.py replays a rosbag (/clock /map /global_costmap/costmap(+_updates)
  /frontier_markers /plan /tf /tf_static published footprints) in RViz2 (white bg, TopDownOrtho, costmap
  alpha 0.3, DF markers by state: red DEFERRED, orange ACTIVE, magenta BACKOFF, green chosen), pauses via
  /rosbag2_player/pause and captures the window with xwd (X11 session; wincap.py). Seed 5007 only had a
  no-door region (region 40, NE-room entrance; kept in alternates/rviz_seed5007). Door search seeds
  5008-5015 (door_worker.sh, 4 slots): rule = region inside a door room, door closed at the deferral
  (defer or deferred_en_route) and opened before the path_appeared readmit, robot outside the room both
  times, then dispatch -> explored. 5013, 5014, 5015 qualified; 5008-5012 did not (5011 was a false hit
  before the robot-outside rule; 5010 had SLAM drift). USED: seed 5013, region 87 (SE room, door_s2):
  door closed 549.5, defer 557 (no_path), door open 589.9, readmit 590.0 (path_appeared), dispatch 600,
  explored 611 (seen through the doorway); captures at 586 / 601 / 613 s.
  Pitfall hit twice: `pkill -f gz_capture.py` / a kill loop grepping that pattern killed my own shell
  (command line contains the pattern); kill by PID from `ps` filtered on the python3 argv instead.
- HOME CLEANUP (13 Dec, user): every project item that was in ~ (logs, drivers, job lists, backups, freeze
  tarballs, final_analysis/, paper_assets/, final*_logs/, fa_v*/, ...) MOVED (not deleted) to
  ~/ae_project_archive/. Paths above written as ~/X are now ~/ae_project_archive/X (e.g. final_analysis,
  paper_assets, final5_eval.py, ae_freeze_*.tar.gz). The ae_df worktree was moved with git worktree move
  (~/ae_project_archive/ae_df). ~ keeps only screenshots/ and screenshots.zip from this project. Scripts
  that use Path.home()/'final_analysis' or ~/paper_assets need the archive path (or a symlink).
- PAPER SUBMITTED (13 Dec 2026, JINT). Code = tag df-v2 (e32d56a, branch df-v2); df-v1 = tag df-v1 (637d002).
  Where everything is:
    code + tags      ~/rover_ws/src/autonomous_exploration (this repo); GitHub push: see the line below
    run folders      tools/runs/<world>_dynamic_final{3,4,5} (git-ignored; final3 = FA v5 prelim, final4 = df-v1
                     appendix, final5 = df-v2 paper results)
    analysis         ~/ae_project_archive/final_analysis (final5.md = paper numbers)
    paper figures    ~/ae_project_archive/paper_assets (figures/, tables/, numbers.md, make_assets.py)
    screenshots      ~/screenshots + ~/screenshots.zip (captions.txt)
    everything else  ~/ae_project_archive (logs, drivers, freeze tarballs, old FA runs)
    backup           ~/jint_backup_20261213.tar.gz = final3/4/5 run folders + final_analysis + paper_assets
                     + screenshots + DEFERRED_EXPLORER_SPEC.md + CLAUDE.md (paths relative to ~)
  Setup values checked against df-v2 (13 Dec): lidar 360 beams 0.12-8 m; Nav2 footprint 0.35 m square
  (body 0.30 x 0.22); GLOBAL inflation 0.55 m / scaling 3 (LOCAL 0.35 m / 5); mean speeds people
  0.35 (doors) / 0.4 (maze) / 0.45 (office, hall), forklifts 0.5 m/s (sd 0.1); stop radius 0.8 m;
  turn-back patience U(2, 6) s; doors 60 s closed / 90 s open, transition 1.5 s; roller door 45 / 75 s,
  transition 3.0 s; time limit per world (run_trials DEFAULT_TIMEOUT, used by all final evals): office 900,
  maze 1500, doors 1500, warehouse 1800, hall 2100 s sim.
