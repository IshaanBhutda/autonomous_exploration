# Phase 2: failure-aware target selection

## What it does

Switch it on with `failure_aware: true` (trial condition `FA`). With it off, the explorer
behaves exactly as before (WS), so WS stays the baseline.

1. **Two views of the SLAM map.** *Current*: occupied cells block. *Optimistic*: every cell
   seen free on at least 3 map updates counts as free. Cells that are occupied now but were
   free before are *changeable* (doors, parked obstacles) and are grouped into *passages*.
2. **Before sending a goal**, every candidate is assessed:
   - `open`: reachable now, scored as before;
   - `geometric`: unreachable even in the optimistic view (e.g. the maze slot): skipped;
   - `blocked_passage`: behind a passage that is blocked now;
   - `blocked_obstacle`: blocked by something the lidar sees now but the map does not.
   Blocked candidates stay in the ranking with the expected wait W as extra distance:
   `S = w_s ln(n+1) - w_d (d + v_bar W)`, with v_bar = 0.3 m/s.
3. **Prediction.** Each passage is a two-state Markov process (open / blocked). Its mean
   blocked and open times are learned online from what the robot observes (Gamma priors
   30 s / 60 s, worth one observation). It is not told the true door timings. Moving
   obstacles are tracked with a constant-velocity Kalman filter; W = 0.9 m / speed
   (10 s if standing still).
4. **Waiting.** If a blocked candidate is still the best, the robot drives to the nearest point
   it can reach next to it and waits there, watching. Budgets: 300 s per passage; for an
   obstacle max(20 s, 2W), after which the target is excluded for 30 s and the robot backs off
   (this also breaks the stand-off with a person who is waiting for the robot).
5. **When a goal fails**, the cause is classified from the map and scan at that moment:
   `geometric`, `dynamic_passage`, `dynamic_obstacle` or `controller`. Only controller failures
   go to the exclusion list. The classifier also runs (logging only) in WS / NF / LF runs,
   so the baselines record failure causes too.

Each run now also writes `decisions.csv` (every dispatch, wait, staging move, failure and its
cause) and `status.json` gains `failure_causes`.

In RViz the frontier markers are coloured: green = chosen, orange = open, red = blocked by a
passage, magenta = blocked by an obstacle, grey = geometric / given up.

## Install

**Do not swap the package while a batch is running**; wait for tonight's runs to finish.

```bash
sudo apt install python3-scipy          # needed for speed (about 25 ms per update)
cd ~/rover_ws/src
cp -r autonomous_exploration/tools/runs ~/runs_backup_$(date +%m%d)     # keep your results
rm -rf autonomous_exploration
unzip ~/Downloads/autonomous_exploration_phase2.zip
cp -r ~/runs_backup_$(date +%m%d) autonomous_exploration/tools/runs
cd ~/rover_ws && colcon build --packages-select autonomous_exploration && source install/setup.bash
```

## Smoke test

```bash
# watch it once with the GUI: doors world, doors moving, failure-aware on
ros2 launch autonomous_exploration explore.launch.py world:=doors dynamic:=true seed:=3 \
    params_file:=$(ros2 pkg prefix autonomous_exploration)/share/autonomous_exploration/config/explore_params_fa.yaml

# then one recorded trial
cd ~/rover_ws/src/autonomous_exploration/tools
python3 run_trials.py --condition FA --world doors --dynamic --runs 1
column -s, -t < runs/doors_dynamic_s0/FA_01/decisions.csv | less -S
```

Look for: `Waiting for the way to (...) to clear` lines in `launch.log`, `wait` / `stage` rows in
`decisions.csv`, and `failure_causes` in `status.json`. Then run FA in the same worlds as the
baselines (same seeds, so the comparison is fair):

```bash
python3 run_trials.py --condition FA --world doors --dynamic --runs 10
```

## Untested here

This was tested offline on maps rasterised from the five worlds (door closing and reopening,
the maze slot, a person in a doorway, learned door timings within 6 % of the truth after one
hour, map growth, wall flicker, the Kalman tracker, the waiting budget). It has not run inside
ROS yet. Things most likely to need tuning on the real stack:

- the lidar frame lookup in `scan_cb` (it uses the scan's own frame id);
- how quickly SLAM Toolbox redraws a door that opens or closes (it updates the map once a
  second; a door seen from far away may take a few seconds);
- `fa_robot_radius` (0.17 m): if FA calls reachable targets `geometric`, lower it slightly.
