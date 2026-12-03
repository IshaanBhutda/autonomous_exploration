#!/usr/bin/env python3
"""
Run N independent exploration trials, with a full reset between runs.

Each run: kill leftovers -> clear Fast-DDS shared memory -> launch the whole stack
headless -> record metrics with trial_logger.py -> stop when the explorer reports
completion or the time limit is hit -> kill everything -> next run.

Run from a terminal where the workspace is sourced:

    source ~/rover_ws/install/setup.bash
    python3 run_trials.py --condition WS --runs 30                          # office, static
    python3 run_trials.py --condition WS --world doors --dynamic --runs 10
    python3 run_trials.py --condition EL --world maze --start 1 --runs 10   # explore_lite

Conditions (methods):
    WS    proposed weighted selection      size_weight=1, distance_weight=2
    NF    nearest frontier                 size_weight=0, distance_weight=1
    LF    largest frontier                 size_weight=1, distance_weight=0
    WSNE  WS with exclusion disabled       blacklist_radius=0
    K025 / K1 / K2   kappa sweep           distance_weight=4 / 1 / 0.5
    EL    explore_lite baseline            (m-explore-ros2; needs the explore_lite package)
    FA    failure-aware selection (Phase 2): WS weights + failure classification,
          passage/obstacle prediction and waiting (failure_aware: true)
    FANW  FA without waiting (fa_wait: false; v4 ablation)
    DF    deferred explorer (explorer_mode: deferred; DEFERRED_EXPLORER_SPEC.md)
    DFNS  DF without the end-of-mission sweep (df_sweep: false)
    DFNG  DF without reachability gating (df_gate: false)

Worlds: office, maze, hall, doors, warehouse (see tools/generate_worlds.py).
  --start K    start pose K from scenarios/<world>.yaml (0, 1 or 2)
  --dynamic    moving obstacles and doors on; run i uses seed (seed_base + i), so every
               method meets exactly the same obstacle and door behaviour in run i

Results go to runs/<world>_<static|dynamic>_s<K>/<CONDITION>_<NN>/ with a running
summary.csv in that folder. Re-running the same command resumes: finished runs are skipped.
"""
import argparse
import copy
import fcntl
import csv
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent

CONDITIONS = {
    'WS':   {'size_weight': 1.0, 'distance_weight': 2.0},
    'NF':   {'size_weight': 0.0, 'distance_weight': 1.0},
    'LF':   {'size_weight': 1.0, 'distance_weight': 0.0},
    'WSNE': {'size_weight': 1.0, 'distance_weight': 2.0, 'blacklist_radius': 0.0},
    'K025': {'size_weight': 1.0, 'distance_weight': 4.0},
    'K1':   {'size_weight': 1.0, 'distance_weight': 1.0},
    'K2':   {'size_weight': 1.0, 'distance_weight': 0.5},
    'EL':   None,                       # explore_lite: no parameters of ours
    'FA':   {'size_weight': 1.0, 'distance_weight': 2.0, 'failure_aware': True},
    # v4 ablation: FA without waiting (blocked targets only excluded for 30 s, never staged)
    'FANW': {'size_weight': 1.0, 'distance_weight': 2.0, 'failure_aware': True,
             'fa_wait': False},
    # deferred explorer (DEFERRED_EXPLORER_SPEC.md): all rules / no sweep / no gating
    'DF':   {'explorer_mode': 'deferred'},
    'DFNS': {'explorer_mode': 'deferred', 'df_sweep': False},
    'DFNG': {'explorer_mode': 'deferred', 'df_gate': False},
}

WORLDS = ['office', 'maze', 'hall', 'doors', 'warehouse']
# simulated seconds allowed after the first goal (bigger worlds get longer)
DEFAULT_TIMEOUT = {'office': 900, 'maze': 1500, 'hall': 2100, 'doors': 1500, 'warehouse': 1800}

# Processes from a previous run that must not survive into the next one.
# These patterns are specific on purpose so this script never kills itself.
KILL_PATTERNS = [
    'ros2 launch autonomous_exploration',
    'gzserver', 'gzclient', 'rviz2',
    'controller_server', 'planner_server', 'behavior_server', 'bt_navigator',
    'lifecycle_manager', 'async_slam_toolbox_node', 'robot_state_publisher',
    'spawn_entity.py', 'lib/autonomous_exploration/explore',
    'lib/autonomous_exploration/dynamics', 'lib/autonomous_exploration/map_cleaner',
    'lib/autonomous_exploration/warmup_spin',
    'lib/explore_lite/explore',
]

SUMMARY_FIELDS = ['world', 'mode', 'start', 'seed', 'condition', 'run', 'result',
                  'completion_s', 'goals_sent', 'goals_failed', 'nav_goals', 'nav_aborted',
                  'nav_canceled', 'distance_m', 'final_free_cells', 'attempts']


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


SLOT = None          # --slot N: this batch's own ROS domain / Gazebo port / processes


def slot_env(slot):
    """Environment that isolates one parallel batch: its own DDS domain (topics, TF, /clock,
    actions), its own Gazebo master port, and a marker every child process inherits so
    cleanup() kills only this batch's processes."""
    return {'ROS_DOMAIN_ID': str(30 + slot),
            'GAZEBO_MASTER_URI': f'http://127.0.0.1:{11345 + 1 + slot}',
            'AE_SLOT': str(slot)}


def slot_pids(slot):
    """Processes started by batch `slot` (their environment holds AE_SLOT=<slot>)."""
    mark = f'AE_SLOT={slot}'.encode() + b'\0'
    out = []
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == os.getpid():
            continue
        try:
            with open(f'/proc/{d}/environ', 'rb') as f:
                if mark in f.read() + b'\0':
                    out.append(int(d))
        except OSError:
            pass
    return out


def cleanup():
    if SLOT is not None:
        # parallel mode: only this batch's processes, and leave the shared-memory files alone
        # (the other batches' DDS uses them)
        for pid in slot_pids(SLOT):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(4)
        return
    for pat in KILL_PATTERNS:
        subprocess.run(['pkill', '-9', '-f', pat],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in glob.glob('/dev/shm/fastrtps_*') + glob.glob('/dev/shm/sem.fastrtps_*'):
        try:
            os.remove(f)
        except OSError:
            pass
    time.sleep(4)


def stop(proc, grace=10):
    """SIGINT the process group, then SIGKILL if it does not exit."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=grace)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def share_dir():
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('autonomous_exploration'))


def base_params(path_arg):
    path = Path(path_arg) if path_arg else share_dir() / 'config' / 'explore_params.yaml'
    with open(path) as f:
        return yaml.safe_load(f)


def write_condition_params(base, condition, out_dir: Path) -> Path:
    data = copy.deepcopy(base)
    node_key = next(iter(data))                 # 'explorer'
    params = data[node_key]['ros__parameters']
    for k, v in CONDITIONS[condition].items():
        # keep floats as floats (rclpy rejects an int for a float parameter); bools stay bools
        params[k] = v if isinstance(v, (bool, str)) else float(v)
    path = out_dir / f'params_{condition}.yaml'
    with open(path, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return path


def run_once(run_dir: Path, params_path, seed, args):
    for name in ('status.json', 'series.csv', 'started', 'dynamics_events.csv',
                 'dynamics_poses.csv', 'decisions.csv'):
        (run_dir / name).unlink(missing_ok=True)
    cleanup()

    show = 'true' if args.gui else 'false'
    cmd = ['ros2', 'launch', 'autonomous_exploration', 'explore.launch.py',
           f'world:={args.world}', f'start:={args.start}',
           f'dynamic:={"true" if args.dynamic else "false"}', f'seed:={seed}',
           f'log_dir:={run_dir}', f'gui:={show}', f'rviz:={show}']
    if args.nav2_params:
        cmd.append(f'nav2_params:={Path(args.nav2_params).resolve()}')
    if args.condition == 'EL':
        cmd.append('explorer:=explore_lite')
    else:
        cmd += ['explorer:=ours', f'params_file:={params_path}']
    launch_log = open(run_dir / 'launch.log', 'w')
    logger_log = open(run_dir / 'logger.log', 'w')
    launch = subprocess.Popen(cmd, stdout=launch_log, stderr=subprocess.STDOUT,
                              start_new_session=True)
    logger_cmd = [sys.executable, str(HERE / 'trial_logger.py'),
                  '--out', str(run_dir), '--timeout', str(args.timeout)]
    if args.condition == 'EL':
        logger_cmd += ['--idle-complete', str(args.el_idle)]
    logger = subprocess.Popen(logger_cmd, stdout=logger_log, stderr=subprocess.STDOUT,
                              start_new_session=True)
    # monotonic: does not advance while the machine is suspended (1 Dec: a 21 min suspend
    # cut 3 runs off by the wall clock while their simulated time stood still)
    t0 = time.monotonic()
    outcome = None
    series, size, t_grow = run_dir / 'series.csv', -1, t0
    try:
        while True:
            time.sleep(2)
            now = time.monotonic()
            elapsed = now - t0
            if logger.poll() is not None:
                break
            if not (run_dir / 'started').exists() and elapsed > args.startup_limit:
                outcome = 'startup_failure'
                break
            # the logger writes a series row every simulated second: no new row for
            # --hang-limit wall seconds = the simulation has stopped
            n = series.stat().st_size if series.exists() else -1
            if n != size:
                size, t_grow = n, now
            elif (run_dir / 'started').exists() and now - t_grow > args.hang_limit:
                outcome = 'sim_hung'
                break
            if elapsed > args.startup_limit + args.timeout * 4 + 60:   # slow but moving
                outcome = 'wall_timeout'
                break
    finally:
        stop(logger)
        stop(launch)
        launch_log.close()
        logger_log.close()
        cleanup()

    status = {}
    if (run_dir / 'status.json').exists():
        with open(run_dir / 'status.json') as f:
            status = json.load(f)
    if outcome is None:
        outcome = status.get('result', 'logger_error')
    status['result'] = outcome
    status['seed'] = seed
    with open(run_dir / 'status.json', 'w') as f:
        json.dump(status, f, indent=2)
    if outcome == 'startup_failure':        # keep the failed launch log for diagnosis
        n = len(list(run_dir.glob('launch_failed_*.log')))
        (run_dir / 'launch.log').rename(run_dir / f'launch_failed_{n + 1}.log')
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--condition', default='WS', choices=sorted(CONDITIONS))
    ap.add_argument('--world', default='office', choices=WORLDS)
    ap.add_argument('--start', type=int, default=0, help='start pose index (0-2)')
    ap.add_argument('--dynamic', action='store_true', help='moving obstacles and doors on')
    ap.add_argument('--seed-base', type=int, default=1000,
                    help='run i uses seed seed_base + i (default 1000)')
    ap.add_argument('--runs', type=int, default=30)
    ap.add_argument('--first', type=int, default=1, help='first run number (default 1)')
    ap.add_argument('--out', default=None,
                    help='output folder (default runs/<world>_<mode>_s<start>)')
    ap.add_argument('--timeout', type=float, default=None,
                    help='simulated seconds allowed after the first goal (default per world)')
    ap.add_argument('--startup-limit', type=float, default=150.0,
                    help='wall seconds to wait for the first goal before retrying')
    ap.add_argument('--hang-limit', type=float, default=300.0,
                    help='wall seconds without simulated-time progress = sim_hung')
    ap.add_argument('--retries', type=int, default=3,
                    help='retries per run after a startup failure')
    ap.add_argument('--el-idle', type=float, default=60.0,
                    help='explore_lite only: simulated seconds with no active goal = finished')
    ap.add_argument('--gui', action='store_true', help='show Gazebo and RViz (slower)')
    ap.add_argument('--slot', type=int, default=None,
                    help='run as parallel batch N (0-9): own ROS_DOMAIN_ID / Gazebo port; '
                         'cleanup kills only its own processes. Batches with different slots '
                         'can run at the same time; a batch without --slot cannot run '
                         'alongside any other')
    ap.add_argument('--nav2-params', default=None,
                    help='Nav2 parameter file (default: the installed nav2_params.yaml = RPP; '
                         'config/nav2_params_shim_dwb.yaml = shim + DWB, used up to 30 Nov)')
    ap.add_argument('--base-params', default=None,
                    help='explore_params.yaml to start from (default: installed one)')
    args = ap.parse_args()
    if os.environ.get('AE_INHIBITED') != '1' and shutil.which('systemd-inhibit'):
        # keep the machine awake (idle suspend, lid) for the whole batch
        os.environ['AE_INHIBITED'] = '1'
        os.execvp('systemd-inhibit', ['systemd-inhibit', '--what=sleep:idle:handle-lid-switch',
                                      '--who=run_trials', '--why=exploration trials',
                                      '--mode=block', sys.executable] + sys.argv)
    # Only one batch may run at a time on this machine: two batches start two simulations on
    # the same ROS topics and kill each other's processes between runs.
    # With --slot: a shared hold on the machine lock (excludes a batch without --slot, whose
    # cleanup kills every simulation) plus an exclusive one on the slot.
    global SLOT
    lock = open('/tmp/autonomous_exploration_trials.lock', 'w')
    try:
        fcntl.flock(lock, (fcntl.LOCK_SH if args.slot is not None else fcntl.LOCK_EX)
                    | fcntl.LOCK_NB)
        if args.slot is not None:
            slot_lock = open(f'/tmp/autonomous_exploration_trials_slot{args.slot}.lock', 'w')
            fcntl.flock(slot_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit('Another run_trials.py is already running on this machine'
                 + (f' in slot {args.slot}, or one without --slot' if args.slot is not None
                    else '') + ' (check with: pgrep -af run_trials). Stop it first, or wait.')
    if args.slot is not None:
        SLOT = args.slot
        os.environ.update(slot_env(args.slot))      # inherited by launch + logger
        log(f'slot {args.slot}: ' + ' '.join(f'{k}={v}' for k, v in slot_env(args.slot).items()))
    if args.timeout is None:
        args.timeout = float(DEFAULT_TIMEOUT[args.world])

    mode = 'dynamic' if args.dynamic else 'static'
    out = Path(args.out or f'runs/{args.world}_{mode}_s{args.start}').resolve()
    out.mkdir(parents=True, exist_ok=True)
    params_path = None
    if CONDITIONS[args.condition] is not None:
        params_path = write_condition_params(base_params(args.base_params), args.condition, out)
    summary_path = out / 'summary.csv'
    new_summary = not summary_path.exists()
    summary = open(summary_path, 'a', newline='')
    writer = csv.DictWriter(summary, fieldnames=SUMMARY_FIELDS)
    if new_summary:
        writer.writeheader()

    log(f'{args.condition} in {args.world} ({mode}, start {args.start}): '
        f'{CONDITIONS[args.condition] or "explore_lite"}  runs={args.runs}  '
        f'timeout={args.timeout:.0f}s sim  output={out}')
    last = args.first + args.runs - 1
    try:
        for i in range(args.first, last + 1):
            seed = args.seed_base + i
            run_dir = out / f'{args.condition}_{i:02d}'
            run_dir.mkdir(exist_ok=True)
            done_file = run_dir / 'status.json'
            if done_file.exists():
                prev = json.load(open(done_file)).get('result')
                if prev in ('complete', 'timeout'):
                    log(f'[{i}/{last}] already done ({prev}), skipping')
                    continue
            for attempt in range(1, args.retries + 2):
                log(f'[{i}/{last}] attempt {attempt} starting (seed {seed})')
                status = run_once(run_dir, params_path, seed, args)
                result = status['result']
                if result != 'startup_failure':
                    break
                if attempt <= args.retries:
                    log(f'[{i}/{last}] startup failure, retrying')
            if result in ('complete', 'timeout'):
                log(f'[{i}/{last}] {result}  completion={status.get("completion_s")} s  '
                    f'goals={status.get("nav_goals")}  '
                    f'failed={status.get("nav_aborted", 0) + status.get("nav_canceled", 0)}  '
                    f'distance={status.get("distance_m")} m')
            else:
                log(f'[{i}/{last}] {result} (see {run_dir})')
            writer.writerow({'world': args.world, 'mode': mode, 'start': args.start,
                             'seed': seed, 'condition': args.condition, 'run': i,
                             'result': result, 'attempts': attempt,
                             **{k: status.get(k) for k in SUMMARY_FIELDS
                                if k in status and k not in ('result', 'seed')}})
            summary.flush()
    except KeyboardInterrupt:
        log('Interrupted. Re-run the same command to resume.')
    finally:
        summary.close()
        cleanup()


if __name__ == '__main__':
    main()
