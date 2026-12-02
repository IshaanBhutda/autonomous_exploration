#!/usr/bin/env python3
"""
LAYER 2 - Fully autonomous frontier exploration.

rover (Gazebo) + SLAM Toolbox + Nav2 + RViz + an exploration node.

  ros2 launch autonomous_exploration explore.launch.py                       # office, static
  ros2 launch autonomous_exploration explore.launch.py world:=doors dynamic:=true seed:=3
  ros2 launch autonomous_exploration explore.launch.py world:=maze start:=1 explorer:=explore_lite

Arguments
  world      office | maze | hall | doors | warehouse | custom_world, or a path to a .world file
  start      index into the start poses listed in scenarios/<world>.yaml (default 0)
  x, y, yaw  explicit start pose; overrides `start` when x or y is given
  dynamic    true = run the dynamics node (moving obstacles + doors from the scenario)
  seed       random seed for the dynamics (same seed = same obstacle and door behaviour)
  explorer   ours | explore_lite
  params_file, gui, rviz, log_dir (where the dynamics node writes its ground truth)

Startup:
  t=0   Gazebo + rover (+ RViz)
  t=4   dynamics node (if dynamic:=true; it spawns doors/obstacles, then moves them)
  t=6   SLAM Toolbox
  t=10  Nav2
  t=16  exploration node
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (IncludeLaunchDescription, TimerAction, DeclareLaunchArgument,
                            OpaqueFunction, LogInfo, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

PKG = 'autonomous_exploration'


def truthy(v):
    return str(v).lower() in ('1', 'true', 'yes', 'on')


def setup(context):
    pkg = get_package_share_directory(PKG)
    cfg = {k: LaunchConfiguration(k).perform(context) for k in
           ('world', 'start', 'x', 'y', 'yaw', 'dynamic', 'seed', 'explorer', 'params_file',
            'gui', 'rviz', 'log_dir', 'use_sim_time', 'explore_lite_params', 'nav2_params',
            'warmup')}

    world = cfg['world']
    if world.endswith('.world'):
        world_path, scenario_path = world, ''
    else:
        world_path = os.path.join(pkg, 'worlds', f'{world}.world')
        scenario_path = os.path.join(pkg, 'scenarios', f'{world}.yaml')
        if not os.path.exists(scenario_path):
            scenario_path = ''
    if not os.path.exists(world_path):
        raise RuntimeError(f'World file not found: {world_path}')

    # start pose: explicit x/y beat the scenario's list
    x, y, yaw = 0.0, 0.0, 0.0
    if cfg['x'] or cfg['y']:
        x, y, yaw = float(cfg['x'] or 0), float(cfg['y'] or 0), float(cfg['yaw'] or 0)
    elif scenario_path:
        starts = yaml.safe_load(open(scenario_path)).get('starts', [])
        k = int(cfg['start'] or 0)
        if starts:
            x, y, yaw = starts[k]
    sim = cfg['use_sim_time']

    actions = [LogInfo(msg=f'World {world_path}  start ({x:.2f}, {y:.2f}, {yaw:.2f})  '
                           f'dynamic={cfg["dynamic"]}  seed={cfg["seed"]}  explorer={cfg["explorer"]}')]

    actions.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'spawn_only.launch.py')),
        launch_arguments={'use_sim_time': sim, 'gui': cfg['gui'], 'world': world_path,
                          'x': str(x), 'y': str(y), 'yaw': str(yaw)}.items()))

    if truthy(cfg['rviz']):
        actions.append(Node(package='rviz2', executable='rviz2', name='rviz2',
                            arguments=['-d', os.path.join(pkg, 'rviz', 'nav.rviz')],
                            parameters=[{'use_sim_time': truthy(sim)}], output='screen'))

    if truthy(cfg['dynamic']):
        if not scenario_path:
            raise RuntimeError('dynamic:=true needs scenarios/<world>.yaml')
        actions.append(TimerAction(period=4.0, actions=[Node(
            package=PKG, executable='dynamics', name='dynamics', output='screen',
            parameters=[{'use_sim_time': True, 'scenario': scenario_path,
                         'seed': int(cfg['seed']), 'robot_x': float(x), 'robot_y': float(y),
                         'robot_yaw': float(yaw), 'log_dir': cfg['log_dir']}])]))

    actions.append(TimerAction(period=6.0, actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('slam_toolbox'), 'launch', 'online_async_launch.py'])),
        launch_arguments={'use_sim_time': sim,
                          'slam_params_file': os.path.join(pkg, 'config', 'slam_toolbox.yaml')
                          }.items())]))

    actions.append(TimerAction(period=10.0, actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'nav2.launch.py')),
        launch_arguments={'use_sim_time': sim,
                          'nav2_params': cfg['nav2_params'] or
                          os.path.join(pkg, 'config', 'nav2_params.yaml')}.items())]))

    # stale-mark cleaning of the planning map, same for every method (see map_cleaner.py)
    actions.append(TimerAction(period=8.0, actions=[Node(
        package=PKG, executable='map_cleaner', name='map_cleaner', output='screen',
        parameters=[{'use_sim_time': truthy(sim)}])]))

    if cfg['explorer'] == 'explore_lite':
        explorer = Node(package='explore_lite', executable='explore', name='explore_node',
                        output='screen',
                        parameters=[cfg['explore_lite_params'], {'use_sim_time': truthy(sim)}])
    elif cfg['explorer'] == 'ours':
        extra = {'use_sim_time': truthy(sim)}
        if cfg['log_dir']:
            os.makedirs(cfg['log_dir'], exist_ok=True)
            extra['decision_log'] = os.path.join(cfg['log_dir'], 'decisions.csv')
        explorer = Node(package=PKG, executable='explore', name='explorer', output='screen',
                        parameters=[cfg['params_file'], extra])
    else:
        raise RuntimeError(f"explorer must be 'ours' or 'explore_lite', not {cfg['explorer']!r}")
    if truthy(cfg['warmup']):
        # one turn in place before ANY explorer starts (warmup_spin.py); explorer on its exit
        warmup = Node(package=PKG, executable='warmup_spin', name='warmup_spin',
                      output='screen', parameters=[{'use_sim_time': truthy(sim)}])
        actions.append(TimerAction(period=16.0, actions=[warmup]))
        actions.append(RegisterEventHandler(OnProcessExit(target_action=warmup,
                                                          on_exit=[explorer])))
    else:
        actions.append(TimerAction(period=16.0, actions=[explorer]))
    return actions


def generate_launch_description():
    pkg = get_package_share_directory(PKG)
    args = [
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('world', default_value='office'),
        DeclareLaunchArgument('start', default_value='0'),
        DeclareLaunchArgument('x', default_value=''),
        DeclareLaunchArgument('y', default_value=''),
        DeclareLaunchArgument('yaw', default_value=''),
        DeclareLaunchArgument('dynamic', default_value='false'),
        DeclareLaunchArgument('seed', default_value='0'),
        DeclareLaunchArgument('explorer', default_value='ours'),
        # off (30 Nov): slam_toolbox does not add scans while turning in place, so the spin
        # did not change the map (min_pass_through: 1 fixed the sparse first map instead)
        DeclareLaunchArgument('warmup', default_value='false',
                              description='one turn in place before the explorer starts'),
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(pkg, 'config', 'explore_params.yaml')),
        DeclareLaunchArgument('explore_lite_params',
                              default_value=os.path.join(pkg, 'config', 'explore_lite.yaml')),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('log_dir', default_value=''),
        DeclareLaunchArgument('nav2_params', default_value=''),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=setup)])
