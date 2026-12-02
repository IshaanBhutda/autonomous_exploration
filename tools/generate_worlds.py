#!/usr/bin/env python3
"""
Generate the five test worlds and their scenario files.

    python3 generate_worlds.py            # writes ../worlds/*.world and ../scenarios/*.yaml

Worlds (each tests something different):
  office     the original custom_world (walls unchanged) + 2 people walking the hall.
             Contains the known unreachable pocket near (-5.0, 3.8).
  maze       7 x 5 grid maze (2 m cells, seed 7) with three extra loops. One dead-end
             branch sits behind a 0.30 m gap, too narrow for the planner (geometric
             failure). Two people walk the corridors and block them temporarily.
  hall       18 x 12 m open hall with 13 pillars and two partitions; three people
             random-walk between the pillars (crowd-like traffic).
  doors      15 x 11 m: a 2 m corridor with three rooms on each side. Four doors open
             and close at random (exponential holding times); two rooms are linked
             by an inner doorway, so one closed door has a way round.
  warehouse  16 x 12 m: shelf rows with aisles and a cross aisle, clutter boxes, a
             small office behind a roller door, two forklifts driving the aisles.

Every layout is fixed in this file (the maze from a fixed seed), so the worlds are
identical on every machine. Run check_worlds.py afterwards to verify them.
"""
import math
import re
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from worlds_lib import (wall, box, table, desk, cabinet, bookshelf, sofa, planter, bench,  # noqa: E402
                        rack, crates, pictures, floor, door_frame, bounds, DOOR_OFFSET)

# Materials come from Gazebo's built-in gazebo.material. To see what your install has:
#   grep -o 'material Gazebo/[A-Za-z]*' /usr/share/gazebo-11/media/materials/scripts/gazebo.material
# Plain white walls everywhere (the office's wall positions are untouched, only the colour).
STYLE = {
    'office':    dict(floor='Gazebo/WoodFloor', wall='Gazebo/White'),
    'maze':      dict(floor='Gazebo/CeilingTiled', wall='Gazebo/White'),
    'hall':      dict(floor='Gazebo/CeilingTiled', wall='Gazebo/White'),
    'doors':     dict(floor='Gazebo/WoodFloor', wall='Gazebo/White'),
    'warehouse': dict(floor='Gazebo/Grey', wall='Gazebo/White'),
}

PKG = Path(__file__).resolve().parent.parent
OFFICE_SRC = PKG / 'worlds' / 'custom_world.world'


# ------------------------------------------------------------------ office
def office():
    """Walls read from custom_world.world (its <state> block holds the world poses)."""
    root = ET.parse(OFFICE_SRC).getroot()
    w = root.find('world')
    model = [m for m in w.findall('model') if m.get('name') == 'test_model'][0]
    sizes = {}
    for link in model.findall('link'):
        size = link.find('collision/geometry/box/size')
        if size is not None:
            sizes[link.get('name')] = [float(v) for v in size.text.split()]
    state = [m for m in w.find('state').findall('model') if m.get('name') == 'test_model'][0]
    boxes = []
    for link in state.findall('link'):
        name = link.get('name')
        if name not in sizes or min(sizes[name][:2]) <= 0:   # walls deleted in the editor
            continue
        p = [float(v) for v in link.find('pose').text.split()]
        sx, sy, sz = sizes[name]
        boxes.append(dict(name=name, x=p[0], y=p[1], yaw=p[5], len=sx, th=sy, h=sz,
                          material='Gazebo/Bricks', wall=True))
    graphs = {'hall': dict(
        nodes={'w': (-5.0, 6.6), 'nw': (-2.0, 6.2), 'n': (0.7, 6.4), 'ne': (3.0, 5.4),
               'e': (3.2, 3.0), 'junction': (0.0, 3.0), 'sw': (-2.2, 3.2),
               'room': (6.6, 5.0), 'east': (7.6, 3.0)},
        edges=[('w', 'nw'), ('nw', 'n'), ('n', 'ne'), ('ne', 'e'), ('e', 'junction'),
               ('junction', 'sw'), ('sw', 'nw'), ('ne', 'room'), ('room', 'east')])}
    obstacles = [
        person('person_1', 'hall', 'n'),
        person('person_2', 'hall', 'east'),
    ]
    return dict(name='office', boxes=boxes, doors=[], graphs=graphs, obstacles=obstacles,
                starts=[(0.0, 0.0, 1.5708), (-4.5, 6.8, 0.0), (6.8, 6.8, 3.1416)],
                probes={'reachable': [(0.0, 0.0), (-4.5, 6.8), (6.8, 6.8), (7.5, 3.0)],
                        'unreachable': []},
                notes='Original office. Known unreachable pocket near (-5.0, 3.8).')


def person(name, graph, start, speed=0.45):
    return dict(name=name, graph=graph, start=start, len=0.45, th=0.45, h=1.6,
                speed=speed, speed_sd=0.10, dwell_mean=3.0, mode='random')


# ------------------------------------------------------------------ maze
def maze():
    nx, ny, cell, seed = 8, 6, 2.0, 7
    rng = random.Random(seed)
    # perfect maze by randomised depth-first search
    open_edges = set()
    seen = {(0, 0)}
    stack = [(0, 0)]
    while stack:
        cx, cy = stack[-1]
        nbrs = [(cx + dx, cy + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= cx + dx < nx and 0 <= cy + dy < ny and (cx + dx, cy + dy) not in seen]
        if not nbrs:
            stack.pop()
            continue
        n = rng.choice(nbrs)
        open_edges.add(frozenset(((cx, cy), n)))
        seen.add(n)
        stack.append(n)

    # pick a branch of 2-3 cells to cut off with a narrow gap (far from the start cell)
    adj = {(i, j): [] for i in range(nx) for j in range(ny)}
    for e in open_edges:
        a, b = tuple(e)
        adj[a].append(b)
        adj[b].append(a)

    def subtree(child, parent):
        out, todo = {child}, [child]
        while todo:
            c = todo.pop()
            for n in adj[c]:
                if n != parent and n not in out:
                    out.add(n)
                    todo.append(n)
        return out

    candidates = []
    for e in sorted(open_edges, key=lambda e: sorted(e)):
        a, b = sorted(e)
        for parent, child in ((a, b), (b, a)):
            sub = subtree(child, parent)
            if 2 <= len(sub) <= 3 and (0, 0) not in sub:
                dist = abs(child[0]) + abs(child[1])
                candidates.append((dist, parent, child, sub))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    _, narrow_parent, narrow_child, cut_cells = candidates[0]
    narrow_edge = frozenset((narrow_parent, narrow_child))

    # add three loops, never touching the cut-off branch
    walls_left = []
    for i in range(nx):
        for j in range(ny):
            for n in ((i + 1, j), (i, j + 1)):
                if n[0] < nx and n[1] < ny:
                    e = frozenset(((i, j), n))
                    if e not in open_edges and (i, j) not in cut_cells and n not in cut_cells:
                        walls_left.append(e)
    walls_left.sort(key=lambda e: sorted(e))
    loops = rng.sample(walls_left, 3)
    open_edges |= set(loops)

    W, H = nx * cell, ny * cell
    boxes = [wall('outer_s', 0, 0, W, 0), wall('outer_e', W, 0, W, H),
             wall('outer_n', W, H, 0, H), wall('outer_w', 0, H, 0, 0)]
    gap = 0.30      # below the planner's 0.36 m footprint diameter, and the robot body
    k = 0
    for i in range(nx):
        for j in range(ny):
            for n, (x1, y1, x2, y2) in (((i + 1, j), ((i + 1) * cell, j * cell, (i + 1) * cell, (j + 1) * cell)),
                                        ((i, j + 1), (i * cell, (j + 1) * cell, (i + 1) * cell, (j + 1) * cell))):
                if n[0] >= nx or n[1] >= ny:
                    continue
                e = frozenset(((i, j), n))
                if e == narrow_edge:     # wall with a 0.55 m slot in the middle
                    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                    ux, uy = (x2 - x1) / cell, (y2 - y1) / cell
                    h = gap / 2 + 0.075
                    boxes.append(wall(f'narrow_a', x1, y1, mx - ux * h, my - uy * h))
                    boxes.append(wall(f'narrow_b', mx + ux * h, my + uy * h, x2, y2))
                elif e not in open_edges:
                    boxes.append(wall(f'w{k}', x1, y1, x2, y2))
                    k += 1

    def centre(c):
        return (round(c[0] * cell + cell / 2, 3), round(c[1] * cell + cell / 2, 3))

    nodes = {f'c{i}_{j}': centre((i, j)) for i in range(nx) for j in range(ny)
             if (i, j) not in cut_cells}
    edges = []
    for e in sorted(open_edges, key=lambda e: sorted(e)):
        a, b = sorted(e)
        if a in cut_cells or b in cut_cells:
            continue
        edges.append((f'c{a[0]}_{a[1]}', f'c{b[0]}_{b[1]}'))
    graphs = {'corridors': dict(nodes=nodes, edges=edges)}
    obstacles = [person('person_1', 'corridors', f'c{nx - 1}_0', speed=0.4),
                 person('person_2', 'corridors', f'c{nx // 2}_{ny // 2}', speed=0.4)]
    starts = [(1.0, 1.0, 0.0), (W - 1.0, H - 1.0, 3.1416), (7.0, 1.0, 1.5708)]
    # make sure no start lands in the cut-off branch
    starts = [s for s in starts if (int(s[0] // cell), int(s[1] // cell)) not in cut_cells]
    return dict(name='maze', boxes=boxes, doors=[], graphs=graphs, obstacles=obstacles,
                starts=starts,
                probes={'reachable': [centre(c) for c in [(0, 0), (nx - 1, 0), (0, ny - 1)]
                                      if c not in cut_cells],
                        'unreachable': [centre(c) for c in sorted(cut_cells)]},
                notes=f'Seed {seed}. Branch {sorted(cut_cells)} lies behind a {gap} m gap '
                      f'(between cells {narrow_parent} and {narrow_child}).')


# ------------------------------------------------------------------ hall
def hall():
    W, H = 21.0, 15.0
    boxes = [wall('outer_s', 0, 0, W, 0), wall('outer_e', W, 0, W, H),
             wall('outer_n', W, H, 0, H), wall('outer_w', 0, H, 0, 0),
             # two partitions that make alcoves
             wall('part_a', 6.0, H, 6.0, H - 3.4), wall('part_b', 12.0, 0, 12.0, 3.4)]
    k = 0
    for px in (3, 6, 9, 12, 15, 18):
        for py in (3, 6, 9, 12):
            if (px, py) in ((6, 12), (12, 3)):      # replaced by the partitions' ends
                continue
            boxes.append(box(f'pillar{k}', px, py, 0.5, 0.5, h=2.5, material='Gazebo/Grey'))
            k += 1
    # planters in three corners, benches along the south wall, a reception counter
    for i, (x, y) in enumerate(((0.6, H - 0.6), (W - 0.6, 0.6), (W - 0.6, H - 0.6))):
        boxes += planter(f'planter{i}', x, y)
    boxes += bench('bench0', 7.5, 0.4, 1.6) + bench('bench1', 16.5, 0.4, 1.6)
    boxes += cabinet('counter', 3.0, H - 0.4, 1.8, 0.55, 1.05, material='Gazebo/Wood')
    lanes_x = [1.5, 4.5, 7.5, 10.5, 13.5, 16.5, 19.5]
    lanes_y = [1.5, 4.5, 7.5, 10.5, 13.5]
    nodes = {f'p{i}_{j}': (x, y) for i, x in enumerate(lanes_x) for j, y in enumerate(lanes_y)}
    edges = []
    for i in range(len(lanes_x)):
        for j in range(len(lanes_y)):
            if i + 1 < len(lanes_x):
                edges.append((f'p{i}_{j}', f'p{i + 1}_{j}'))
            if j + 1 < len(lanes_y):
                edges.append((f'p{i}_{j}', f'p{i}_{j + 1}'))
    blocked = {('p1_4', 'p2_4'), ('p3_0', 'p4_0')}      # would cross a partition
    edges = [e for e in edges if e not in blocked]
    graphs = {'lanes': dict(nodes=nodes, edges=edges)}
    obstacles = [person('person_1', 'lanes', 'p3_4'), person('person_2', 'lanes', 'p4_2'),
                 person('person_3', 'lanes', 'p1_1')]
    return dict(name='hall', boxes=boxes, doors=[], graphs=graphs, obstacles=obstacles,
                starts=[(1.5, 1.5, 0.0), (W - 1.5, H - 1.5, 3.1416), (9.0, 1.5, 1.5708)],
                probes={'reachable': [(1.5, 1.5), (W - 1.5, H - 1.5), (3.0, H - 1.5),
                                      (W - 1.5, 1.5)],
                        'unreachable': []},
                notes='Open hall 21 x 15 m, 22 pillars, 2 partitions, 3 walkers.')


# ------------------------------------------------------------------ doors
def doors():
    room_w, room_d, corr, door_w = 6.0, 5.5, 2.0, 1.0
    W, H = 3 * room_w, 2 * room_d + corr
    cy0, cy1 = room_d, room_d + corr          # corridor walls
    cmid = (cy0 + cy1) / 2
    boxes = [wall('outer_s', 0, 0, W, 0), wall('outer_e', W, 0, W, H),
             wall('outer_n', W, H, 0, H), wall('outer_w', 0, H, 0, 0)]
    for side, yw in (('s', cy0), ('n', cy1)):
        x = 0.0
        for r in range(3):                    # corridor wall split by one doorway per room
            dc = r * room_w + room_w / 2
            boxes.append(wall(f'cw_{side}{r}', x, yw, dc - door_w / 2, yw))
            x = dc + door_w / 2
        boxes.append(wall(f'cw_{side}3', x, yw, W, yw))
        for r in (1, 2):                      # partitions; s0-s1 has an inner doorway
            px = r * room_w
            if side == 's' and r == 1:
                boxes.append(wall('part_s1a', px, 0, px, 2.0))
                boxes.append(wall('part_s1b', px, 3.0, px, cy0))
            elif side == 's':
                boxes.append(wall(f'part_s{r}', px, 0, px, cy0))
            else:
                boxes.append(wall(f'part_n{r}', px, cy1, px, H))
    rng = random.Random(11)
    for i in range(3):
        x = i * room_w + room_w / 2
        boxes += bookshelf(f'books_s{i}', x, 0.3, 1.6, yaw=0.0, rng=rng)
        boxes += bookshelf(f'books_n{i}', x, H - 0.3, 1.6, yaw=3.1416, rng=rng)
    boxes += desk('desk_s0', 1.4, 2.6, 1.2, 0.7) + desk('desk_s1', 10.8, 4.0, 1.0, 0.6)
    boxes += desk('desk_s2', 16.4, 2.6, 1.2, 0.7, yaw=1.5708)
    boxes += cabinet('cab_s2', 12.6, 0.9, 0.6, 0.5, 1.1)
    boxes += desk('desk_n0', 1.5, 10.5, 1.2, 0.7) + desk('desk_n1', 10.6, 10.5, 1.2, 0.7)
    boxes += sofa('sofa_n2', W - 0.55, 10.6, 1.6, yaw=1.5708)
    for side, yw in (('s', cy0), ('n', cy1)):
        for r in range(3):
            boxes += door_frame(f'frame_{side}{r}', r * room_w + room_w / 2, yw, 0.0,
                                door_w - 0.15)        # clear opening between wall ends
    door_list = []
    for name, dc, yw in (('door_s0', 3.0, cy0), ('door_s2', 15.0, cy0),
                         ('door_n0', 3.0, cy1), ('door_n1', 9.0, cy1)):
        off = -DOOR_OFFSET if yw == cy0 else DOOR_OFFSET     # panel on the room side
        door_list.append(dict(name=name, closed=(dc, yw + off, 0.0),
                              open=(dc + 1.15, yw + off, 0.0), len=door_w + 0.1, th=0.08,
                              h=2.05, mean_closed=60.0, mean_open=90.0, initial='random',
                              transition_s=1.5))
    nodes = {f'k{i}': (x, cmid) for i, x in enumerate([1.5, 4.5, 7.5, 10.5, 13.5, 16.5])}
    edges = [(f'k{i}', f'k{i + 1}') for i in range(5)]
    graphs = {'corridor': dict(nodes=nodes, edges=edges)}
    obstacles = [person('person_1', 'corridor', 'k3', speed=0.35)]
    rooms_y = (room_d / 2, cy1 + room_d / 2)
    return dict(name='doors', boxes=boxes, doors=door_list, graphs=graphs, obstacles=obstacles,
                starts=[(1.0, cmid, 0.0), (W - 1.0, cmid, 3.1416), (9.0, 2.5, 1.5708)],
                probes={'reachable': [(r * room_w + room_w / 2, y) for y in rooms_y
                                      for r in range(3)] + [(1.0, cmid)],
                        'unreachable': []},
                notes='18 x 13 m. Doors s0, s2, n0, n1 switch between open and closed at '
                      'random (mean closed 60 s, mean open 90 s). Rooms s0 and s1 are linked '
                      'by an inner doorway, so room s0 stays reachable when door_s0 is shut.')


# ------------------------------------------------------------------ warehouse
def warehouse():
    W, H = 20.0, 14.0
    boxes = [wall('outer_s', 0, 0, W, 0), wall('outer_e', W, 0, W, H),
             wall('outer_n', W, H, 0, H), wall('outer_w', 0, H, 0, 0)]
    # three rack rows (0.8 m deep), two 5 m blocks each, 1.6 m cross aisle between blocks
    rng = random.Random(23)
    rows = (3.6, 7.1, 10.6)
    for r, y in enumerate(rows):
        boxes += rack(f'rack{r}a', 3.75, y, 5.0, 0.8, rng=rng)
        boxes += rack(f'rack{r}b', 10.35, y, 5.0, 0.8, rng=rng)
    # small office in the bottom-right corner, 1.2 m roller door facing north
    boxes += [wall('office_w', 16.0, 0, 16.0, 3.0),
              wall('office_n1', 16.0, 3.0, 17.4, 3.0),
              wall('office_n2', 18.6, 3.0, W, 3.0)]
    boxes += door_frame('frame_office', 18.0, 3.0, 0.0, 1.05, h=2.0)
    boxes += desk('office_desk', 18.3, 0.75, 1.2, 0.6)
    # pallet stacks against rack faces and walls
    for i, (x, y, sx, sy) in enumerate([(3.0, 2.98, 0.6, 0.4), (10.5, 4.23, 0.6, 0.45),
                                        (4.0, 10.0, 0.5, 0.35), (0.45, 7.3, 0.5, 0.6),
                                        (19.5, 8.0, 0.6, 0.6), (0.45, 13.3, 0.5, 0.6)]):
        boxes += crates(f'crates{i}', x, y, sx, sy, 0.8, rng=rng)
    door_list = [dict(name='roller_door', closed=(18.0, 3.0 + DOOR_OFFSET, 0.0),
                      open=(18.0, 3.0 + DOOR_OFFSET, 0.0), len=1.3, th=0.08, h=1.95,
                      lift_height=1.95, mean_closed=45.0, mean_open=75.0,
                      initial='closed', transition_s=3.0, lift=True)]
    nodes = {'a': (2.2, 1.6), 'b': (7.05, 1.6), 'c': (14.2, 1.6),
             'i': (2.2, 5.35), 'j': (7.05, 5.35), 'd': (14.2, 5.35), 'm': (18.0, 5.35),
             'l': (2.2, 8.85), 'k': (7.05, 8.85), 'e': (14.2, 8.85),
             'h': (2.2, 12.5), 'g': (7.05, 12.5), 'f': (14.2, 12.5), 'n': (18.0, 11.0)}
    edges = [('a', 'b'), ('b', 'c'), ('i', 'j'), ('j', 'd'), ('d', 'm'), ('l', 'k'), ('k', 'e'),
             ('h', 'g'), ('g', 'f'), ('b', 'j'), ('j', 'k'), ('k', 'g'), ('c', 'd'), ('d', 'e'),
             ('e', 'f'), ('m', 'n'), ('n', 'f')]
    graphs = {'aisles': dict(nodes=nodes, edges=edges)}
    forklift = dict(len=0.9, th=0.6, h=1.2, speed=0.5, speed_sd=0.1, dwell_mean=5.0, mode='random')
    obstacles = [dict(name='forklift_1', graph='aisles', start='f', **forklift),
                 dict(name='forklift_2', graph='aisles', start='c', **forklift)]
    return dict(name='warehouse', boxes=boxes, doors=door_list, graphs=graphs,
                obstacles=obstacles,
                starts=[(0.7, 0.7, 0.0), (19.0, 13.0, 3.1416), (3.75, 5.35, 0.0)],
                probes={'reachable': [(0.7, 0.7), (19.0, 13.0), (3.75, 5.35), (17.0, 6.0),
                                      (7.05, 7.1)],
                        'office': [(18.0, 1.5)], 'unreachable': []},
                notes='20 x 14 m. Rack rows, cross aisle, pallet stacks, two forklifts; the '
                      'corner office is only reachable while the roller door is up.')


def decorated(make):
    """Apply the world's style: wall material, a floor and framed pictures (decoration only)."""
    def build():
        w = make()
        st = STYLE[w['name']]
        rng = random.Random(f"pictures-{w['name']}")
        walls = [b for b in w['boxes'] if b.get('wall')]
        if st['wall']:
            for b in walls:
                b['material'] = st['wall']
        x0, y0, x1, y1 = bounds(w)
        w['visuals'] = [floor(w, st['floor'])] + pictures(walls, w['boxes'],
                                                          ((x0 + x1) / 2, (y0 + y1) / 2), rng)
        return w
    build.__name__ = make.__name__
    return build


WORLDS = [decorated(f) for f in (office, maze, hall, doors, warehouse)]


# ------------------------------------------------------------------ writers
HEADER = """<?xml version="1.0"?>
<!-- Generated by tools/generate_worlds.py - edit that file, not this one. -->
<sdf version="1.7">
  <world name="default">
    <plugin name="gazebo_ros_init" filename="libgazebo_ros_init.so">
      <ros><argument>--ros-args</argument></ros>
    </plugin>
    <plugin name="gazebo_ros_factory" filename="libgazebo_ros_factory.so"/>
    <!-- needed by the dynamics node to move doors and obstacles -->
    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">
      <ros><namespace>/</namespace></ros>
      <update_rate>1.0</update_rate>
    </plugin>
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>
    <physics type="ode">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate>
    </physics>
"""


# Walls, furniture and doors are slippery for the wheels (Gazebo uses the lower of the two
# friction values): a wheel pressed against a wall slides along it instead of climbing it.
SLIPPERY = '<surface><friction><ode><mu>0.1</mu><mu2>0.1</mu2></ode></friction></surface>'


def part_xml(b):
    """One box as a collision (if solid) and a visual, posed inside the model's single link."""
    size = f"{b['len']:.4f} {b['th']:.4f} {b['h']:.3f}"
    z = b.get('z0', 0.0) + b['h'] / 2
    pose = f"<pose>{b['x']:.4f} {b['y']:.4f} {z:.4f} 0 0 {b['yaw']:.5f}</pose>"
    geo = f'<geometry><box><size>{size}</size></box></geometry>'
    out = ''
    if b.get('collide', True):
        out += f'        <collision name="{b["name"]}_c">{pose}{geo}{SLIPPERY}</collision>\n'
    out += (f'        <visual name="{b["name"]}_v">{pose}{geo}<material><script>'
            f'<uri>file://media/materials/scripts/gazebo.material</uri>'
            f'<name>{b["material"]}</name></script></material></visual>\n')
    return out


def model_xml(name, parts):
    """A static model with ONE link holding every part: far lighter for Gazebo than a link each."""
    return ''.join([f'    <model name="{name}">\n      <static>true</static>\n      <link name="body">\n']
                   + [part_xml(b) for b in parts] + ['      </link>\n    </model>\n'])


def world_sdf(w):
    return (HEADER + model_xml('layout', w['boxes']) + model_xml('decor', w['visuals'])
            + '  </world>\n</sdf>\n')


def office_sdf(w):
    """The original office file with the state plugin and decoration added (walls untouched)."""
    text = OFFICE_SRC.read_text()
    plugin = ('    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">\n'
              '      <ros><namespace>/</namespace></ros>\n'
              '      <update_rate>1.0</update_rate>\n    </plugin>\n')
    anchor = '<plugin name="gazebo_ros_factory" filename="libgazebo_ros_factory.so"/>'
    assert anchor in text, 'factory plugin line not found in custom_world.world'
    text = text.replace('<name>Gazebo/Bricks</name>', f"<name>{STYLE['office']['wall']}</name>")
    # office wall collisions have empty <ode/> friction blocks; make them slippery like the rest
    text = re.sub(r'<friction>(\s*)<torsional>(\s*)<ode/>(\s*)</torsional>(\s*)<ode/>(\s*)</friction>',
                  r'<friction>\1<torsional>\2<ode/>\3</torsional>\4'
                  r'<ode><mu>0.1</mu><mu2>0.1</mu2></ode>\5</friction>', text)
    return text.replace(anchor, anchor + '\n' + plugin + model_xml('decor', w['visuals']), 1)


def scenario(w):
    def r(v):
        return round(float(v), 4)
    return {
        'world': w['name'],
        'notes': w['notes'],
        'starts': [[r(x), r(y), r(t)] for x, y, t in w['starts']],
        'graphs': {g: {'nodes': {k: [r(x), r(y)] for k, (x, y) in d['nodes'].items()},
                       'edges': [list(e) for e in d['edges']]}
                   for g, d in w['graphs'].items()},
        'obstacles': [{k: (r(v) if isinstance(v, float) else v) for k, v in o.items()}
                      for o in w['obstacles']],
        'doors': [{k: ([r(a) for a in v] if isinstance(v, tuple) else
                       (r(v) if isinstance(v, float) else v)) for k, v in d.items()}
                  for d in w['doors']],
    }


def main():
    (PKG / 'worlds').mkdir(exist_ok=True)
    (PKG / 'scenarios').mkdir(exist_ok=True)
    for make in WORLDS:
        w = make()
        sdf = office_sdf(w) if w['name'] == 'office' else world_sdf(w)
        (PKG / 'worlds' / f"{w['name']}.world").write_text(sdf)
        with open(PKG / 'scenarios' / f"{w['name']}.yaml", 'w') as f:
            yaml.safe_dump(scenario(w), f, sort_keys=False, width=100, default_flow_style=None)
        print(f"{w['name']:10s} {len(w['boxes']):3d} boxes  {len(w['doors'])} doors  "
              f"{len(w['obstacles'])} moving  {len(w['starts'])} starts  | {w['notes']}")


if __name__ == '__main__':
    main()
