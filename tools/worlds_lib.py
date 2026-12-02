#!/usr/bin/env python3
"""
Shared geometry for the test worlds.

A world is described by a plain dict:

  name      short name, also the file stem (office, maze, hall, doors, warehouse)
  boxes     static boxes: dict(name, x, y, yaw, len, th, h, material)
            (walls, pillars, shelves, clutter; len along the box's own x axis)
  doors     sliding doors: dict(name, closed=(x, y, yaw), open=(x, y, yaw), len, th)
  graphs    named waypoint graphs for moving obstacles:
            {graph_name: dict(nodes={id: (x, y)}, edges=[(a, b), ...])}
  obstacles moving obstacles: dict(name, graph, start, len, th, speed, speed_sd,
            dwell_mean, mode)  mode = 'random' (random walk on the graph)
  starts    robot start poses [(x, y, yaw), ...]
  probes    named points used by check_worlds.py to confirm the layout:
            {'reachable': [(x, y), ...], 'unreachable': [(x, y), ...]}

generate_worlds.py turns these into Gazebo .world files and scenario .yaml files;
check_worlds.py rasterises them the way the navigation stack sees them.
"""
import math

WALL_TH = 0.15
WALL_H = 2.5


def wall(name, x1, y1, x2, y2, th=WALL_TH, h=WALL_H, material='Gazebo/Bricks'):
    """Straight wall between two end points (extended by th/2 at each end so corners close)."""
    L = math.hypot(x2 - x1, y2 - y1)
    return dict(name=name, x=(x1 + x2) / 2, y=(y1 + y2) / 2,
                yaw=math.atan2(y2 - y1, x2 - x1), len=L + th, th=th, h=h,
                material=material, wall=True)


def box(name, x, y, sx, sy, h=1.0, yaw=0.0, material='Gazebo/Grey'):
    return dict(name=name, x=x, y=y, yaw=yaw, len=sx, th=sy, h=h, material=material)


def corners(b, grow=0.0):
    """Corner points of a box dict (or anything with x, y, yaw, len, th)."""
    c, s = math.cos(b['yaw']), math.sin(b['yaw'])
    L, T = b['len'] / 2 + grow, b['th'] / 2 + grow
    return [(b['x'] + c * a - s * t, b['y'] + s * a + c * t)
            for a, t in ((-L, -T), (L, -T), (L, T), (-L, T))]


def door_box(d, state):
    x, y, yaw = d[state]
    return dict(x=x, y=y, yaw=yaw, len=d['len'], th=d['th'])


def bounds(world):
    xs, ys = [], []
    for b in world['boxes']:
        for px, py in corners(b):
            xs.append(px)
            ys.append(py)
    return min(xs), min(ys), max(xs), max(ys)


# ------------------------------------------------------------------ furniture and decoration
# The lidar scans at 0.18 m and the robot is about 0.25 m tall. Anything solid must therefore
# either stand on the floor (z0 = 0, the lidar sees it) or start at least OVERHEAD m up
# (the robot drives underneath, like a table top). Nothing in between: that would be an
# obstacle the robot hits but cannot see. Pure decoration has collide=False.
OVERHEAD = 0.35


def part(name, cx, cy, yaw, dx, dy, sx, sy, h, z0=0.0, material='Gazebo/Wood', collide=True):
    """A box placed at offset (dx, dy) in the frame of a piece centred at (cx, cy, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    assert z0 == 0.0 or z0 >= OVERHEAD or not collide, f'{name}: invisible obstacle at z0={z0}'
    return dict(name=name, x=cx + c * dx - s * dy, y=cy + s * dx + c * dy, yaw=yaw,
                len=sx, th=sy, h=h, z0=z0, material=material, collide=collide)


def table(p, x, y, w, d, yaw=0.0, h=0.74, material='Gazebo/Wood'):
    """Four legs (seen by the lidar as four dots) and a top the robot can pass under."""
    out = [part(f'{p}_top', x, y, yaw, 0, 0, w, d, 0.04, z0=h - 0.04, material=material)]
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        out.append(part(f'{p}_leg{i}', x, y, yaw, sx * (w / 2 - 0.05), sy * (d / 2 - 0.05),
                        0.05, 0.05, h - 0.04, material='Gazebo/DarkGrey'))
    return out


def desk(p, x, y, w, d, yaw=0.0, h=0.74):
    """Desk with solid pedestals and a modesty panel down to the floor: the lidar sees its whole
    outline, so the robot cannot drive into the leg space and get trapped turning round.
    (A table on four thin legs shows up as four dots and invites exactly that.)"""
    return [part(f'{p}_body', x, y, yaw, 0, 0, w, d, h - 0.04, material='Gazebo/Wood'),
            part(f'{p}_top', x, y, yaw, 0, 0, w + 0.06, d + 0.06, 0.04, z0=h - 0.04,
                 material='Gazebo/Wood', collide=False)]


def cabinet(p, x, y, w, d, h, yaw=0.0, material='Gazebo/Wood'):
    return [part(p, x, y, yaw, 0, 0, w, d, h, material=material)]


def bookshelf(p, x, y, w, yaw=0.0, rng=None):
    """Solid bookcase with coloured 'books' on the front face (decoration)."""
    d, h = 0.35, 1.9
    out = [part(p, x, y, yaw, 0, 0, w, d, h, material='Gazebo/Wood')]
    colours = ['Gazebo/Red', 'Gazebo/Blue', 'Gazebo/Green', 'Gazebo/Yellow', 'Gazebo/White',
               'Gazebo/Black', 'Gazebo/Orange']
    for lvl, z in enumerate((0.45, 0.85, 1.25, 1.65)):
        xpos = -w / 2 + 0.06
        k = 0
        while xpos < w / 2 - 0.1:
            bw = rng.uniform(0.12, 0.32) if rng else 0.2      # a run of books in one colour
            bh = rng.uniform(0.18, 0.3) if rng else 0.25
            out.append(part(f'{p}_b{lvl}_{k}', x, y, yaw, xpos + bw / 2, -d / 2 - 0.006, bw, 0.012,
                            bh, z0=z, material=rng.choice(colours) if rng else colours[k % 7],
                            collide=False))
            xpos += bw + 0.008
            k += 1
    return out


def sofa(p, x, y, w, yaw=0.0):
    d = 0.8
    return [part(f'{p}_base', x, y, yaw, 0, 0, w, d, 0.42, material='Gazebo/Blue'),
            part(f'{p}_back', x, y, yaw, 0, d / 2 - 0.1, w, 0.2, 0.4, z0=0.42,
                 material='Gazebo/Blue', collide=False),
            part(f'{p}_armL', x, y, yaw, -w / 2 + 0.1, 0, 0.2, d, 0.2, z0=0.42,
                 material='Gazebo/Blue', collide=False),
            part(f'{p}_armR', x, y, yaw, w / 2 - 0.1, 0, 0.2, d, 0.2, z0=0.42,
                 material='Gazebo/Blue', collide=False)]


def planter(p, x, y):
    return [part(f'{p}_pot', x, y, 0, 0, 0, 0.5, 0.5, 0.55, material='Gazebo/DarkGrey'),
            part(f'{p}_leaves', x, y, 0.4, 0, 0, 0.42, 0.42, 0.5, z0=0.55,
                 material='Gazebo/Green', collide=False)]


def bench(p, x, y, w, yaw=0.0):
    return [part(f'{p}_seat', x, y, yaw, 0, 0, w, 0.4, 0.05, z0=0.42, material='Gazebo/Wood'),
            part(f'{p}_legL', x, y, yaw, -w / 2 + 0.1, 0, 0.06, 0.36, 0.42,
                 material='Gazebo/DarkGrey'),
            part(f'{p}_legR', x, y, yaw, w / 2 - 0.1, 0, 0.06, 0.36, 0.42,
                 material='Gazebo/DarkGrey')]


def rack(p, x, y, L, D, yaw=0.0, rng=None):
    """Pallet racking: a solid base (what the lidar sees) with open shelves and cartons above."""
    out = [part(f'{p}_base', x, y, yaw, 0, 0, L, D, 0.5, material='Gazebo/DarkGrey')]
    n_bays = max(1, int(round(L / 1.35)))
    for i in range(n_bays + 1):
        out.append(part(f'{p}_up{i}', x, y, yaw, -L / 2 + i * L / n_bays, 0, 0.08, D, 2.0,
                        z0=0.5, material='Gazebo/Orange'))
    for lvl, z in enumerate((1.0, 1.5, 2.0)):
        out.append(part(f'{p}_beam{lvl}', x, y, yaw, 0, 0, L, D, 0.05, z0=z,
                        material='Gazebo/Blue'))
        for i in range(n_bays):
            if rng and rng.random() < 0.25:
                continue                      # some bays left empty
            cx = -L / 2 + (i + 0.5) * L / n_bays
            ch = rng.uniform(0.25, 0.42) if rng else 0.35
            out.append(part(f'{p}_ctn{lvl}_{i}', x, y, yaw, cx, 0, L / n_bays - 0.25, D - 0.15,
                            ch, z0=z + 0.05, material='Gazebo/Wood', collide=False))
    return out


def crates(p, x, y, sx, sy, h, rng=None):
    """A stack of cartons on a pallet; solid from the floor up."""
    out = [part(f'{p}_stack', x, y, 0, 0, 0, sx, sy, h, material='Gazebo/WoodPallet')]
    if rng and rng.random() < 0.6:
        out.append(part(f'{p}_top', x, y, rng.uniform(-0.4, 0.4), 0, 0, sx * 0.6, sy * 0.6, 0.3,
                        z0=h, material='Gazebo/Wood', collide=False))
    return out


PICTURE_MATERIALS = ['Gazebo/Wood', 'Gazebo/Red', 'Gazebo/Blue', 'Gazebo/Green',
                     'Gazebo/Yellow', 'Gazebo/Orange', 'Gazebo/WoodPallet', 'Gazebo/Black',
                     'Gazebo/White', 'Gazebo/Purple']


def _axes(b):
    c, s = math.cos(b['yaw']), math.sin(b['yaw'])
    return [(c, s), (-s, c)]


def rects_overlap(a, b, gap=0.0):
    """True if two boxes overlap in plan view (separating-axis test), with a safety gap."""
    pa, pb = corners(a, gap / 2), corners(b, gap / 2)
    for ax, ay in _axes(a) + _axes(b):
        da = [px * ax + py * ay for px, py in pa]
        db = [px * ax + py * ay for px, py in pb]
        if max(da) <= min(db) or max(db) <= min(da):
            return False
    return True


def z_overlap(a, b):
    a0, b0 = a.get('z0', 0.0), b.get('z0', 0.0)
    return a0 < b0 + b['h'] and b0 < a0 + a['h']


def pictures(walls, others, centre, rng, spacing=3.0, z0=1.0, materials=PICTURE_MATERIALS):
    """Framed 'pictures' on wall faces (decoration only). They give the camera texture to
    track and make otherwise identical corridors look different. Outer walls get them on the
    inside only. A picture is dropped if it would touch any other wall, furniture, frame or
    picture, so nothing pokes through anything."""
    out = []
    cx0, cy0 = centre
    for wl in walls:
        if wl['len'] < 1.6 or wl.get('z0', 0.0) != 0.0 or wl['h'] < 1.8:
            continue
        n = max(1, int(wl['len'] // spacing))
        c, s = math.cos(wl['yaw']), math.sin(wl['yaw'])
        nx, ny = -s, c                                    # wall normal
        outer = wl['name'].startswith('outer')
        for i in range(n):
            if rng.random() < 0.3:
                continue
            w = rng.uniform(0.5, min(1.1, wl['len'] - 0.9))
            along = -wl['len'] / 2 + (i + 0.5) * wl['len'] / n + rng.uniform(-0.3, 0.3)
            # keep clear of the wall ends, where other walls join
            along = max(-wl['len'] / 2 + w / 2 + 0.45, min(wl['len'] / 2 - w / 2 - 0.45, along))
            px, py = wl['x'] + c * along, wl['y'] + s * along
            sides = [1, -1] if not outer else [1 if (cx0 - px) * nx + (cy0 - py) * ny > 0 else -1]
            for side in sides:
                if not outer and rng.random() < 0.4:
                    continue
                h = rng.uniform(0.4, 0.8)
                zp = z0 + rng.uniform(-0.1, 0.3)
                face = wl['th'] / 2
                tag = f"{wl['name']}_{i}_{'a' if side > 0 else 'b'}"
                # frame sits on the wall face (1 mm off), the picture in front of the frame
                frame = dict(name=f'frame_{tag}', x=px + nx * side * (face + 0.004),
                             y=py + ny * side * (face + 0.004), yaw=wl['yaw'], len=w + 0.08,
                             th=0.006, h=h + 0.08, z0=zp - 0.04, material='Gazebo/Black',
                             collide=False)
                pic = dict(name=f'pic_{tag}', x=px + nx * side * (face + 0.012),
                           y=py + ny * side * (face + 0.012), yaw=wl['yaw'], len=w, th=0.008,
                           h=h, z0=zp, material=rng.choice(materials), collide=False)
                if any(rects_overlap(frame, o, 0.02) and z_overlap(frame, o)
                       for o in others + out if o is not wl):
                    continue
                out += [frame, pic]
    return out


def floor(world, material, margin=0.0):
    x0, y0, x1, y1 = bounds(world)
    return dict(name='floor', x=(x0 + x1) / 2, y=(y0 + y1) / 2, yaw=0.0, len=x1 - x0 - margin,
                th=y1 - y0 - margin, h=0.004, z0=0.001, material=material, collide=False)


def door_frame(p, x, y, yaw, gap, wall_th=WALL_TH, h=2.1, wall_h=WALL_H):
    """Wooden trim round a doorway whose clear opening is `gap` wide, plus a lintel filling the
    wall above it. Every piece only touches the wall (trim on the faces and in the reveals,
    the lintel exactly between the wall ends), so nothing overlaps anything."""
    out = []
    t, w = 0.01, 0.08                     # trim thickness and width
    for sgn, side in ((-1, 'L'), (1, 'R')):
        edge = sgn * gap / 2
        # reveal: covers the cut end of the wall, inside the opening
        out.append(part(f'{p}_reveal{side}', x, y, yaw, edge - sgn * t / 2, 0, t, wall_th + 2 * t, h,
                        material='Gazebo/Wood', collide=False))
        for fs in (-1, 1):                # trim on both faces of the wall
            out.append(part(f'{p}_trim{side}{"ab"[fs > 0]}', x, y, yaw, edge + sgn * w / 2,
                            fs * (wall_th / 2 + t / 2), w, t, h, material='Gazebo/Wood',
                            collide=False))
    out.append(part(f'{p}_lintel', x, y, yaw, 0, 0, gap, wall_th - 0.004, wall_h - h, z0=h,
                    material='Gazebo/White'))
    for fs in (-1, 1):                    # head trim across the top on both faces
        out.append(part(f'{p}_head{"ab"[fs > 0]}', x, y, yaw, 0, fs * (wall_th / 2 + t / 2),
                        gap + 2 * w, t, w, z0=h, material='Gazebo/Wood', collide=False))
    return out


# a door panel (0.08 thick) centred this far from the wall's centre line clears the wall face
# (0.075) and the frame posts (0.085) by 5 mm
DOOR_OFFSET = 0.13
