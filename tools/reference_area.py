#!/usr/bin/env python3
"""
Ground-truth map size per world, for coverage = mapped free cells / reference free cells.

    python3 reference_area.py          # writes reference_cells.yaml next to this file

The reference is the number of 0.05 m cells (the SLAM resolution) that are free in the world
geometry and connected to start pose 0 with every door open, counting only what the lidar can
see (check_worlds.occupancy). No inflation: SLAM marks free space right up to the walls. Re-run
after any world change (generate_worlds.py, then check_worlds.py, then this).
"""
from pathlib import Path

import yaml

import check_worlds as cw
import generate_worlds as gen

HALF_CELL = cw.RES / 2      # a cell whose centre is within half a cell of a wall reads occupied


def reference_cells(world):
    g = cw.Grid(world)
    occ = cw.occupancy(world, g, 'open', HALF_CELL)
    s0 = world['starts'][0]
    return int(cw.flood(occ, g.cell(s0[0], s0[1])).sum())


def main():
    out = Path(__file__).resolve().parent / 'reference_cells.yaml'
    ref = {}
    for make in gen.WORLDS:
        w = make()
        ref[w['name']] = reference_cells(w)
        print(f"{w['name']:10} {ref[w['name']]:7d} cells  ({ref[w['name']] * cw.RES ** 2:.1f} m^2)")
    out.write_text('# free cells (0.05 m) reachable from start 0, doors open; reference_area.py\n'
                   + yaml.safe_dump(ref, sort_keys=False))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
