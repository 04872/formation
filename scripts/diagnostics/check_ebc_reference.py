"""Compare ordinary MAPF makespan against the authors' CBS-M(EBC,MC).

Reproduce with:
  git clone https://github.com/maliahamir/CBS-Makespan-Versions.git /tmp/cbs_makespan_reference
  git -C /tmp/cbs_makespan_reference checkout 5e33c390ba1f696dbed55f2c060e28e6f38225fb
  cmake -S '/tmp/cbs_makespan_reference/CBSm(EBC,MC)' -B /tmp/cbs_reference_build
  cmake --build /tmp/cbs_reference_build -j4
  python -m scripts.diagnostics.check_ebc_reference /tmp/cbs_reference_build/cbs
"""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from formation.bary_prune.curve_lattice import build_lattice
from formation.bary_prune.ebc_cbs import EBCCBS


CASES = (
    ('swap', ('....', '....', '....'), ((0, 1), (3, 1)), ((3, 1), (0, 1))),
    ('cross', ('.....', '.....', '.....', '.....', '.....'),
     ((0, 2), (2, 0)), ((4, 2), (2, 4))),
    ('wall', ('.....', '.@@@.', '.....', '.@@@.', '.....'),
     ((0, 0), (4, 4)), ((4, 4), (0, 0))),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference_executable', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='ebc-reference-') as tmp:
        tmp = Path(tmp)
        for name, rows, starts, goals in CASES:
            height, width = len(rows), len(rows[0])
            mapfile = tmp / f'{name}.map'
            scenfile = tmp / f'{name}.scen'
            mapfile.write_text(f'type octile\nheight {height}\nwidth {width}\nmap\n' + '\n'.join(rows) + '\n')
            scenario = ['version 1']
            for (sx, sy), (gx, gy) in zip(starts, goals):
                scenario.append(f'0\t{name}.map\t{width}\t{height}\t{sx}\t{sy}\t{gx}\t{gy}\t1')
            scenfile.write_text('\n'.join(scenario) + '\n')
            out = subprocess.run([str(args.reference_executable), '-m', str(mapfile), '-a', str(scenfile),
                                  '-k', str(len(starts)), '-t', '30', '--heuristics', 'Zero',
                                  '--prioritizingConflicts', '0', '--bypass', '0',
                                  '--rectangleReasoning', 'None', '--corridorReasoning', 'None',
                                  '--targetReasoning', '0'], text=True, capture_output=True, check=True)
            match = re.search(r'makespan cost:(-?\d+)', out.stdout)
            if match is None:
                raise RuntimeError(out.stdout + out.stderr)
            reference = int(match.group(1))
            boxes = [(x+.6, x+1.4, y+.6, y+1.4) for y, row in enumerate(rows)
                     for x, char in enumerate(row) if char == '@']
            lat = build_lattice((0, width+1, 0, height+1), [], boxes,
                                spacing=1., radius=.05, polyline=True)
            start_ids = [lat.node(x+1, y+1, 0) for x, y in starts]
            goal_ids = [lat.node(x+1, y+1, 0) for x, y in goals]
            solver = EBCCBS(lat, None, start_ids, goal_ids, 0., .05,
                            perf_counter()+30, mapf=True)
            status, _, makespan = solver.solve()
            print(f'{name}: reference={reference} adapted={makespan} status={status}')
            if status != 'success' or makespan != reference:
                raise AssertionError(f'{name}: authors and adaptation differ')


if __name__ == '__main__':
    main()
