"""Evaluate the two position costs at certified and actually held member positions."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from formation.paper_formation.config import CONFIG
from formation.paper_formation.paper_costs import distance_penalty
from formation.paper_formation.world import World

OUT = ROOT / "results/three_routes/mppi_tracking_u/fixed_reference"
BASE = ROOT / "results/three_routes/mlp_critic_u_500s/kernel/rrt_affine/seed_0"


def position_costs(world, positions, targets):
    clearance = world.clearance(positions)
    tracking = np.linalg.norm(positions-targets, axis=1) * CONFIG.guidance_weight
    obstacle = distance_penalty(clearance, .4, .8, 2600., 1.8)
    return clearance, tracking, obstacle


def min_separation(positions):
    i, j = np.triu_indices(len(positions), 1)
    return float(np.linalg.norm(positions[i]-positions[j], axis=1).min())


def main():
    with np.load(BASE/"trajectory.npz") as trace:
        known = trace["known_history"]
        dt = float(trace["dt"])
        period = float(trace["perception_period"])
    stride = round(period/dt)
    summary = {}
    for file in sorted(OUT.glob("window_*_fixed.npz")):
        t = int(file.stem.split("_")[1])
        with np.load(file) as data:
            path = data["fixed_reference"]
            actual = data["actual"][:, :, :2]
        target = path[-1]
        tick = (len(path)-1)*stride + round(5/dt)
        world = World("history_deadend", map_seed=1)
        world.known[:] = known[t]
        world.occupied[:] = world.truth & world.known
        world._dirty = True
        for positions in actual[:tick+1:stride]:
            world.observe(positions)
        cr, _, ref_obstacle = position_costs(world, target, target)
        cx, tracking, obstacle = position_costs(world, actual[tick], target)
        summary[t] = dict(time_after_capture_s=tick*dt, ref_clearance=cr.tolist(), actual_clearance=cx.tolist(),
                          tracking_at_actual=tracking.tolist(), obstacle_at_actual=obstacle.tolist(),
                          obstacle_at_ref=ref_obstacle.tolist(),
                          stage_tracking_plus_obstacle_difference=(tracking+obstacle-ref_obstacle).tolist(),
                          min_pair_target=min_separation(target), min_pair_actual=min_separation(actual[tick]))
    (OUT/"hold_cost_audit.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
