"""Plot reference and tracked differential-drive formation trajectories.

Usage: python -m scripts.visualization.plot_curve_cbs RESULTS_DIRECTORY
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np


def _plot(meta, time, poses, output, title):
    bounds = meta['bounds']
    radius = float(meta['radius'])
    count = poses.shape[1]
    fig, ax = plt.subplots(figsize=(10, 7), layout='constrained')
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.grid(color='#dce2e8', linewidth=.6, zorder=0)
    for cx, cy, r in meta['circles']:
        ax.add_patch(Circle((cx, cy), r, facecolor='#49535e', edgecolor='#202831', zorder=2))
    for xmin, xmax, ymin, ymax in meta['boxes']:
        ax.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                               facecolor='#49535e', edgecolor='#202831', zorder=2))
    colors = plt.get_cmap('tab10' if count <= 10 else 'turbo')(np.linspace(0, 1, count))
    snapshots = np.unique(np.linspace(0, len(time)-1, min(6, len(time)), dtype=int))
    for i in range(count):
        q = poses[:, i]
        color = colors[i]
        ax.plot(q[:, 0], q[:, 1], color=color, lw=1.8, label=f'Robot {i+1}', zorder=3)
        for j in snapshots:
            x, y, yaw = q[j]
            ax.add_patch(Circle((x, y), radius, facecolor=color, edgecolor=color,
                                alpha=.17, linewidth=.8, zorder=4))
            ax.plot([x, x + radius*np.cos(yaw)], [y, y + radius*np.sin(yaw)],
                    color=color, alpha=.75, linewidth=1.0, zorder=5)
        ax.scatter(*q[0, :2], marker='o', color=color, edgecolors='white',
                   linewidths=.7, s=42, zorder=6)
        ax.scatter(*q[-1, :2], marker='*', color=color, edgecolors='#222222',
                   linewidths=.5, s=100, zorder=6)
    ax.plot([], [], 'o', color='#444444', markersize=5, label='Start')
    ax.plot([], [], '*', color='#444444', markersize=9, label='End')
    ax.plot([], [], color='#888888', marker='o', markerfacecolor='none', linestyle='none',
            markersize=8, label='Robot footprint snapshots')
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    ax.set_title(f"{meta['scene']} | {meta['variant']} | {title}\n"
                 f"{count} robots, {float(time[-1]):.2f} s")
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error(f'not a directory: {args.directory}')
    runs = sorted(args.directory.glob('*/run.json'))
    plotted = 0
    for run in runs:
        trajectory = run.with_name('trajectory.npz')
        if not trajectory.exists():
            continue
        with run.open(encoding='utf-8') as f:
            meta = json.load(f)
        with np.load(trajectory, allow_pickle=False) as data:
            time = np.asarray(data['time'])
            reference = np.asarray(data['reference'])
            actual = np.asarray(data['actual'])
        expected = (len(time), int(meta['n']), 3)
        if len(time) == 0 or reference.shape != expected or actual.shape != expected:
            raise ValueError(f'{trajectory}: expected reference and actual shape {expected}')
        _plot(meta, time, reference, run.with_name('planned.png'), 'Planned trajectory')
        _plot(meta, time, actual, run.with_name('tracked.png'), 'Tracked trajectory')
        plotted += 1
        print(f'{run.parent}: planned.png, tracked.png')
    print(f'Plotted {plotted} run(s); examined {len(runs)} run.json file(s).')


if __name__ == '__main__':
    main()
