# Project notes

- Python / Conda 环境：`/home/eai/projects/env-rebuilt`（从仓库根目录用 `../env-rebuilt/bin/python` 运行，或 `conda activate /home/eai/projects/env-rebuilt`）。不要使用 `../env`，该目录不存在。

- 当前分支的仿射编队 CBS 位于 `formation/bary_prune/`。三点剪枝与集合分支的选用规则见 [仿射冲突的 CBS 集合分支](method/仿射冲突的CBS集合分支.md)。
- 从仓库根目录运行 `python -m scripts.experiments.benchmark_bary_cbs --help` 查看 CBS 实验参数。`scripts/diagnostics/` 提供路径审计，`scripts/visualization/` 提供轨迹绘图。
