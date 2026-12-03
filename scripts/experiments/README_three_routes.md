# 三路线同频对比

入口：`compare_formation_routes.py`。结果：`results/three_routes/matched_rates/`，分为
`paper_uniform`（统一缩放＋MPPI）、`paper_affine`（一般仿射＋MPPI）、
`rrt_affine`（局部 RRT*＋集中式 Bézier 优化），每种包含 `seed_0/1`。

三条均采用差速运动学，执行 50 Hz、感知 5 Hz、前端和后端各 1 Hz。
地图为同一组 50 个随机方柱，地图 seed=1，六机器人三角队形间距 3.5 m。
共同到达条件：每个机器人目标误差 <0.4 m 且速度 <0.1 m/s；最长模拟 500 s。
MPPI 保留 0.2 s 预测节点与 7 s 时域，每次优化后执行五个控制节点，各自按 0.02 s 积分。
集中优化执行解析轨迹，末段承诺和尾段恢复可影响实际重规划间隔。
这是离线同步仿真，计算耗时不推进模拟时钟，不代表实时调度验证。

工程上共用观测地图、FIRI、精确距离查询；批量候选采样、MPPI 距离查询及
RRT/凸优化构图各自减少重复开销。前两者原采样预算保持不变，第三条使用 250 次 RRT 迭代，
因此不是等计算预算或单变量消融。等价性和耗时记录位于 `results/three_routes/engineering_before/`。

运行示例（仓库根目录）：

```bash
formation/paper_formation/native/build_affine_sampler.sh
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-formation /home/eai/projects/env-rebuilt/bin/python scripts/experiments/compare_formation_routes.py --route paper_uniform --seed 0 --progress
```

改变 `--route` 和 `--seed` 可运行其他五组。没有新增 Python 包；原生采样器链接现有 NumPy 随机库，
在新机器或 NumPy 更新后重新编译。

每组保存配置、轨迹和指标。纸面路线用 `scripts/paper_formation/audit_paper_formation.py trajectory.npz --regions --output audit.json`，
RRT 路线用 `scripts/diagnostics/audit_local_affine.py <结果目录>` 独立复核。
六组完成后运行 `scripts/diagnostics/summarize_formation_routes.py results/three_routes/matched_rates` 汇总，
再运行 `scripts/visualization/render_three_routes.py` 生成同一模拟时钟下的并排视频及轨迹图。
两次重复不足以推断普遍成功率；超时和 SFC 构建失败均保留在结果中。

四车紧凑 U 形场景采用 RRT* 前端与 MPPI 后端。局部核、Fourier MLP 及同预算对照的运行参数和到达记录见[局部仿射 RRT* 剩余代价学习](../../method/基于历史局部搜索备份的仿射编队候选路径评价.md)。

## 六机柱群中的两种仿射前端

论文贪心多步采样前端与局部 RRT* 前端分别使用 `paper_affine`、`rrt_affine`，都配合 UAV 动力学与 MPPI 后端。柱群为 50、100、150 根，每档使用地图种子 1、2 和规划种子 0、1，各方法每档 4 次。每次运行结束后，用 `audit_paper_formation.py --regions` 对实际轨迹做安全、动力学和走廊审计。完整参数见[本次运行协议](../../results/three_routes/paper_density_rerun_20261201/run_protocol.json)。

从仓库根目录运行以下命令，可由已保存的闭环与审计记录分别生成指标表、轨迹图与视频。

```bash
/home/eai/projects/env-rebuilt/bin/python scripts/diagnostics/report_paper_density.py results/three_routes/paper_density_rerun_20261201
/home/eai/projects/env-rebuilt/bin/python scripts/visualization/render_density_paper.py --root results/three_routes/paper_density_rerun_20261201
```

主表沿用论文表 II 柱群部分的环境分组和五项指标。每一环境按双方共同成功的地图和规划种子取均值。`completion.csv` 给出成功次数与共同样本数，`table_ii_map*_seed*.pdf` 给出各配对的单次结果，`main_runs.csv` 同时保留失败前的轨迹指标与终止原因。求解时间为本机全队 MPPI 后端耗时除以优化次数；前端耗时另列于逐次数据。论文图 9 对应的实际轨迹图按方法分行、按柱群密度分列。

主表及逐次表另外列出论文统一缩放复现的参考行，加粗排名和共同成功的配对只使用两种仿射方法。参考行涵盖实际执行的全部试次，飞行时间只统计通过到达与安全判据的试次。12 次缩放闭环的来源记录在运行协议的 `uniform_reference_root`，也可用 `--uniform-root` 指定。`uniform_runs.csv` 保留逐次指标，`timing_all_runs.csv` 在相同的全部地图和种子上分别统计三种前端及其 MPPI 后端的耗时。
