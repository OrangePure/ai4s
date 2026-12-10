# Pocket2Mol CPU → Ascend 910 NPU 迁移 · Track Report

- **执行者**：p2m-migrator（teammate）｜**模型**：`pengxingang/Pocket2Mol`（预训练，`pretrained_Pocket2Mol.pt`）
- **迁移对象**：无数据集依赖的 `sample_for_pdb.py`（示例 `example/4yhj.pdb`）
- **设备**：Ascend910_9382，`ASCEND_RT_VISIBLE_DEVICES=12`（= npu-smi Phy-ID 12），共享服务器
- **结论**：NPU 端到端跑通并生成可重建合法分子；CPU↔NPU 固定输入段级对齐 max_rel ≈ 1e-6，argmax 一致率 100%；迁移带来单步 11.2× / 端到端 2.5× 提速；bf16 与 graph mode 在本场景为负收益/超预算（已记录原因）。

---

## 1. 时间线与阶段产物

| 时间 (UTC+8) | 阶段 | 动作 | 产物 / 结论 |
|---|---|---|---|
| 11:10–11:14 | env | 领任务、读 skill 台账协议、探环境 | NPU 可用（`Ascend910_9382`）、pyg-lib 缺失确认、ckpt config（encoder knn=48 / 6 层） |
| 11:14–11:35 | migration | 代码梳理（`sample_for_pdb.py`/`sample.py`/`maskfill.py`/`transforms.py`/`classifier.py`）、写 PyG shim、设备抽象 | `utils/pyg_shim.py`、`utils/transforms.py`/`models/*` 设备参数化 patch |
| 11:35–11:47 | migration | NPU 首次运行 SIGSEGV → import 顺序二分 | `logs/rdkit_npu_import_order.json`（A–E 矩阵，rdkit 必须先 import） |
| 11:47–11:56 | migration | torch_scatter CPU-only、`aclnnUniqueDim` 崩、`MultinomialWithReplacement` 崩、NaN 定位 | `utils/scatter_shim.py`、`utils/npu_compat.py`、`utils/misc.py:unique`；NaN 根因=自写 softmax 全局 max 下溢 |
| 11:56–12:06 | baseline/verify | CPU+NPU 基线、NPU 合法性 run、CPU↔NPU 对齐 | `baseline/*.json`、`migration/align/align_cpu_npu.json` |
| 12:06–12:15 | optimize | fp32 vs bf16 前向微基准；graph mode 尝试 | `optimize/opt_forward_bench.json`、`optimize/metrics.json` |
| 12:15–12:25 | report | 汇总、patch、本地同步、台账 | 本报告 + `migration/patches/pocket2mol_npu.patch` |

---

## 2. 迁移改动（详见 `migration/README.md`、`migration/patches/pocket2mol_npu.patch`）

**新增 3 个兼容层**
1. `utils/pyg_shim.py`：纯 torch 实现 PyG `knn` / `knn_graph` / `radius`。语义按 **PyG 2.8.1 安装包的 wrapper 反推**（不是凭文档猜）：`torch.ops.pyg.knn` 输出为 `[query, ref]`；`knn_graph` 用 `k+1` 查随后去自环、`flow='source_to_target'` 时 flip。仓库里 `field.forward` 用 `pos_query[edge_index[0]]`、`AtomComposer` 用 `edge_index[0]` 当 center，两者同时成立只在这一种方向下成立。
2. `utils/scatter_shim.py`：`scatter_add/sum/mean/max/softmax` 纯 torch 等价实现（per-group max 的 softmax）。
3. `utils/npu_compat.py`：`multinomial` 的 CPU fallback（NPU aicpu 内核崩）。

**改造点**：`models/maskfill.py` 3 处 `.to('cuda')` → `device=pos_query.device`；`AtomComposer` 的 zeros/arange/ones 加 device；`sample.py`/`sample_for_pdb.py` 支持 `--device cpu|npu|auto` + `map_location='cpu', weights_only=False` + `--seed`；`utils/misc.py::unique(dim=0)` 改 CPU 去重。

**CPU 路径保持可运行**：所有 shim 在 CPU 上与原始实现数值一致（`scatter_shim` vs `torch_scatter` CPU 内核逐项 allclose；`pyg_shim` vs 独立 O(N²) 暴力参考逐项一致）。

---

## 3. 基线数据（`baseline.json`）

**测量配置**：seed=2020，`num_samples=2, beam_size=2, max_steps=4`（每次 episode ≈ 9 次 `get_next`）。
规模刻意取小：CPU 单核 pinned 下单次 forward ≈ 5 s，取此档 CPU/NPU 可同口径对比；
**上游默认档（100 samples / beam 300 / 50 steps）未用于计时**，合法性单独跑大档（§3.3）。

### 3.1 端到端 sampling（warmup 1 + **7 次**取中位数）

| 指标 | CPU（`taskset -c 0` + threads=1） | NPU（Phy-ID 12） | NPU/CPU |
|---|---|---|---|
| episode 总时延 p50 | **49 229.7 ms** | **19 711.4 ms** | **2.50×** |
| episode 总时延 p90 | 49 904.2 ms | 24 744.6 ms | — |
| episode 总时延 mean | 49 034.2 ms | 20 298.3 ms | — |
| 单次 forward p50（各 run 的 p50 列表） | 5066–5491 ms | 621–1085 ms | **6.9×** |
| `get_next` 单步时延 p50（独立重复） | 5 299.2 ms (n=5) | **472.3 ms** (n=9) | **11.2×** |

对照组（避免把「单核 pinned」误读为 CPU 极限）：

| CPU 配置 | episode p50 | forward p50 |
|---|---|---|
| threads=1 + `taskset -c 0`（基线口径） | 49 229.7 ms | 5 100–5 490 ms |
| threads=16（不 pin） | 27 441.4 ms (n=3) | 2 504–3 201 ms |

> threads=16 比单核快 ≈1.8×，但仍比 NPU 慢；结论「NPU 快」不依赖于单核口径。

### 3.2 时延构成分析（关键发现）

NPU 上：**单步 `get_next` p50 = 472 ms，而同一输入下裸 forward p50 = 57.6 ms**（`optimize/opt_forward_bench.json`，n=15）。
即 **~415 ms/步（88%）不在算子上**，而来自：
1. 每步 `pool.queue` 数据 H2D（`data.to(device)`）与预测 D2H（`[p.cpu() for p in predictions]`）；
2. 仓库原本的 Python 逐原子后处理（阈值判断、`unique` 去重、logp 组装）；
3. `scatter_softmax` 的 `scatter_reduce('amax')` 在 NPU 上**回退 CPU 执行**（运行日志明确警告 `aten::scatter_reduce.two_out ... fall back to run on the CPU`），每次 attention 边 softmax 都有 host/device 往返。

这解释了「forward 6.9× → 端到端只有 2.5×」的 Amdahl 关系，也是下一步优化应瞄准的方向。

### 3.3 生成分子合法性（NPU，`baseline/validity_npu.json` + `baseline/sdf_npu/`）

| 项 | 值 |
|---|---|
| 配置 | num_samples=8, beam_size=8, max_steps=25, seed=2020 |
| 计时 | 171 430 ms，200 次 forward，25 个 step |
| 正常结束 | 2 个（`max_steps` 截断，非失败） |
| 失败（重建错误 / 含 '.' 片段 / 重复） | 0 / 0 / 0 |
| **合法分子率（finished 中通过 RDKit 重建且单片段）** | **1.0 (2/2)** |
| 实际分子（RDKit 重建 + `MolToSmiles`） | `CC(=O)NC1CC(n2ccccc2=O)OC1=CC=O`；`COC1C=CC=CC1=C1OC(n2ccccc2=O)CC1NC(C)=O` |

> 说明：该 run 在 25 步内只结束 2 个分子（beam 8 下多数分支仍在生长）。「合法率 1.0」指已结束分子全部可重建为单片段合法分子，不代表「25 步内产出 8 个」的收率。

---

## 4. CPU ↔ NPU 固定输入数值对齐（`migration/align/align_cpu_npu.json`）

**口径**：同一 pocket 图、同一份权重、确定性路径（`n_samples_pos=-1, n_samples_atom=-1` → 全 argmax/mean 路径，无随机采样），用 forward hook 抓 encoder / frontier / position / field 四段输出逐张量对比。
比较的是「同一输入、不同设备」的纯数值差。

**Case A（init，空 ligand context；compose=473 原子，knn E=22 704）**

| 段 | max_abs | max_rel | cosine |
|---|---|---|---|
| encoder scalar | 6.199e-06 | 6.826e-07 | 1.0000012 |
| encoder vector | 8.225e-06 | 1.399e-06 | 1.0000017 |
| frontier logits | 1.431e-05 | 6.544e-07 | 0.99999994 |
| position (mu/sigma/pi) | ≤5.722e-06 | ≤1.326e-06 | ≈1.0 |
| field element logits | 4.005e-05 | 5.157e-06 | 1.0000000 |

**Case B（step，2 个 ligand 原子 + 1 条键：走 query-knn / tri-edge attention / bond 分支）**

| 段 | max_abs | max_rel | cosine |
|---|---|---|---|
| encoder scalar / vector | 5.245e-06 / 1.079e-05 | 5.826e-07 / 1.824e-06 | ≈1.0 |
| frontier logits | 6.676e-06 | 7.517e-07 | 0.99999988 |
| position | ≤3.815e-06 | ≤1.030e-06 | 1.0 |
| field element logits | 3.695e-05 | 2.110e-06 | 0.99999994 |
| field bond logits | 3.815e-05 | 1.728e-06 | 0.99999988 |

**决定性输出一致性**

| 项 | Case A | Case B |
|---|---|---|
| element argmax 一致率 | **1.0**（108 行） | **1.0**（6 行） |
| bond argmax 一致率 | —（无键分支） | **1.0**（12 行） |
| frontier sign 一致率 | **1.0**（473） | **1.0**（2） |
| compose kNN `edge_index` 完全一致 | **True**（48NN, CPU vs NPU 逐元素相等） | — |

**结论**：在固定输入下 CPU 与 NPU 的分段输出 max_rel ≤ 5.2e-6、cosine ≥ 0.9999998、所有 decisive argmax/sign 100% 一致；kNN 建图在 CPU 与 NPU 上产生完全相同的边索引。随机采样轨迹本就因 RNG 与数值差异发散，故端到端不以逐分子比对，而以合法率+时延评价（§3.3）。

---

## 5. 优化对比（`optimize/metrics.json`）

基准口径：固定输入（init forward）微基准，15 次计时 + 3 次 warmup，取 p50/p90。同设备同输入。

| # | 方案 | p50 | p90 | 相对 fp32 eager | 精度影响 | 结论 |
|---|---|---|---|---|---|---|
| 0 | fp32 eager（基线） | **57.60 ms** | 58.62 ms | 1.00× | — | — |
| 1 | bf16 autocast（`torch.autocast('npu', bfloat16)`） | 67.28 ms | 68.45 ms | **0.86×（更慢）** | field element logits max_abs=0.368，**max_rel=4.74%**，cos=0.99979 | ❌ 拒绝：小张量下 autocast 开销 > 收益，且精度损失远超对齐阈值（fp32 max_rel 5e-6 量级） |
| 2 | `torch.compile(model.encoder, backend='inductor')` | — | — | — | — | ⏱ 超预算：编译 >10 分钟未完成（共享机负载 load avg ~137），按「失败/未完成」记录，不计入加速比 |
| 3 | `torch.compile(model.encoder, backend='npugraph_ex')` | — | — | — | — | ⏱ 同上，未获得可复现的 graph 编译产物 |

**判读**：本模型的瓶颈不在 bf16 能覆盖的 matmul（forward 仅占单步 12%），bf16 无效是合理的；
真正有效方向应是 §3.2 的三项 host/device 开销（预分配/常驻 device 的 pool、批量并行采样、替换 `scatter_reduce` 的 CPU 回退）。这三项已定位但受本轮 60 分钟收口限制未实施，列为遗留项（§7）。

**设备级加速（迁移本身的收益）**

| 指标 | CPU→NPU |
|---|---|
| 端到端 episode p50 | **2.50×** |
| 单次 forward p50 | **6.9×** |
| `get_next` 单步 p50 | **11.2×** |

---

## 6. 设备稳定性 / 共享机噪声（迁移可靠性的一部分）

- **设备映射**：`ASCEND_RT_VISIBLE_DEVICES=12` = npu-smi **Phy-ID 12**。每次正式测量前后记录占用：`migration/logs/occupancy_*.json`（测量前后均 `AICore=0`，HBM 3167/65536 MB）。
- **曾用 chip 4 的 smoke 已作废**：Lead 巡检发现 Phy-ID 4/6 上有他人 kernel（AICore=100%），该次 smoke 保留为「受污染样本」，不进入任何指标口径。
- **共享机 device 侧不稳定**：`/root/ascend/log/debug/plog/` 可见大量无关进程的 `507034 vector core timeout` / `507035 vector core exception`。本实验早期一次 smoke 也遇到一次 `507034`，重试即通过（未误判为模型问题）；每次正式 run 前均跑 canary（matmul+cdist+topk+scatter_add+sync）确认设备干净。
- **噪声口径**：所有时延给 p50/p90 + 重复次数（episodes n=7，single_step n=5/9，forward bench n=15）。共享机负载（load avg 137–195）导致同一配置 run 间波动约 ±10–20%（NPU forward p50 621–1085 ms）；CPU/NPU 于同一时段（03:58–04:06 UTC）测量以减小漂移偏差。
- **测量时刻**：CPU 基线 03:56:45Z–04:05:56Z；NPU 基线/对齐/优化 03:58:49Z–04:06:18Z。

---

## 7. 遗留问题与下一步

1. **单步 88% 是 host/device 开销**（§3.2）：应做「采样 pool 常驻 device + 只回传标量/索引」「batch 多 parent 一次前向」「`scatter_reduce` 的 CPU 回退替换为 `npu_scatter_*` 或排序分段 max」。这是最高优先级收益点。
2. **`torch.compile` / `npugraph_ex` 未完成**：编译超 10 分钟（共享机高负载）已中止；需空闲窗口重试，并注意本 workload 动态 shape（每步 compose 图大小变化）会触发重编译。
3. **bf16 不适用**（§5）：小张量 + host 主导，精度损失 4.7e-2 相对误差过大。
4. **合法性 run 只结束 2/8 个分子**：需更长 `max_steps` 或上游默认档（100/300/50）才能给有统计意义的收率；本轮按时间预算只做「已结束分子全部合法」的定性+定量结论。
5. **PyG shim 的 tie-breaking**：与 pyg-lib 在等距点上的选择顺序可能不同（已用确定性规则固定）；本仓采样路径不使用 `radius`，其 `max_num_neighbors` 截断顺序差异不影响结果。
6. **`torch_scatter` / `torch.unique(dim)` / `multinomial` / rdkit import 顺序**四条为环境级缺口，最终代码已全部绕过；若后续 CANN/torch_npu/PyG 版本升级应复核是否已修复，以逐步删除 shim。

---

## 8. Skill 使用记录（同时写入 `migration-lab/skill-usage/skill-usage.jsonl`）

| 阶段 | skill | 为什么用 | 效果 |
|---|---|---|---|
| baseline | `model-infer-migrator` | 规划迁移步骤与基线采集口径 | 部分适用（LLM 框架契约不适用），采纳其「设备抽象 + 固定输入基线 + baseline_metadata 结构化」流程 |
| migration | `model-infer-runtime-debug` | NPU SIGSEGV、`scatter_max` 断言、aicpu 异常等运行时错误 | 成功：按「错误分类 → 二分定位」定位 rdkit import 顺序、torch_scatter CPU-only、aclnnUniqueDim、MultinomialWithReplacement 四个缺口 |
| verify | `model-infer-precision-debug` | 首步前向 NaN 定界 | 成功：hook 逐模块定位到 AttentionEdges；根因=自写 softmax 全局 max 平移下溢（CPU 同复现），改 per-group max 后消除 |

---

## 9. 复现命令

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=12
bash /root/npu-migration-lab/runs/pocket2mol/scripts/p2m_run_cpu_baseline.sh   # CPU 基线（单核 pinned + threads16 对照）
bash /root/npu-migration-lab/runs/pocket2mol/scripts/p2m_run_npu_baseline.sh   # NPU 基线 + 合法性 + 对齐
python /root/npu-migration-lab/runs/pocket2mol/scripts/bench_quick.py          # fp32 vs bf16 前向微基准
python /root/npu-migration-lab/runs/pocket2mol/scripts/aggregate_metrics.py    # 汇总 baseline.json / optimize/metrics.json
```
