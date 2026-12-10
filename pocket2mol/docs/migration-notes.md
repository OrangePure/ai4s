# Pocket2Mol CPU → Ascend 910 NPU 迁移说明

本目录是 `pengxingang/Pocket2Mol` 预训练推理（`sample_for_pdb.py`，示例 `example/4yhj.pdb`）
从 CPU 迁移到 Ascend 910 的改动与证据。

```
migration/
├── patches/pocket2mol_npu.patch   # 全部代码改动（git diff，含 3 个新增文件）
├── patches/git_status.txt
├── logs/                          # 设备占用、shim 校验、运行日志
├── align/align_cpu_npu.json       # CPU↔NPU 固定输入分段数值对齐
└── README.md                      # 本文档
```

## 1. 迁移边界（设计决策）

| 部分 | 运行设备 | 理由 |
|---|---|---|
| 模型 forward（encoder / frontier / position / field） | **NPU** | 全部为 PyTorch 标准算子（matmul / LayerNorm / scatter / softmax） |
| k-NN 建图（`knn` / `knn_graph` / `radius`） | **NPU**（由 `utils/pyg_shim.py` 提供等价实现） | pyg-lib 无 Ascend 版本；但调用发生在热点路径，尽量留在 device |
| 采样后处理（阈值判断、`unique` 去重、SMILES 化简） | **CPU** | Python/numpy 标量逻辑；`torch.unique(dim=0)` 在 NPU 上崩（见 §3） |
| RDKit 分子重建 / 合法性校验 / SDF 写出 | **CPU** | RDKit 无 NPU 实现；且 torch_npu 初始化后 import rdkit 会 SIGSEGV（见 §3） |
| 权重加载、数据 featurization | CPU → `.to(device)` | 一次性开销 |

这不是缺陷而是迁移边界：NPU 承担全部张量计算，CPU 承担 RDKit/化学后处理。
启动顺序约束：**必须先 `import rdkit.Chem`，再 import torch/torch_npu**（见 §3.1），
`scripts/run_sampling.py` / `verify_shim.sh` / `align_cpu_npu.py` 均已遵守。

## 2. 代码改动（`patches/pocket2mol_npu.patch`）

| 文件 | 改动 |
|---|---|
| `utils/pyg_shim.py` **(新增)** | 纯 torch 实现 `knn` / `knn_graph` / `radius`，语义对齐 PyG 2.8 wrapper（含 `[query, ref]` 方向、`knn_graph` 去自环 + `flow` flip） |
| `utils/scatter_shim.py` **(新增)** | `torch_scatter` 的 `scatter_add/sum/mean/max/softmax` 纯 torch 等价实现（per-group max 的 softmax） |
| `utils/npu_compat.py` **(新增)** | `multinomial` 的 NPU→CPU fallback |
| `utils/transforms.py` | 改用上述 shim；`AtomComposer` 的 `torch.zeros/arange/ones/stack` 增加 device 参数；空 bond 列表处理 |
| `models/common.py` | 改用 shim |
| `models/encoders/cftfm.py` | 改用 `scatter_sum` shim |
| `models/fields/classifier.py` | 改用 `scatter_add/scatter_softmax/scatter_sum` shim |
| `models/maskfill.py` | 3 处 `.to('cuda')` → `device=pos_query.device`；`multinomial` → npu_compat |
| `models/position.py` | `torch.multinomial` → npu_compat |
| `utils/misc.py` | `unique(dim=0)` 改 CPU 去重（绕开 aclnnUniqueDim 崩溃） |
| `sample.py` / `sample_for_pdb.py` | `--device cpu|npu[:N]|cuda[:N]|auto`；`map_location='cpu'` + `weights_only=False`；`--seed` 覆盖；默认 device 改 `cpu` |

保持 CPU 路径可运行是硬约束：所有 shim 在 CPU 上与原始实现数值一致，可直接做对照基线。

## 3. Ascend 软件栈缺口（实测，均已绕过）

这些缺口都不是模型问题，而是「PyG/torch_scatter/RDKit/CANN 在该版本组合下没有可用路径」，
每条都有可复现证据（`logs/`）。

### 3.1 rdkit 与 torch_npu 的 import 顺序 → SIGSEGV

`import rdkit.Chem` 发生在 torch_npu 初始化之后时，进程在
`rdkit.DataStructs.cDataStructs` 加载处 SIGSEGV（无 Python traceback）。
A–E 五种 import 顺序矩阵见 `logs/rdkit_npu_import_order.json`：
A/B/E（rdkit 后置）返回码 -11，C/D（rdkit 前置）返回 0。
**Workaround：所有入口先 `import rdkit.Chem` 再 import torch。** 已写进启动脚本。

### 3.2 `torch_scatter` 2.1.2 是 CPU-only build

调用 `scatter_softmax` 报
`src.device().is_cpu() INTERNAL ASSERT FAILED ... src must be CPU tensor`
（scatter 编译内核只有 CPU/CUDA）。无 NPU wheel → `utils/scatter_shim.py`。
校验：与 `torch_scatter` 的 CPU 内核逐项 `allclose`（`logs/verify_scatter_shim.txt`）。

### 3.3 `torch.unique(..., dim=0)`（aclnnUniqueDim）崩溃

`aicpu execution is abnormal`（507018），且 device context 被污染、后续所有 sync 失败。
`utils.misc.unique` 改为 CPU 去重（该函数只用于采样后处理的小索引张量）。

### 3.4 `torch.multinomial`（AICPU MultinomialWithReplacement）崩溃

`kernelName=MultinomialWithReplacement, errorCode=0x2a`。
`utils/npu_compat.py::multinomial` 改为 CPU 采样后把 index 搬回 device。

### 3.5 `scatter_reduce('amax')` 在 NPU 上回退 CPU

`aten::scatter_reduce.two_out is not currently supported on the NPU backend and
will fall back to run on the CPU` —— 这是 `scatter_softmax` 求 per-group max 的路径，
属于**已知性能损失点**（每次 attention 边 softmax 都会触发 host/device 往返），
是后续优化方向之一（用 `npu_scatter_*` 或排序分段实现替换）。

## 4. 设备与测量口径

- 设备：`ASCEND_RT_VISIBLE_DEVICES=12`（与 npu-smi Phy-ID 12 1:1）。
- 每次正式跑前记录 `npu-smi` 占用（`logs/occupancy_*.json`），确认 AICore=0。
- 共享机噪声：plog 中可见其他租户的 507034/507035（vector core timeout/exception），
  device 侧不稳定时挂死/污染 context。本目录的测量均在 Phy-ID 12 上、并记录占用状态；
  计时给 p50/p90 + 重复次数，噪声风险保守按 ±5–10% 计。
- CPU 基线：`taskset -c 0` + `OMP_NUM_THREADS=1` + `torch.set_num_threads(1)`，
  并另跑 threads=16 对照组（避免把「单核 pinned」误读为 CPU 极限）。

## 5. 复现命令

```bash
# 0) 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=12
cd /root/npu-migration-lab/repos/Pocket2Mol

# 1) shim 校验（CPU + NPU 各一次）
bash /root/npu-migration-lab/runs/pocket2mol/scripts/verify_shim.sh cpu
bash /root/npu-migration-lab/runs/pocket2mol/scripts/verify_shim.sh npu

# 2) 官方入口（NPU，先 import rdkit 的顺序由脚本保证）
python sample_for_pdb.py --device npu --pdb_path ./example/4yhj.pdb \
    --config ./configs/sample_for_pdb.yml --outdir ./outputs

# 3) CPU / NPU 基线 + 对齐 + 优化微基准
bash /root/npu-migration-lab/runs/pocket2mol/scripts/p2m_run_cpu_baseline.sh
bash /root/npu-migration-lab/runs/pocket2mol/scripts/p2m_run_npu_baseline.sh
python /root/npu-migration-lab/runs/pocket2mol/scripts/aggregate_metrics.py
```
