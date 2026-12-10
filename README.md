# ai4s — Pocket2Mol × ProSST 的 Ascend NPU 迁移

![Ascend](https://img.shields.io/badge/Ascend-910B%20%2F%20DAV__2201-red)
![CANN](https://img.shields.io/badge/CANN-9.1.0-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10%20%2B%20torch__npu-orange)

把两个 AI4S（AI for Science）小模型从 CPU 迁移到**华为昇腾 910 NPU** 的完整工程：
迁移补丁 / 兼容层、CPU↔NPU 数值对齐、推理性能优化脚本、实测数据与实验报告。

| 模型 | 任务 | 结构 | 规模 |
|---|---|---|---|
| **Pocket2Mol** | 基于 3D 蛋白口袋的分子生成 | 自回归等变 GNN（encoder / frontier / position / field） | 预训练权重，示例口袋 `4yhj.pdb` |
| **ProSST-2048** | 蛋白结构-序列 masked-LM | 结构量化器（GVP encoder + KMeans）+ 解耦注意力 Transformer | 117.1M 参数，`AI4Protein/ProSST-2048` |

> 本仓库不包含上游源码，也不包含模型权重。迁移以 **patch + 运行时 shim + 脚本** 的形式提供，
> 上游仓库与权重按各自许可获取（见 [快速开始](#快速开始) 与 [许可](#许可)）。

---

## 结果速览

### Pocket2Mol（Ascend 910，Phy-ID 12，threads=1）

| 指标 | CPU | NPU | 加速 |
|---|---|---|---|
| episode 端到端 p50（`num_samples=2, beam=2, max_steps=4`，warmup 1 + 7 次中位） | **49 229.7 ms** | **19 711.4 ms** | **2.50×** |
| 单次 forward p50 | 5 066–5 491 ms | 621–1 085 ms | **6.9×** |
| 单步 `get_next` p50 | 5 299.2 ms (n=5) | **472.3 ms** (n=9) | **11.2×** |
| 生成分子合法性（8 samples / beam 8 / 25 steps） | — | 已结束分子 **2/2 合法**（RDKit 可重建、单片段） | — |

- CPU↔NPU 固定输入段级对齐：`max_rel ≤ 5.16e-6`、`cosine ≥ 0.9999998`、
  element/bond argmax 与 frontier sign **100%** 一致、kNN `edge_index` 逐元素相同。
- 真实瓶颈：NPU 单步 472 ms 中裸 forward 仅 57.6 ms → **88% 是 host/device 开销**
  （每步 H2D/D2H、Python 后处理、`scatter_reduce('amax')` 回退 CPU）。

### ProSST-2048（Ascend 910，Phy-ID 8，threads=1）

| 指标 | CPU | NPU | 加速 |
|---|---|---|---|
| forward-only p50（L=77, bs=1） | 1113.9 ms | **21.3 ms**（fp32 eager） / **10.9 ms**（`npugraph_ex`） | **52× / 102×** |
| forward batch bs=8 | — | 26.07 ms（3.26 ms/样本） | **341.8×/样本** |
| e2e p50（量化 + tokenize + forward，初版） | 5072.2 ms | 3328.1 ms（GVP 也上 NPU） | **1.52×** |
| e2e p50（三轮量化器优化后） | — | **37.51 ms**（p90 37.55，n=7） | **118×**（对同场 CPU 4431.3 ms） / **135×**（对原基线 5072.2 ms） |

- logits 对齐（fp32）：`max_abs 0.0443`、`cos 0.9999994`、**argmax 77/77 = 100%**、
  masked-LM top1 恢复一致、zero-shot 秩相关 **0.999916**。
- 上半场优化：fp32/bf16/fp16 三 dtype 结论 → **半精度无收益**（launch-bound，bf16 只抬误差）；
  图模式是唯一显著收益。
- 下半场优化：定位并修复上游结构量化器 **75× 冗余子图重建**，再把量化器子图构建向量化
  （46.9 → 5.3 ms）、去掉 75 个 PyG `Data`/`Batch` 组装、forward 改 `npugraph_ex`（21.3 → 12.1 ms），
  最终 e2e 从 95.7 → 45.9 → **37.5 ms**。

---

## 仓库结构

```
ai4s/
├── README.md                     # 本文件：总览、结果、快速开始
├── docs/                         # 完整实验文档（markdown + Word）
│   ├── auto-migration-report.md  # 主报告（含 Skill 作用矩阵、附录 C 量化器优化）
│   ├── quantizer-npu-feasibility.md  # 结构量化器 → NPU 可行性与三轮优化
│   ├── monitor-log.md            # 执行过程监控日志
│   ├── skill-usage-table.md      # 本次 14 条 skill 调用记录与效果
│   ├── skill-usage-summary.json
│   └── Ascend-NPU-自动迁移实验报告-Pocket2Mol×ProSST.docx
├── pocket2mol/
│   ├── README.md                 # 模型迁移细节、结果、复现
│   ├── patches/                  # 全部代码改动（bash 重定向保存，已转 UTF-8/LF）
│   ├── docs/migration-notes.md   # 迁移边界与 5 个 Ascend 软件栈缺口说明
│   ├── scripts/                  # 基线/对齐/验证/优化脚本
│   └── results/                  # baseline.json、对齐 JSON、metrics、track_report、日志
├── prosst/
│   ├── README.md                 # 模型迁移细节、量化器优化、结果
│   ├── migration/                # NPU 直调脚本、diff & workarounds、三 dtype 对齐数据
│   ├── scripts/                  # CPU 基线 / NPU 对齐 / 优化组
│   │   └── optimize/             # 量化器三轮优化探针（e2e 37.5 ms 那组）
│   └── results/                  # baseline、冻结输入、logits、metrics、verify
├── lab/                          # 实验台构造与设备卫生脚本（可选）
│   ├── setup_lab.sh              # clone 两个上游仓库
│   ├── run_devices.sh            # canary 失败自动换卡
│   ├── check_devices.sh / status_check.sh / diag_plog.sh
└── skill-usage/skill-usage.jsonl # append-only skill 调用台账
```

---

## 快速开始

### 0. 硬件 / 软件基线

以下版本为实测通过组合（共享 640 核 + 8 卡昇腾 910 服务器）：

| 项 | 版本 |
|---|---|
| NPU | Ascend910_9382（910B 代，NpuArch **DAV_2201 / arch22**，24 Cube / 48 Vector 核，HBM 64 GB/芯片） |
| 驱动 / CANN | CANN **9.1.0**（`/usr/local/Ascend/ascend-toolkit/set_env.sh`） |
| 框架 | torch **2.10.0+cpu**、torch_npu **2.10.0.post4**（系统 dist-packages） |
| Python | venv + `include-system-site-packages = true`（复用一个系统 torch/torch_npu） |
| Pocket2Mol | PyG 2.8.1、torch_scatter 2.1.2（**CPU-only build**）、rdkit、biopython、easydict、pyyaml、lmdb |
| ProSST | transformers 4.38.2、tokenizers 0.15.2、torch_geometric 2.8.1、torch_scatter 2.1.2、biotite 0.39.0、scikit-learn 1.2.2、joblib 1.6.0 |

> **不要改动系统 Python**：镜像里的 vllm-ascend 依赖系统 `transformers 5.14.1`。
> 所有额外依赖都装在独立 venv 里（ProSST 的部分依赖需要钉版，见下）。

CANN 环境必须先于 `import torch` 生效，否则 `torch_npu` 会报 `ImportError: libhccl.so`：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0            # = npu-smi Phy-ID 0
```

共享机建议每次正式测量前跑 canary（`lab/run_devices.sh` 已内置），并在 `npu-smi` 确认
`AICore=0`、无他人进程。

### 1. 目录约定（脚本默认假设）

两个模型的对齐/基准/优化脚本最初运行在如下实验台布局，脚本顶部的 `LAB` 常量指向它
（如你的路径不同，改常量或建同名目录即可；也可用软链接）：

```bash
sudo mkdir -p /root/npu-migration-lab/{repos,ckpt,runs,venv}
cd /root/npu-migration-lab/repos

git clone https://github.com/pengxingang/Pocket2Mol
git clone https://github.com/openmedlab/ProSST
git -C Pocket2Mol checkout 836a0c4ce487297ad24bc54ac2ebd163de13242c
git -C ProSST   checkout 57ecaacc01ea3220c8ec0f81750eaf9b4527d104

# Pocket2Mol 迁移补丁（应用到已 checkout 的 836a0c4）
cd Pocket2Mol
git apply /path/to/ai4s/pocket2mol/patches/pocket2mol_npu.patch
git status --short          # 期望 9 个 M + 3 个新增 utils/*.py
```

模型权重（不随仓库分发）：

| 模型 | 获取方式 | 放置位置 |
|---|---|---|
| Pocket2Mol | 官方 Google Drive（见上游 `ckpt/README.md`），文件 `pretrained.pt` | 任意目录，并把 `configs/sample_for_pdb.yml` 的 `model/checkpoint` 指向该目录 |
| ProSST-2048 | Hugging Face `AI4Protein/ProSST-2048`（`git clone` 或 `huggingface-cli download`） | `/root/npu-migration-lab/ckpt/prosst2048` |

venv 依赖（示例；torch/torch_npu 来自系统 site-packages）：

```bash
python3 -m venv /root/npu-migration-lab/venv
echo "include-system-site-packages = true" >> /root/npu-migration-lab/venv/pyvenv.cfg
source /root/npu-migration-lab/venv/bin/activate

# Pocket2Mol 侧（PyG CPU wheel 即可，pyg-lib 无 Ascend 版本）
pip install torch_geometric==2.8.1 torch_scatter==2.1.2 easydict pyyaml python-lmdb biopython rdkit

# ProSST 侧（必须钉版，理由见 prosst/migration/diff_and_workarounds.md）
pip install transformers==4.38.2 tokenizers==0.15.2 biotite==0.39.0 scikit-learn==1.2.2 joblib==1.6.0
```

### 2. 跑 Pocket2Mol

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=12
cd /root/npu-migration-lab/repos/Pocket2Mol

# shim 正确性校验（CPU + NPU 各一次；务必先 import rdkit 再 import torch）
bash /path/to/ai4s/pocket2mol/scripts/verify_shim.sh cpu
bash /path/to/ai4s/pocket2mol/scripts/verify_shim.sh npu

# 官方入口（`--device npu` 由补丁新增；脚本内部保证 rdkit 先于 torch_npu 导入）
python sample_for_pdb.py --device npu --pdb_path ./example/4yhj.pdb \
    --config ./configs/sample_for_pdb.yml --outdir ./outputs

# CPU / NPU 基线 + 对齐 + 优化微基准
bash /path/to/ai4s/pocket2mol/scripts/p2m_run_cpu_baseline.sh
bash /path/to/ai4s/pocket2mol/scripts/p2m_run_npu_baseline.sh
python /path/to/ai4s/pocket2mol/scripts/aggregate_metrics.py
```

> 注：`p2m_run_*_baseline.sh` 里含 `taskset -c 0`、`ASCEND_RT_VISIBLE_DEVICES`、
> `OMP_NUM_THREADS=1` 等实验台参数，按机器情况调整。

### 3. 跑 ProSST

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=8
export PYTHONPATH=/root/npu-migration-lab/repos/ProSST:$PYTHONPATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /root/npu-migration-lab

# 1) CPU 基线（threads=1）→ baseline.json / inputs.npz / cpu_logits_fp32.npy
venv/bin/python -u ai4s/prosst/scripts/baseline_cpu.py runs/prosst

# 2) NPU 对齐（canary → fp32/bf16/fp16 → align_*.json）
bash lab/run_devices.sh npu_align "8 10 12 14 9"

# 3) 优化组（10 组：dtype / batch / 图模式 / e2e）
bash lab/run_devices.sh npu_optimize "8 12"
```

> `run_devices.sh` 默认从 `$LAB/runs/prosst/scripts/` 调脚本；把 `ai4s/prosst/scripts/*.py`
> 放到该目录、或修改 `RUN` 变量即可。canary 失败会自动换下一张卡（共享机必需）。

### 4. 复现量化器三轮优化（e2e 95.7 → 37.5 ms）

```bash
# 依赖 baseline_cpu.py 产出的 inputs.npz + cpu_logits_fp32.npy
python ai4s/prosst/scripts/optimize/probe_quantizer_npu.py    # 分段：graph/GVP/KMeans
python ai4s/prosst/scripts/optimize/probe_final_e2e.py        # 初版 e2e A/B/C/D
python ai4s/prosst/scripts/optimize/probe_quantizer_fast.py   # 向量化子图 + 去 PyG
python ai4s/prosst/scripts/optimize/probe_quantizer_fast_graph.py  # GVP 图模式对照
python ai4s/prosst/scripts/optimize/probe_e2e_graph_fwd.py    # 最终 e2e 37.5 ms
```

数据分别落在 `prosst/results/verify/quantizer_npu_probe.json`、`final_e2e.json`、
`quantizer_fast.json`、`quantizer_fast_graph.json`、`e2e_graph_fwd.json`。

---

## 关键实现

### Pocket2Mol

迁移边界（**这不是缺陷，是设计**）：NPU 承担全部张量计算，CPU 承担 RDKit/化学后处理。

- 新增 3 个兼容层（纯 PyTorch，CPU 数值与原实现一致，CPU 路径保持可运行）：
  - `utils/pyg_shim.py`：PyG `knn` / `knn_graph` / `radius` 的等价实现（`pyg-lib` 无 Ascend 版本）；
  - `utils/scatter_shim.py`：`torch_scatter` 的 `scatter_add/sum/mean/max/softmax`
    （2.1.2 是 CPU-only build；softmax 用 **per-group max**，全局 max 会导致 0/0 NaN）；
  - `utils/npu_compat.py`：`multinomial` 的 CPU fallback（NPU AICPU 内核崩溃）。
- 设备抽象：`models/maskfill.py` 等 5 处 `.to('cuda')` → `device=pos_query.device`；
  `sample.py` / `sample_for_pdb.py` 新增 `--device cpu|npu|auto`、`map_location='cpu'`、
  `weights_only=False`、`--seed`。
- 5 个 Ascend 软件栈缺口与 workaround（详细证据见 `pocket2mol/docs/migration-notes.md`）：
  1. **rdkit import 顺序**：`import rdkit.Chem` 必须在 torch_npu 之前，否则 SIGSEGV；
  2. `torch_scatter` 2.1.2 CPU-only → shim；
  3. `torch.unique(dim=0)`（aclnnUniqueDim）在 NPU 崩 → CPU 去重；
  4. `torch.multinomial`（MultinomialWithReplacement）AICPU 崩 → CPU 采样；
  5. `scatter_reduce('amax')` 在 NPU 回退 CPU → 已识别为性能损失点（遗留项）。
- 优化结论：bf16 autocast **更慢且误差 4.74%** → 拒绝；`torch.compile` 在高负载下超预算未完成。

### ProSST

**仓库源码零改动**，全部适配在 ① venv 钉版 ② 运行时 shim ③ 设备/测量卫生：

- `biotite==0.39.0`（系统的 1.2.0 已删 `filter_backbone`）、`scikit-learn==1.2.2`（聚类模型 `2048.joblib`）；
- `torch.load(map_location="cpu", weights_only=False)` 运行时 shim（`AE.pt` 是 CUDA pickle）；
- `source set_env.sh` 先于 `import torch`（否则 `libhccl.so` 缺失）；
- CPU 测量统一 `torch.set_num_threads(1)`：共享机上默认 640 线程会让同一 forward 慢 **11–13×**；
- 可靠性：canary（matmul+embedding+sync ×3）→ 失败换 Phy-ID → 不原地重试；
  plog 中无关进程的 `507034/507035` 会污染 device context（详见 `prosst/migration/diff_and_workarounds.md` W6）。

结构量化器（e2e 的主要成本来源）优化：

1. **上游 75× 冗余**：`process_pdb_file` 对每个 anchor 调 `generate_pos_subgraph`，
   而该函数每次都重建全部 anchor（`anchor_nodes = len(graph.aa_seq)`）→ **75×75=5625 个子图，实际只需 75 个**。
   修复后量化器 3.665 s → 73.9 ms。
2. GVP encoder、KMeans 质心查表迁 NPU（`torch_scatter` → `index_add_` / `index_reduce_('amax')` shim）：
   GVP 610.12 → 19.82 ms，KMeans 4.32 → 0.17 ms；结构 token 与 CPU **75/75 一致**。
3. 子图构建向量化：边哈希（`key = u*L+v` 建全局边表 → `argsort` + `searchsorted`）替代
   O(E×E_sub) 全对比较，46.9 → **5.3 ms**；并去掉 75 个 PyG `Data` + `Batch.from_data_list`，
   直接拼一份带偏移的 `(node_s, node_v, edge_index, edge_s, edge_v, batch)` 张量。
4. `npugraph_ex` 图模式：forward 21.3 → **12.1 ms**（fp32）。
   - **坑**：capture 区间内不能做 H2D 拷贝（`capture` 里 `.to(device)` 会复现 8.5 s 离群），
     必须先把输入搬到 device 再进被编译函数；
   - **反例**：GVP encoder 自身的图模式是负收益（19.6 → 21.2 ms），保留 eager。
5. 最终 e2e **37.51 ms**（p90 37.55，n=7）：向量化子图 5.3 + H2D≈1 + GVP 19.6 + KMeans 0.2
   + tokenize≈0.5 + forward 图模式 12.1。

### 验收口径（两模型一致）

- 固定输入、确定性路径（关闭随机采样分支）、CPU fp32 参考对照；
- 报告 `max_abs / max_rel / cosine / argmax 一致率`，并给出任务级指标
  （Pocket2Mol 合法分子率；ProSST masked-LM top1、zero-shot 秩相关）；
- 时延一律给 **p50/p90 + 重复次数 + 测量时刻**；CPU/NPU 同时段测量；
  共享机波动 ±10–20% 视为噪声。

---

## 文档与数据

| 内容 | 位置 |
|---|---|
| 主报告（Skill 作用矩阵 / 收益归因 / 附录 C 三轮优化） | [`docs/auto-migration-report.md`](docs/auto-migration-report.md) |
| 量化器 → NPU 可行性与分段实测 | [`docs/quantizer-npu-feasibility.md`](docs/quantizer-npu-feasibility.md) |
| 过程监控日志 | [`docs/monitor-log.md`](docs/monitor-log.md) |
| Skill 调用明细与效果（14 条 / 7 个 skill） | [`docs/skill-usage-table.md`](docs/skill-usage-table.md) |
| Pocket2Mol 迁移说明（改动 / 缺口 / 复现） | [`pocket2mol/docs/migration-notes.md`](pocket2mol/docs/migration-notes.md) |
| Pocket2Mol 实验数据 | [`pocket2mol/results/`](pocket2mol/results/)（`baseline.json`、`align/`、`optimize/metrics.json`、`track_report.md`） |
| ProSST 改动 / workaround / 设备协议 | [`prosst/migration/diff_and_workarounds.md`](prosst/migration/diff_and_workarounds.md) |
| ProSST 实验数据 | [`prosst/results/`](prosst/results/)（`baseline.json`、`metrics.json`、`verify/`、`track_report.md`） |

> 文档中的实验台主机/代理地址已脱敏为 `lab-host` / `proxy`，复现时替换为你自己的环境。

---

## 局限与已知问题

1. **共享机噪声**：640 逻辑核 + 他人在跑任务；device 侧 vector core 超时（507034/507035）
   会残留脏 context，表现为「任意算子挂死、无报错」。本仓库所有数字均在记录占用的空闲 Phy-ID 上测得。
2. **单卡、单进程**：未做多卡并行、batch 吞吐的系统性评估（ProSST bs=8 仅为微基准）。
3. **Pocket2Mol 只做了小档计时**（2 samples / beam 2 / 4 steps）；官方默认档
   （100 samples / beam 300 / 50 steps）只做了合法性定性验证（2/2 合法）。
4. **半精度无收益**：两个模型都验证了 bf16/fp16 在 launch-bound 场景下不提速、只增误差。
5. **上游 bug 未提 PR**：ProSST 量化器 75× 冗余与 `self.position_ids` 潜在
   `AttributeError` 均按「不改上游源码」原则用运行时方案绕过，建议上游修复。
6. **Pocket2Mol 的 `scatter_reduce` CPU 回退**仍是性能损失点（已定位，未替换）。
7. **权重与数据集不随仓库分发**；ProSST 的真实数据集 zero-shot（ProteinGYM DMS）未做全量评测，
   本次用 `p1.pdb` 派生替换对做 CPU↔NPU 秩相关一致性验证。

---

## 许可

- 本仓库的迁移补丁、脚本与文档由本仓库作者编写，以 **MIT License** 发布（见 [LICENSE](LICENSE)）。
- 上游代码不包含在本仓库：
  - [Pocket2Mol](https://github.com/pengxingang/Pocket2Mol)：MIT License；
  - [ProSST](https://github.com/openmedlab/ProSST)：GPL-3.0 License。
- 使用、分发或再发布上游代码/权重时，请遵守对应上游许可与模型卡条款。

## 致谢

- [Pocket2Mol](https://arxiv.org/abs/2205.07249)（Peng et al., ICML 2022）与
  [ProSST](https://www.biorxiv.org/content/10.1101/2024.04.15.589672v1)
  （Li et al., bioRxiv 2024.04.15.589672）的作者与开源团队；
- 华为昇腾 CANN / torch_npu 社区。
