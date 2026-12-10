# Pocket2Mol — CPU → Ascend 910 NPU 迁移

[Pocket2Mol](https://github.com/pengxingang/Pocket2Mol)（3D 蛋白口袋分子生成，自回归等变 GNN）
预训练推理迁移到 Ascend 910。本目录是完整补丁、证据与可复现脚本。

- 上游：`https://github.com/pengxingang/Pocket2Mol` @ `836a0c4`
- 迁移对象：无数据集依赖的 `sample_for_pdb.py`（示例 `example/4yhj.pdb`）
- 设备：Ascend910_9382，`ASCEND_RT_VISIBLE_DEVICES=12`（= npu-smi Phy-ID 12），共享服务器

## 结果

| 指标 | CPU（taskset -c 0 + threads=1） | NPU（Phy-ID 12） | 加速 |
|---|---|---|---|
| episode 端到端 p50 | **49 229.7 ms** | **19 711.4 ms** | **2.50×** |
| episode p90 | 49 904.2 ms | 24 744.6 ms | — |
| 单次 forward p50 | 5 066–5 491 ms | 621–1 085 ms | **6.9×** |
| 单步 `get_next` p50 | 5 299.2 ms (n=5) | **472.3 ms** (n=9) | **11.2×** |
| 生成分子合法性（8 samples / beam 8 / 25 steps） | — | **2/2 合法**（RDKit 可重建、单片段） | — |

> 计时配置：`seed=2020, num_samples=2, beam_size=2, max_steps=4`（每次 episode ≈ 9 次 `get_next`），
> episode warmup 1 + 7 次取中位数；不是上游默认档（100/300/50），默认档只做合法性验证。

**数值对齐**（同一 pocket 图、同一权重、确定性路径，forward hook 抓 4 段逐张量对比）：

| 段 | max_abs | max_rel | cosine |
|---|---|---|---|
| encoder scalar / vector | 6.2e-06 / 1.08e-05 | ≤ 1.8e-06 | ≈1.0 |
| frontier logits | 1.43e-05 | 6.5e-07 | 0.99999994 |
| position (mu/sigma/pi) | ≤ 5.7e-06 | ≤ 1.3e-06 | ≈1.0 |
| field element / bond logits | 4.0e-05 / 3.8e-05 | ≤ 5.2e-06 | ≈1.0 |

决定性输出：element/bond **argmax 100% 一致**、frontier sign **100% 一致**、
compose kNN `edge_index` 在 CPU 与 NPU 上**逐元素相同**。

## 迁移边界（设计决策）

| 部分 | 运行设备 | 理由 |
|---|---|---|
| 模型 forward（encoder / frontier / position / field） | **NPU** | 全部标准 PyTorch 算子 |
| k-NN 建图（`knn` / `knn_graph` / `radius`） | **NPU**（`utils/pyg_shim.py`） | pyg-lib 无 Ascend 版本，且处于热点路径 |
| 采样后处理（阈值 / `unique` 去重 / SMILES 化简） | **CPU** | `torch.unique(dim=0)` 在 NPU 崩 |
| RDKit 重建 / 合法性 / SDF | **CPU** | RDKit 无 NPU 实现，且 import 顺序会 SIGSEGV |
| 权重加载 / featurization | CPU → `.to(device)` | 一次性开销 |

启动顺序硬约束：**先 `import rdkit.Chem`，再 import torch/torch_npu**（见 `docs/migration-notes.md` §3.1）。

## 补丁内容（`patches/pocket2mol_npu.patch`，9 改 + 3 新增）

| 文件 | 改动 |
|---|---|
| `utils/pyg_shim.py` **(新增)** | 纯 torch 实现 `knn` / `knn_graph` / `radius`，语义对齐 PyG 2.8 wrapper |
| `utils/scatter_shim.py` **(新增)** | `torch_scatter` 的 add/sum/mean/max/softmax（per-group max） |
| `utils/npu_compat.py` **(新增)** | `multinomial` 的 CPU fallback |
| `utils/transforms.py`、`models/common.py`、`models/encoders/cftfm.py`、`models/fields/classifier.py` | 改用 shim；张量创建补 device；空 bond 处理 |
| `models/maskfill.py`、`models/position.py` | `.to('cuda')` → 当前 device；`multinomial` → shim |
| `sample.py` / `sample_for_pdb.py` | `--device cpu\|npu\|auto`、`map_location='cpu'`、`--seed` |
| `utils/misc.py` | `unique(dim=0)` 改 CPU 去重（绕开 aclnnUniqueDim 崩溃） |

应用（对上游 `836a0c4` 已验证 `git apply --check` 通过）：

```bash
git clone https://github.com/pengxingang/Pocket2Mol && cd Pocket2Mol
git checkout 836a0c4ce487297ad24bc54ac2ebd163de13242c
git apply /path/to/ai4s/pocket2mol/patches/pocket2mol_npu.patch
```

> 补丁原始文件由 Windows 下 bash 重定向生成（UTF-16LE/BOM），本仓库已规范化为 **UTF-8 + LF**，
> 并去掉了新增行首的 BOM 字符；语义不变，可直接 `git apply`。

## 复现

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=12
cd /root/npu-migration-lab/repos/Pocket2Mol

bash /root/npu-migration-lab/runs/pocket2mol/scripts/verify_shim.sh cpu
bash /root/npu-migration-lab/runs/pocket2mol/scripts/verify_shim.sh npu

# 官方入口
python sample_for_pdb.py --device npu --pdb_path ./example/4yhj.pdb \
    --config ./configs/sample_for_pdb.yml --outdir ./outputs

# 基线 / 对齐 / 优化微基准
bash /root/npu-migration-lab/runs/pocket2mol/scripts/p2m_run_cpu_baseline.sh
bash /root/npu-migration-lab/runs/pocket2mol/scripts/p2m_run_npu_baseline.sh
python /root/npu-migration-lab/runs/pocket2mol/scripts/aggregate_metrics.py
```

## 数据与说明

- `results/track_report.md` — 完整实验记录（配置、口径、噪声、遗留项）
- `results/baseline.json` — CPU/NPU episode + 单步基线
- `results/baseline/` — 原始分项（CPU/NPU episodes、单步、threads=16 对照、合法性）
- `results/align/align_cpu_npu.json` — 段级对齐原始数据
- `results/optimize/metrics.json` — fp32 vs bf16 / compile 尝试
- `results/logs/` — rdkit import 顺序矩阵、shim 校验、设备占用

## 已知问题（详见 track_report §7）

1. **88% 的单步时间不在算子上**：472 ms 中裸 forward 仅 57.6 ms，主因是每步 H2D/D2H、
   Python 逐原子后处理、`scatter_reduce('amax')` 的 CPU 回退。
2. bf16 autocast 更慢（0.86×）且误差 4.74% → 拒绝。
3. `torch.compile` / `npugraph_ex` 在高负载共享机上编译 >10 min 未完成（动态 shape 每步变化）。
4. 合法性验证仅 2 个分子结束（beam 8、25 步），不代表收率。
