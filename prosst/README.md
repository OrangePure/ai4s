# ProSST-2048 — CPU → Ascend 910 NPU 推理迁移与优化

[ProSST-2048](https://github.com/openmedlab/ProSST)（蛋白结构-序列 masked-LM，117.1M 参数）
在 Ascend 910 上的推理迁移、logits 对齐与端到端优化。

- 上游：`https://github.com/openmedlab/ProSST` @ `57ecaac`（**仓库源码零改动**）
- 权重：Hugging Face `AI4Protein/ProSST-2048`（不随仓库分发）
- 输入：`example_data/p1.pdb`（75 残基 → tokenize 后 L=77）
- 设备：Ascend910_9382，`ASCEND_RT_VISIBLE_DEVICES=8`

## 结果

### forward-only（L=77, bs=1，相对 CPU forward p50 = 1113.9 ms）

| 方案 | p50 (ms) | 加速 | max_abs | argmax |
|---|---|---|---|---|
| NPU eager fp32（迁移本身） | 21.29 | **52.3×** | 0.0443 | 100% |
| NPU eager bf16 | 21.25 | 52.4× | 0.1508 | 100% |
| NPU eager fp16 | 21.11 | 52.8× | 0.0805 | 100% |
| NPU eager bf16, bs=8 | 26.07（3.26/样本） | **341.8×/样本** | 0.174 | 100% |
| **`npugraph_ex` bf16** | **10.90** | **102.2×** | 0.1508 | 100% |
| `npugraph_ex` bf16, bs=4 | 11.87（2.97/样本） | **375.4×/样本** | 0.167 | 100% |
| `npugraph_ex` fp32（后续优化采用） | 12.1 | 92× | ≈fp32 | 100% |

**结论**：本 workload 是 launch-bound，**半精度无收益**（bf16 21.25 vs fp32 21.29，差 0.2%，
但误差从 0.044 抬到 0.151）→ 生产建议 **fp32 或 fp32+图模式**；图模式是唯一显著收益。

### CPU ↔ NPU logits 对齐（同一份 `inputs.npz`，CPU fp32 参考）

| dtype | p50 (ms) | max_abs | cosine | argmax | masked top1 (CPU/NPU) | zero-shot ρ |
|---|---|---|---|---|---|---|
| **fp32** | 22.86 | **0.0443** | **0.9999994** | **77/77** | 0.3636 / 0.3636 | **0.999916** |
| bf16 | 24.84 | 0.1508 | 0.9999931 | 77/77 | 0.3636 / 0.3636 | 0.999724 |
| fp16 | 23.63 | 0.0805 | 0.9999976 | 77/77 | 0.3636 / 0.3636 | 0.999906 |

> `max_rel` 被接近 0 的 logits 分量放大（分母 `max(|x|,1e-6)`），不作为判据；
> 以 **argmax 一致率 + cosine + zero-shot 秩相关** 为准。

### 端到端（量化 + tokenize + forward）

| 阶段 | e2e p50 | 相对 CPU 5072.2 ms | 说明 |
|---|---|---|---|
| 初版（量化器 CPU，forward NPU bf16） | 3636.2 ms | 1.40× | 量化器占 99.4% |
| GVP 上 NPU | 3328.1 ms | 1.52× | 子图构建仍 CPU |
| 修 75× 冗余 + GVP/KMeans NPU | 95.7 ms | 53.0×（同场 CPU 4431.3 ms 为 46.3×） | 量化器 73.9 ms |
| + 子图向量化 + 去 PyG 批处理 | 45.9 ms | — | 量化器 26.4 ms |
| **+ forward `npugraph_ex` fp32** | **37.51 ms**（p90 37.55，n=7） | **135.2×**（同场基线 **118.1×**） | 结构 token 与上游 75/75 一致 |

最终 37.5 ms 的构成：向量化子图 5.3 + H2D≈1 + GVP 19.6 + KMeans 0.2 + tokenize≈0.5
+ forward 图模式 12.1。

## 迁移方式：零源码改动

所有适配在 ① venv 钉版 ② 运行时 shim ③ 设备/测量卫生（详见 `migration/diff_and_workarounds.md`）：

| # | 类型 | 改动 | 触发症状 |
|---|---|---|---|
| W1 | venv 钉版 | `biotite==0.39.0`（系统 1.2.0 已删 `filter_backbone`） | `ImportError: cannot import name 'filter_backbone'` |
| W2 | venv 钉版 | `scikit-learn==1.2.2`（`static/2048.joblib` 聚类模型需要） | 缺 sklearn |
| W3 | 运行时 shim | `torch.load(map_location="cpu", weights_only=False)` | torch 2.10 默认 `weights_only=True`，`AE.pt` 是 CUDA pickle |
| W4 | 环境顺序 | 先 `source set_env.sh` 再 `import torch` | `ImportError: libhccl.so` |
| W5 | 测量口径 | `torch.set_num_threads(1)` | 640 线程默认值让 forward 慢 11–13× |
| W6 | 可靠性 | canary 3 轮 + 失败换卡 + 90 s faulthandler 栈 dump | 507034/507035 残留 device context 导致挂死 |
| W7 | 上游 bug（未触发） | `position_biased_input=false` 时 `self.position_ids` 不存在 | 单独调 `embeddings()` 且不传 `token_type_ids` 必崩 |
| W8 | 图模式注意 | aclgraph 输出 buffer 会被后续 replay 覆盖 | 每次结果须立即 `.float().cpu().numpy()` 拷贝 |

## 结构量化器（e2e 的真凶）

1. **上游 75× 冗余**：`process_pdb_file` 每个 anchor 调一次 `generate_pos_subgraph`，
   而函数内部每次都重建全部 anchor（`anchor_nodes = len(graph.aa_seq)`）
   → 75×75 = **5625 个子图，实际只需 75 个**。修复后量化器 **3.665 s → 73.9 ms**。
2. **GVP + KMeans 上 NPU**：`torch_scatter` 的 `scatter_mean/add/max` 换 `index_add_` /
   `index_reduce_('amax')` shim；GVP **610.12 → 19.82 ms**（max_abs 2.59e-6），
   KMeans **4.32 → 0.17 ms**（标签 75/75 一致）。
3. **子图构建向量化**：`key = u*L+v` 建全局边表 → `argsort` + `searchsorted` 定位，
   替代 O(E × E_sub) 全对比较，**46.9 → 5.3 ms**；去掉 75 个 PyG `Data` + `Batch.from_data_list`，
   直接拼带偏移的 `(node_s, node_v, edge_index, edge_s, edge_v, batch)` 张量。
4. **`npugraph_ex`**：forward **21.3 → 12.1 ms**（fp32，精度不变）。
   - 坑：**capture 区间内不能做 H2D**（把 `.to(device)` 写进被编译函数会复现 8.5 s 离群），
     必须先把输入搬到 device；
   - 反例：GVP encoder 自身图模式是负收益（19.6 → 21.2 ms），保留 eager。

## 目录

```
prosst/
├── migration/
│   ├── npu_direct_infer.py          # NPU 直调 + 三 dtype 对齐（= scripts/npu_align.py）
│   ├── diff_and_workarounds.md      # W1–W8 详解
│   ├── align_{fp32,bf16,fp16}.json  # 对齐原始数据
│   ├── align_summary.json
│   ├── canary.json
│   └── npu_logits_{fp32,bf16,fp16}.npy
├── scripts/
│   ├── baseline_cpu.py              # CPU 基线（threads=1，冻结输入 + 参考 logits）
│   ├── npu_align.py                 # NPU 对齐（canary → 三 dtype）
│   ├── npu_optimize.py              # 8 组 forward + 2 组 e2e 优化
│   └── optimize/                    # 量化器三轮优化探针（e2e 37.5 ms）
└── results/
    ├── baseline.json / inputs.npz / cpu_logits_fp32.npy
    ├── track_report.md
    ├── optimize/metrics.json + logits_*.npy
    └── verify/                      # 独立复核数据（Lead 复跑）
```

## 复现

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=8
export PYTHONPATH=/root/npu-migration-lab/repos/ProSST:$PYTHONPATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 1) CPU 基线（写 baseline.json / inputs.npz / cpu_logits_fp32.npy）
venv/bin/python -u ai4s/prosst/scripts/baseline_cpu.py runs/prosst

# 2) NPU 对齐（fp32/bf16/fp16 → align_*.json），canary 失败自动换卡
bash ai4s/lab/run_devices.sh npu_align "8 10 12 14 9"

# 3) 优化组（10 组）
bash ai4s/lab/run_devices.sh npu_optimize "8 12"

# 4) 量化器三轮优化（依赖步骤 1 的冻结输入）
python ai4s/prosst/scripts/optimize/probe_quantizer_npu.py
python ai4s/prosst/scripts/optimize/probe_final_e2e.py
python ai4s/prosst/scripts/optimize/probe_quantizer_fast.py
python ai4s/prosst/scripts/optimize/probe_quantizer_fast_graph.py
python ai4s/prosst/scripts/optimize/probe_e2e_graph_fwd.py
```

> 脚本默认实验台布局 `/root/npu-migration-lab/{repos,ckpt,runs,venv}`（顶部 `LAB` 常量），
> 其他路径请改常量。`run_devices.sh` 会从 `$LAB/runs/prosst/scripts/` 调脚本。

## 已知问题

- 共享机 device 侧不稳定（507034/507035）：必须 canary + 换卡，不可原地重试；
- 图模式输出 buffer 复用：跨步比对前必须 clone；
- 真实 zero-shot（ProteinGYM DMS 全量）未评测，本次只做 CPU↔NPU 秩相关一致性验证；
- 上游 75× 冗余与 `position_ids` bug 建议上游修复（本仓库按「不改源码」原则绕过）。
