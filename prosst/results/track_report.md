# ProSST-2048 → Ascend 910 (NPU) 推理迁移 Track Report

- **执行者**：`prosst-migrator`（teammate）｜**模型**：`AI4Protein/ProSST-2048`（`ProSSTForMaskedLM`，117.1M params）
- **仓库**：`/root/npu-migration-lab/repos/ProSST` @ `57ecaac`（结构量化器 + zero-shot 打分脚本）
- **任务**：CPU→Ascend 910 推理迁移、logits 对齐、推理性能优化、可复现指标
- **时间**：2026-11-04 11:10 → 12:15（本地时间，Asia/Shanghai）
- **结论**：✅ NPU forward 跑通且可复现；✅ fp32 logits 与 CPU 对齐（argmax 77/77 = 100%）；✅ 10 组优化全部跑出数据，最优 forward **102×**（图模式）、e2e **1.52×**；⚠️ e2e 瓶颈已转移到 CPU 结构量化器（占 99%），NPU 侧不再是瓶颈。

---

## 1. 摘要数据

| 指标 | CPU (fp32, threads=1) | NPU (Ascend 910) | 结论 |
|---|---|---|---|
| forward-only p50 (L=77, bs=1) | **1113.9 ms** | **21.3 ms**（eager fp32）／**10.9 ms**（npugraph_ex bf16） | **52× / 102×** |
| e2e p50（结构量化+tokenize+forward） | **5072.2 ms** | **3328.1 ms**（量化 GVP 也在 NPU） | **1.52×** |
| logits 对齐 vs CPU fp32 | — | max_abs **0.0443**、argmax **77/77=100%**、cos **0.9999994** | 通过 |
| masked-LM top1 恢复率（11 个 mask 位） | 0.3636 (4/11) | 0.3636 (4/11) | 完全一致 |
| zero-shot delta Spearman（CPU vs NPU） | — | **0.999916**（fp32） | 通过 |

> 设备：`Ascend910_9382`，CANN 9.1.0，torch 2.10.0、torch_npu 2.10.0.post4、transformers 4.38.2。
> 全程只用 `ASCEND_RT_VISIBLE_DEVICES=8`（npu-smi Phy-ID 8，AICore=0，无他人进程）。

---

## 2. 环境与设备

| 项 | 值 |
|---|---|
| NPU | Ascend910_9382（910B 代，DAV_2201；无 FP8，故未做 FP8 路线） |
| 可见设备 | `ASCEND_RT_VISIBLE_DEVICES=8`（→ npu-smi Phy-ID 8，芯片侧 HBM 65536MB） |
| CANN | `/usr/local/Ascend/cann-9.1.0`（`set_env.sh`，**必须在 import torch 之前** source） |
| venv | `/root/npu-migration-lab/venv`（`include-system-site-packages=true`，torch/torch_npu 来自系统 dist-packages） |
| 依赖矩阵 | transformers 4.38.2 / tokenizers 0.15.2 / hf_hub 0.24.7 / torch_geometric 2.8.1 / torch_scatter 2.1.2 / biotite 0.39.0 / scikit-learn 1.2.2 / joblib 1.6.0 |
| 系统 Python | 未改动（`/usr/bin/python3` 的 transformers 仍为 **5.14.1**，供镜像 vllm-ascend 使用——已复核） |
| 输入 | `example_data/p1.pdb`，75 残基 → tokenize 后 L=77（含 `<cls>`/`<eos>`）|
| 结构 token | `PdbQuantizer(structure_vocab_size=2048)` → 结构 token 0..2047，shift+3 → ss_ids ≤ 2050（实测 max 2023，未越界） |

**设备占用事实**（npu-smi 实测，3 次采样一致）：Phy-ID **4、6** AICore=100%（他人任务），Phy-ID **7** HBM 在 10s 内 2889→8956MB 增长（他人启动中）；Phy-ID **8/9** 稳定 AICore=0。与 Lead 提供的"占用 chip 0、5"不一致，已在 11:34 汇报并按 Lead 确认继续用 Phy-ID 8。

---

## 3. 时间线

| 时间 | 事件 | 产物 |
|---|---|---|
| 11:10–11:16 | 领取 task-2；读 skill 台账协议；勘查远程 lab（venv/ckpt/repos/example_data） | — |
| 11:16–11:20 | 读源码：`quantizer.py`(537行)、`modeling_prosst.py`(1413行)、`proteingym_benchmark.py`、encoder(`gvp.py`/`layer.py`) | `refs/prosst/*` |
| 11:20 | **坑 1**：`filter_backbone` 在 biotite 1.2.0 已移除 → venv 钉 `biotite==0.39.0`+`scikit-learn==1.2.2`（对齐 repo requirements，系统未动） | 台账 L1-2 |
| 11:22 | **坑 2**：`torch.load` 在 torch 2.10 默认 `weights_only=True`，AE.pt 是 CUDA pickle → 运行时 shim `map_location=cpu, weights_only=False` | `migration/diff_and_workarounds.md` W3 |
| 11:25 | 冒烟通过：量化器 27.5s（640 线程）/ 模型 load 0.28s / forward 4.5s | — |
| 11:27 | **关键发现**：共享机 torch 默认 640 线程过订，forward 4.5s；thread sweep 后固定 threads=1（1208ms，快 11–13×） | `baseline.json.timing.thread_sweep_forward` |
| 11:31–11:35 | CPU 基线采集完成（e2e 5.07s / forward 1.11s / 9 次测量） | `baseline.json`、`cpu_logits_fp32.npy`、`inputs.npz` |
| 11:35–11:47 | **坑 3**：首轮 NPU 脚本在 `embeddings.forward` 首算子挂死 >420s（197%CPU / eventfd_read / AICore=0 / 无报错）；Lead 从 plog 取证 507034/507035 残留 device context | `logs/npu_align.log` |
| 11:47–11:53 | sync+print 二分定位（staged1–4）：matmul/embedding/layer_norm 单算子全 OK，模型 embeddings 在"预热后"也 OK → 判定为 device context 污染而非算子不支持 | `logs/staged*.log` |
| 11:53 | **修复**：加 canary 探针 + 换卡协议 + 90s faulthandler 栈 dump；kill 残留进程后重跑 | `scripts/run_devices.sh` |
| 11:55 | ✅ **NPU 对齐成功**（device 8，canary ok，rc=0）：fp32/bf16/fp16 三 dtype 全部 argmax 100% | `migration/align_*.json` |
| 11:56–11:58 | ✅ 优化组 1：8 组 forward 优化（含 npugraph_ex 102×）＋ e2e 2 组 | `optimize/metrics.json` |
| 11:58–12:02 | 修复 `quantizer.device` 未切到 NPU 的 bug，重跑 → `e2e_npu_bf16_qnpu` 成功 1.52× | `optimize/metrics.json`（含 10 组） |
| 12:02–12:15 | 归纳 metrics（环境噪声/协议/设备事件注入）+ 本报告 + 同步本地/远程 | `track_report.md` |

---

## 4. 数据表

### 4.1 CPU 基线（`baseline.json`）

| 项 | 数值 |
|---|---|
| e2e（量化+tokenize+forward） | p50 **5072.2 ms**，p90 5779.2 ms（warmup 1 + reps 5） |
| forward-only | p50 **1113.9 ms**，p90 1241.3 ms，min 1030.6（warmup 2 + reps 7） |
| tokenize-only | p50 0.224 ms（reps 7） |
| 量化器拆分（冷启动单次） | 子图构建 **3261.7 ms** + GVP embed+KMeans **1755.9 ms** |
| 热度拆分（由 e2e 反推） | 量化器 **3958.1 ms（78.0%）** + forward 1113.9 + tokenize 0.2 |
| 模型 | 117.1M params，load 0.28 s；量化器 load 0.10 s |
| logits | shape (1,77,25) fp32；min −22.60 / max 12.62 / mean −3.674 / std 6.338 |
| masked-LM top1 恢复 | 4/11 = **0.3636** |
| 测量时宿主 | loadavg 325/292/220，cpu_count 640，cgroup cpu.max=500 核 |

### 4.2 线程扫描（同一 CPU forward，暴露共享机噪声，原始数据在 metrics.json）

| torch threads | forward p50 | 相对 1 线程 |
|---|---|---|
| **1** | **1208.1 ms** | 1.00× |
| 4 | 13231.8 ms | 10.95× 慢 |
| 16 | 13378.4 ms | 11.07× 慢 |
| 64 | 15797.1 ms | 13.07× 慢 |

> **口径**：CPU 侧一切数字均在 `torch.set_num_threads(1)` 下测得。这不是 CPU 硬件能力，而是"640 核共享机 + 小算子"场景下线程栅栏开销的必然结果；跨机/跨时段对比前必须核对线程口径与 loadavg。

### 4.3 CPU ↔ NPU logits 对齐（同一 `inputs.npz`，CPU 参考为 fp32 threads=1）

| dtype | p50 / p90 (ms) | max_abs | mean_abs | max_rel | cosine | argmax 一致率 | masked top1 (CPU/NPU) | zero-shot ρ | zs max_abs |
|---|---|---|---|---|---|---|---|---|---|
| **fp32** | **22.86 / 23.97** | **0.0443** | 0.00579 | 0.488 | **0.9999994** | **77/77 = 100%** | 0.3636 / 0.3636 | **0.999916** | 0.0334 |
| bf16 | 24.84 / 26.59 | 0.1508 | 0.01924 | 3.164 | 0.9999931 | 77/77 = 100% | 0.3636 / 0.3636 | 0.999724 | 0.1378 |
| fp16 | 23.63 / 24.72 | 0.0805 | 0.01159 | 1.168 | 0.9999976 | 77/77 = 100% | 0.3636 / 0.3636 | 0.999906 | 0.0455 |

- 对齐方法：固定 PDB → 固定结构 token + 固定序列 + **固定 11 个 mask 位置（seed=42）** → CPU fp32 与 NPU 逐位比 logits（warmup 3，reps 10，取最后一次 timed 结果落盘）。
- `max_rel` 偏大（0.488）来自接近 0 的 logits 分量（分母 `max(|cpu|,1e-6)`），不是有效误差；`mean_rel` 0.0089、`cos 0.999999`、`argmax 100%` 才是判据。
- zero-shot 打分（ProteinGYM 形式：`logp[mt]−logp[wt]`，5 个位点 × 19 种替换 = 95 对）CPU↔NPU 秩相关 **0.9999+**，可直接互换使用。
- 判定阈值参考 `model-infer-precision-debug`：bf16 场景 max_rel < 1e-3 为"通过"——本模型 softmax 前 logits 绝对量级达 ±22，`max_rel` 被近零分量主导，故以 argmax/秩相关为准（已在该 skill 台账条目中说明此偏离）。

### 4.4 优化组（`optimize/metrics.json`，10 组全部成功）

**A. forward-only 优化（相对 CPU forward p50 = 1113.9 ms）**

| # | 方案 | 配置 | p50 (ms) | 加速比 | max_abs vs CPU | argmax |
|---|---|---|---|---|---|---|
| 1 | 设备迁移（基准） | NPU eager fp32 | 21.29 | **52.3×** | 0.0443 | 100% |
| 2 | 半精度 bf16 | NPU eager bf16 | 21.25 | 52.4× | 0.1508 | 100% |
| 3 | 半精度 fp16 | NPU eager fp16 | 21.11 | 52.8× | 0.0805 | 100% |
| 4 | batch 推理 | NPU eager bf16, bs=4 | 27.76（6.94/样本） | **160.5×/样本** | 0.167 | 100% |
| 5 | batch 推理 | NPU eager bf16, bs=8 | 26.07（3.26/样本） | **341.8×/样本** | 0.174 | 100% |
| 6 | **图模式** | `torch.compile(backend="npugraph_ex", dynamic=False)` bf16 | **10.90** | **102.2×** | 0.1508 | 100% |
| 7 | 图模式+fp16 | npugraph_ex fp16 | 12.44 | 89.5× | 0.0949 | 100% |
| 8 | 图模式+batch | npugraph_ex bf16 bs=4 | 11.87（2.97/样本） | **375.4×/样本** | 0.167 | 100% |

**B. end-to-end 优化（相对 CPU e2e p50 = 5072.2 ms）**

| # | 方案 | 配置 | p50 (ms) | 加速比 | 说明 |
|---|---|---|---|---|---|
| 9 | forward 上 NPU | 量化器 CPU + NPU bf16 forward | 3636.2 | **1.40×** | 量化器占 99.4% |
| 10 | 结构量化器上 NPU | GVP encoder 在 NPU（torch_scatter/PyG 聚合换 `index_add_` shim；KMeans+numpy 子图构建仍 CPU）+ NPU bf16 forward | **3328.1** | **1.52×** | 量化器占 99.4% |

**关键判断**：
1. **半精度在本 workload 无收益**：bs=1、L=77 时 NPU forward 是 launch-bound（bf16 21.25ms vs fp32 21.29ms，差 0.2%），但 bf16 把 max_abs 从 0.044 抬到 0.151。→ 生产建议 **fp32 或 fp32+图模式**，不用半精度。
2. **图模式是唯一显著收益**（21.25→10.90ms，1.95× eager，102× CPU），因为把 ~几百个 kernel 的 host 下发压成一次 replay。
3. **batch 几乎免费**（bs8 p50 26.07ms ≈ bs1 21.25ms），per-sample 成本降到 3.26ms → 吞吐型场景直接放大 batch。
4. **e2e 已不是 NPU 问题**：把 forward 压到 10.9ms 后，e2e 仍有 3.3s，其中 99% 是 CPU 结构量化（子图构建 3.26s 是 numpy O(E²) 邻接匹配，非 NPU 可解）。下一步该做的是量化器前处理算法优化/并行化，而非继续调 NPU。

---

## 5. Skill 使用与效果（台账：`migration-lab/skill-usage/skill-usage.jsonl`，本线共 7 条）

| 阶段 | skill | 为什么用 | 实际效果 |
|---|---|---|---|
| env | `npu-arch` | 确认 Ascend910_9382 架构代际，决定 dtype 路线 | 判定为 910B/DAV_2201，无 FP8 → 锁定 fp32/bf16/fp16 三条路线，未浪费 FP8 尝试 |
| baseline | `model-infer-migrator` | 复用其环境检测 + 基线采集方法论与字段口径 | 部分适用（本 lab 为独立部署，无 cann-recipes-infer 框架）：采用其 environment/performance/verification 字段组织 `baseline.json`；其 KV/框架契约不适用 |
| baseline | `ascendc-env-check` | 采集共享机 NPU 占用与 CANN 环境 | 成功：定位"必须先 source CANN 再 import torch"，并确认可用空闲卡 |
| migration | `model-infer-runtime-debug` | NPU forward 挂死且无报错，需要二分定位 | **方法奏效**：按其"阶段→层→模块→算子 + sync+print"流程定位到 embeddings 首段，并结合 canary 证明是 device context 污染；最终促成 canary+换卡协议 |
| optimize | `model-infer-graph-mode` | bf16/fp16 无收益后转图模式压 host 开销 | **成功**：按 skill 的 `backend="npugraph_ex", dynamic=False` 配置一次跑通，21.25→10.90ms（102× CPU） |
| verify | `ascendc-env-check` | 迁移后复核设备健康度/内存释放 | 成功：kill 后 HBM 正常回收，device 8 全程独占 |
| verify | `model-infer-precision-debug` | 判定 bf16/fp16 偏差是否可接受 | 部分适用：采用其"对比驱动 + max_rel/cosine 阈值"方法论；其 KV/FA 专项排查不适用（masked-LM 无 KV cache）；因本模型 logits 量级 ±22 且含近零分量，改用 argmax 一致率 + 秩相关为主判据（已记录偏离理由） |

> 未使用 `model-infer-profiling`/`ops-profiling`：forward 已在 10–21ms，且 8+2 组消融已能定位瓶颈（launch-bound / 量化器 CPU 侧），profiling 边际收益低；时间预算内优先保证交付完整性。

---

## 6. 迁移改动（详见 `migration/diff_and_workarounds.md`）

**仓库源码零改动**：`git status --porcelain` 仅 `prosst/structure/__pycache__/`（运行生成字节码），HEAD 仍 `57ecaac`；系统 Python 未动（transformers 5.14.1 未变）。

| 类型 | 改动 | 触发症状 |
|---|---|---|
| venv 钉版 | `biotite==0.39.0`（系统 1.2.0 已删 `filter_backbone`） | `ImportError: cannot import name 'filter_backbone'` |
| venv 钉版 | `scikit-learn==1.2.2`（聚类模型 `2048.joblib` 需要） | 原 venv 缺失 sklearn |
| 运行时 shim | `torch.load(map_location="cpu", weights_only=False)` | `UnpicklingError: Weights only load failed ... CUDA device` |
| 环境顺序 | `source CANN set_env.sh` 必须在 `import torch` 前 | `ImportError: libhccl.so` |
| 测量口径 | `torch.set_num_threads(1)` | 640 线程让 forward 慢 11–13× |
| 可靠性 | canary 3 轮 + 候选卡轮换 + 90s 栈 dump | device 残留 context 挂死 |
| 发现（未触发） | `self.position_ids` 在 `position_biased_input=false` 时不存在 | 单独调 `embeddings()` 且不传 `token_type_ids` 必崩 |

NPU 直调脚本（可复现入口）：`migration/npu_direct_infer.py`（= `scripts/npu_align.py`）、`scripts/npu_optimize.py`。

---

## 7. 复现命令

```bash
# 0) 环境（每次 NPU run 前）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=8
export PYTHONPATH=/root/npu-migration-lab/repos/ProSST:$PYTHONPATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /root/npu-migration-lab

# 1) CPU 基线（threads=1，写 baseline.json / inputs.npz / cpu_logits_fp32.npy）
PROSST_CPU_THREADS=1 venv/bin/python -u runs/prosst/scripts/baseline_cpu.py runs/prosst

# 2) NPU 对齐（canary → fp32/bf16/fp16 → align_*.json）
bash scripts/run_devices.sh npu_align "8 10 12 14 9"

# 3) 优化组（10 组 → optimize/metrics.json）
bash scripts/run_devices.sh npu_optimize "8 12"

# 4) 复跑校验（本次记录）
#    baseline_cpu.py  : 5.1min（e2e 5 reps + thread sweep）
#    npu_align.py     : 18s（device 8，rc=0）
#    npu_optimize.py  : 65s（device 8，rc=0）
```

随机种子：`SEED=42`（torch/numpy 均设）；mask 位置由 `np.random.RandomState(42)` 选定并落盘到 `inputs.npz`，CPU/NPU 共用同一份张量。

---

## 8. 遗留问题与坑

1. **device 侧不稳定是共享机最大风险（非本模型问题）**：plog 里大量无关进程报 `507034 vector core timeout` / `507035 vector core exception`；一旦发生在使用中的 chip，会把 device context 留在脏状态，表现为"任意算子挂死、无报错、AICore=0、进程 eventfd 等待"。**协议**：run 前 canary 3 轮 → 失败换卡 → 永不原地重试；本次事件与处置已进 `optimize/metrics.json.environment_noise_and_protocol.device_fault_incident`。
2. **量化器是 e2e 的真正瓶颈（占 99%）**：`generate_pos_subgraph` 逐锚点做 `np.all(edge_index[:,None]==...)` 的 O(E²) numpy 匹配，75 残基即 3.26s 且随残基数超线性增长。本次只把 GVP encoder 搬上 NPU（1.76s→约 0.35s），子图构建仍未优化。**建议**：向量化邻接匹配 / 预建 edge 哈希 / 多进程并行，预期 e2e 可再降 2–3×。
3. **半精度无收益反降精度**：小 batch 短序列下 NPU 是 launch-bound，bf16/fp16 只增加误差不降时延。若未来上长序列或大 batch，需重测（那时会转为 compute-bound）。
4. **图模式精度注意**：npugraph_ex/aclgraph 固定输出内存地址，多次 replay 会复用同一 buffer（torch_npu 告警 acl_graph.py:1470）。本次每次结果立即 `.float().cpu().numpy()` 拷贝，对齐结论不受影响；若下游要做"跨步比对"，必须 `clone_output=True` 或手动 clone。
5. **仓库潜在 bug（未修）**：`ProSSTEmbeddings.forward` 在 `token_type_ids=None` 时引用不存在的 `self.position_ids`（仅当 `position_biased_input=false`）；CPU 侧因父模块先填 `token_type_ids` 而侥幸可用。建议上游修复（一行：用 `input_ids.device`）。
6. **`torch.jit.script` + `torch.gather(expanded index)`**：disentangled attention 的 `c2p/p2c/pos_dynamic_expand` 用了非连续 expand 索引做 gather，NPU 上未报错、精度一致，但属性能可疑点（未深入 profiling）。
7. **测量噪声**：宿主 loadavg 在 325–377 间波动，NPU 两次 run 间同一配置差约 10–20%（如 e2e 4152→3636ms）；所有数字均标 p50/p90 与 run 时间戳，跨时段对比需谨慎。
8. **未做**：Proteingym 真实 DMS 数据集 zero-shot 全量评测（数据集需 Google Drive，未下载）；本次用 p1.pdb 派生的 95 对替换做 CPU↔NPU 秩相关一致性验证，属"对齐证据"而非"科学指标"。

---

## 9. 产物清单

```
migration-lab/runs/prosst/
├── baseline.json                       # CPU 基线（含 thread sweep 原始数据）
├── inputs.npz                          # 冻结输入（CPU/NPU 共用）
├── cpu_logits_fp32.npy                 # CPU fp32 参考 logits
├── migration/
│   ├── align_fp32.json / align_bf16.json / align_fp16.json
│   ├── align_summary.json              # 三 dtype 汇总 + 环境/版本
│   ├── canary.json                     # canary 通过记录
│   ├── npu_logits_{fp32,bf16,fp16}.npy
│   ├── npu_direct_infer.py             # NPU 直调脚本
│   └── diff_and_workarounds.md         # 改动/兼容 shim/设备协议（本报告 §6 的展开）
├── optimize/
│   ├── metrics.json                    # 10 组优化 + 环境噪声/协议/设备事件 + 结论
│   ├── logits_npu_{fp32,bf16,fp16,bf16_graph,fp16_graph}.npy
│   └── canary.json
├── logs/                               # baseline / npu_align / npu_optimize / staged1-4 / device_events
├── scripts/                            # baseline_cpu.py / npu_align.py / npu_optimize.py
└── track_report.md                     # 本文件
```
远程同路径：`/root/npu-migration-lab/runs/prosst/`（同名同内容）。
