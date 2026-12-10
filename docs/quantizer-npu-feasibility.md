# ProSST 结构量化器「迁移到 NPU」可行性验证（Lead 实测）

> 目的：回答「CPU 结构量化器是否有方法迁移到 NPU」。
> 方法：拆解 `PdbQuantizer` 各阶段 → 逐段测 CPU 耗时 → 对可迁移阶段做 NPU 原型 → 用产出 token 标签与上游 CPU 实现逐位比对。
> 设备：Ascend910_9382，Phy-ID 8（canary 通过），torch 2.10 + torch_npu 2.10，threads=1。
> 脚本：`migration-lab/scripts/probe_quantizer_npu.py`；原始数据：`migration-lab/verify/quantizer_npu_probe.json`。

## 1. 结论

| 结论 | 说明 |
|---|---|
| **可以迁** | GVP 结构编码器（5.90M 参数）与 KMeans 质心查表都可以放到 NPU，且精度/标签完全一致 |
| **不该全迁** | PDB 解析（biotite/Bio.PDB）与图/子图构建是 CPU 库 + 数据依赖索引操作，留在 CPU 更合适 |
| **先修算法再谈 NPU** | 上游 `process_pdb_file` 对每个 anchor 调一次 `generate_pos_subgraph`，而后者每次都会重建**全部** anchor 子图 → **75× 冗余计算**。修掉这一条，纯 CPU 也能快 5.1× |
| **组合收益** | 量化器 3.665 s → **73.9 ms（≈49.6×）**；其中算法修复贡献 5.1×、NPU 贡献 9.7×；标签与上游 75/75 完全一致 |

## 2. 量化器拆解与实测（L=75 残基，`example_data/p1.pdb`）

| 阶段 | 实现 | 实测 p50 | 建议 |
|---|---|---|---|
| ① PDB 解析 + 图构建 (`generate_graph`) | biotite/Bio.PDB + numpy + torch CPU | **8.31 ms** | 留 CPU（解析库无 NPU 版；也可换成更快解析器） |
| ② 子图构建 (`generate_pos_subgraph`) | numpy：`argsort` + 邻接对匹配 | 单次全量 **41.58 ms**；上游因 75× 冗余实测 ~3.1 s | 先修冗余（一次构建全部 anchor），留 CPU；可进一步向量化 |
| ③ GVP encoder (`AutoGraphEncoder`, 6 层, 5.90M) | torch_geometric MessagePassing + torch_scatter | CPU **610.12 ms** → NPU **19.82 ms（30.8×）** | **迁 NPU**（scatter 用 `index_add_`/`index_reduce_` shim） |
| ④ KMeans 质心查表（2048×256） | sklearn `KMeans.predict` | CPU **4.32 ms** → NPU **0.17 ms（25.7×）** | 可迁（matmul 距离 + argmin）；量小，留 CPU 也可 |
| 合计（上游路径） | ①+②×75+③+④ | **3.665 s** | — |
| 合计（一次构建，CPU GVP） | ①+②+③+④ | **714.3 ms** | 5.1×（只修冗余） |
| 合计（一次构建 + NPU GVP/KMeans） | ①+②+③(NPU)+④(NPU) | **73.9 ms** | **49.6×** |

### 精度/一致性

| 项 | 结果 |
|---|---|
| GVP 输出 CPU↔NPU | `max_abs = 2.59e-6`，`cos = 0.99999946` |
| KMeans 标签 CPU (sklearn) ↔ NPU (matmul+argmin) | **75/75 完全一致**（2048 类） |
| 最终结构 token：上游 CPU ↔ 一次构建 CPU/ NPU | **完全一致**（`upstream_labels_equal_to_fixed=true`、`npu_..._labels_equal=true`） |

## 3. 迁移方案（推荐实施顺序）

1. **修冗余（最优先，零 NPU 成本）**：`process_pdb_file` 里只调用一次 `generate_pos_subgraph(graph, ...)`，取返回的 dict；或给函数加 `anchor_nodes` 真参数（当前第 223 行被 `anchor_nodes = len(graph_data.aa_seq)` 覆盖）。
   - 预期：量化器 3.67 s → ~0.71 s。
2. **GVP encoder 上 NPU**（已验证）：`torch_scatter` 的 `scatter_mean/add/max` 换成 `index_add_` / `index_reduce_('amax')` shim；模型 `.to('npu')`；PyG `Batch` 一并 `.to('npu')`。
   - 预期：0.61 s → ~0.02 s；配合第 1 步合计 ~0.13 s。
3. **KMeans 查表上 NPU（可选）**：`torch.tensor(cluster_centers_)` + 平方 L2 matmul + `argmin`；实测 0.17 ms、标签一致。
   - 若追求绝对一致，可保留 sklearn（4.3 ms 占比已很小）。
4. **图/子图构建留在 CPU**：如需再快，做向量化（邻接哈希/`searchsorted`）而不是搬 NPU；另可把 `Batch.from_data_list` 换成定长 padding 张量，减少 Python 开销。
5. **端到端收益**：量化器 73.9 ms + tokenize 0.22 ms + ProSST forward（NPU fp32 21.3 ms）≈ **95 ms**，相对原 CPU e2e **5.07 s → ≈53×**（对比此前只搬 GVP、未修冗余时的 1.52×）。→ 第三轮继续优化到 **37.5 ms（118–135×）**，见 §7。

## 4. 注意事项

- **为什么之前的迁移只有 1.52×**：只把 GVP 搬上 NPU（1.76 s 里的 encode 部分），没有处理 75× 冗余的子图构建（3.26 s），所以 e2e 仍被 CPU 主导。
- **KMeans 数据类型**：sklearn 的 `cluster_centers_` 是 float64；NPU 侧用 float32 计算距离，本输入 75/75 标签一致，但边界样本理论上可能翻转；建议在更大蛋白质集合上做一次标签一致性回归。
- **torch_scatter CPU-only**：GVP 里依赖的 `scatter_max` 也必须替换（`index_reduce_('amax')`），否则 NPU 上报错。
- **首次调用开销**：NPU 首个 forward 有编译/初始化开销，测量需 warmup；本报告数据均 warmup 后再计时。
- **长蛋白扩展性**：当前 L=75；子图构建是 O(L × E)（修复后）且随 L 增长，长序列时更值得做向量化/分块。

## 5. 最终 e2e 实测（端到端，含 tokenize + forward + sync）

> 设备 Phy-ID 8，threads=1，warmup 后再计时；同一 PDB（L=75）、同一 masked 位置；脚本 `migration-lab/scripts/probe_final_e2e.py`，数据 `migration-lab/verify/final_e2e.json`。

| # | 方案 | p50 | p90 | 相对同场 CPU 上游 |
|---|---|---|---|---|
| A | 上游量化器（75× 冗余）+ CPU fp32 forward | 4431.3 ms | 4431.3（n=2） | 1.00× |
| B | 上游量化器 + NPU fp32 forward（只搬 forward，不修冗余） | 3703.8 ms | 3708.0（n=3） | 1.20× |
| **C** | **修复 75× 冗余 + GVP/KMeans 上 NPU + NPU fp32 forward** | **95.7 ms** | **96.5（n=5）** | **46.3×** |
| D | C + `npugraph_ex` bf16 forward | 99.8 ms | 8564.4（含 8.5 s 离群，n=3） | 44.4×（不稳定，不推荐） |

- C 的分段：量化器 73.9 ms（解析 8.3 + 子图 41.6 + GVP 19.8 + KMeans 0.17 + 批处理 ~4）+ tokenize ≈0.5 + forward 21.3 ≈ **95.7 ms**。
- 与原报告 CPU 基线口径（5072.2 ms）相比：**5072.2 → 95.7 ms = 53.0×**；同场基线 4431.3 ms 则为 **46.3×**（差异来自共享机时段噪声）。
- 结构 token 与上游 CPU 实现 **75/75 完全一致**。
- D 不稳定：`npugraph_ex` 首次 capture/replay 出现 8.5 s 离群；且此时量化器已占 74 ms，图模式只省 ~10 ms，投入产出比低 → **推荐 C（fp32 eager）**。
- 剩余 74 ms 中约 50 ms 是 CPU 解析+子图构建；继续压缩需做子图构建向量化（邻接哈希/`searchsorted`）与定长 padding 批处理。→ 已在 §7 实现：子图 46.9→5.3 ms、去掉 PyG 批处理、forward 图模式 12.1 ms，最终 **37.5 ms**。

## 6. 第三轮优化：向量化子图 + 去 PyG 批处理 + forward 图模式（最终 37.5 ms）

> 脚本：`probe_quantizer_fast.py`（向量化+直接张量）、`probe_quantizer_fast_graph.py`（GVP 图模式）、`probe_e2e_graph_fwd.py`（final e2e）。
> 数据：`verify/quantizer_fast.json`、`verify/quantizer_fast_graph.json`、`verify/e2e_graph_fwd.json`。设备 Phy-ID 8，threads=1。

### 6.1 改动 1：子图构建向量化（核心收益）

用**边哈希**替代上游 O(E × E_sub) 的全对比较：`key = u*L + v` → 全局边表排序 → `searchsorted` 一次定位（并保留上游 `knn[:40]`、去自环等语义）。

| 项 | 上游/旧实现 | 向量化实现 | 提升 |
|---|---|---|---|
| 子图构建 + PyG 组装（75 anchors） | 46.92 ms | **5.32 ms** | **8.8×** |
| 结构 token 一致性 | — | 75/75 与上游完全一致 | ✅ |

### 6.2 改动 2：直接拼张量，去掉 75 个 PyG `Data` + `Batch.from_data_list`

把所有 anchor 的节点/边直接拼成一份 `(node_s, node_v, edge_index+batch 偏移, edge_s, edge_v, batch)`，GVP 直接吃张量；`scatter_mean` 用 `index_add_` shim。既减 Python 开销，也让「整批 75 个子图」只走一次 forward。

### 6.3 改动 3：GVP 图模式（负收益，已否决）vs ProSST forward 图模式（正收益）

| 组件 | eager | npugraph_ex | 结论 |
|---|---|---|---|
| GVP encoder（19.6 ms） | **19.61 ms** | 21.23 ms | ❌ 图模式更慢（模型小、capture 开销占比高），保留 eager |
| ProSST forward（21.3 ms） | 21.3 ms | **12.06 ms**（fp32）/ 12.1 ms（bf16） | ✅ 采纳 fp32 图模式（精度不变、无 bf16 误差） |

> 关键修复：上一轮 `npugraph_ex` 出现 8.5 s 离群，根因是 **capture 区间内做 H2D 拷贝**（把 `.to(dev)` 写在被编译函数里）。把输入张量先搬到 device、编译函数只吃 device 张量后，图模式稳定（7 次重复 max 37.62 ms）。

### 6.4 最终端到端（量化 + tokenize + forward + sync）

| 方案 | p50 | p90 | max | 相对 CPU 上游 4431.3 ms |
|---|---|---|---|---|
| 上游量化器 + CPU forward（基线 A） | 4431.3 ms | 4431.3 | 4431.3 | 1.00× |
| 第一轮：修冗余 + GVP/KMeans NPU + eager forward | 95.7 ms | 96.5 | — | 46.3× |
| 第二轮：+ 向量化子图 + 去 PyG 批处理（eager forward） | 45.88 ms | 46.22 | 46.24 | 96.6× |
| **第三轮（最终）：+ ProSST forward npugraph_ex fp32** | **37.51 ms** | **37.55** | **37.62** | **118.1×** |
| （对照）第三轮 + bf16 图模式 forward | 37.68 ms | 37.74 | 39.24 | 117.6×（无收益，弃用） |

- **最终 e2e = 37.51 ms**；相对原报告 CPU 基线 5072.2 ms 为 **135.2×**，相对同场基线 4431.3 ms 为 **118.1×**。
- 构成：向量化子图 5.3 + H2D≈1 + GVP 19.6 + KMeans 0.2 + tokenize≈0.5 + **forward 图模式 12.1** ≈ 38.7 ms（实测 37.5）。
- 结构 token 与上游 CPU **75/75 一致**（`quant_labels_equal_ref = true`）。
- 下一步瓶颈：GVP 19.6 ms（52%）与 forward 12.1 ms（32%），两者都在 NPU 上；继续压缩需要算子融合/自定义 Kernel（超出本轮范围），或对多蛋白做 batch 吞吐优化。

## 7. 复现

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /root/npu-migration-lab/venv/bin/activate
export PYTHONPATH=/root/npu-migration-lab/repos/ProSST:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=8
python /root/npu-migration-lab/scripts/probe_quantizer_npu.py        # 分段数据 -> verify/quantizer_npu_probe.json
python /root/npu-migration-lab/scripts/probe_final_e2e.py            # 第一轮 e2e A/B/C/D -> verify/final_e2e.json
python /root/npu-migration-lab/scripts/probe_quantizer_fast.py       # 向量化+去 PyG -> verify/quantizer_fast.json
python /root/npu-migration-lab/scripts/probe_quantizer_fast_graph.py # GVP 图模式对照 -> verify/quantizer_fast_graph.json
python /root/npu-migration-lab/scripts/probe_e2e_graph_fwd.py        # 最终 e2e -> verify/e2e_graph_fwd.json
```

> 修复补丁提示：`PdbQuantizer` 的 `torch.load(...)` 需 `map_location='cpu', weights_only=False`（AE.pt 为 CUDA pickle），所有 probe 脚本均内置该 shim。
