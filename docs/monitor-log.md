# Lead 监控日志（实验过程记录）

> 记录每次巡检的时间、两条线的可见证据与判断。最终报告的时间线来自本文件 + 两位 migrator 的 track_report.md。

## 2026-11-04 11:05–11:10 · 环境与共享基座
- 目标机 `root@lab-host:22022`（Ubuntu 22.04，aarch64，640 core，2TB RAM，8×Ascend910_9382，16 逻辑 device）。
- 打通：SSH 密钥免密、HTTP 代理 `proxy:7890`（pip/git/HF/GDrive）、CANN env、`torch_npu 2.10` 冒烟（16 device）。
- 权重：ProSST-2048（HF `AI4Protein/ProSST-2048`，468MB safetensors）经 hf-mirror 落地；Pocket2Mol `pretrained_Pocket2Mol.pt`（43MB）经 gdown 从官方 GDrive 落地。
- venv：`/root/npu-migration-lab/venv`（system-site-packages；内层 shadows `transformers==4.38.2`、`tokenizers==0.15.2`、`hf_hub==0.24.7`），系统 Python 已还原为镜像原生 `transformers==5.14.1`（vllm-ascend 依赖）。
- 缺口：PyG 2.8 的 `knn/knn_graph/radius` 依赖 `pyg-lib`（无 NPU 实现）→ 需 torch 等价 shim；`torch_scatter` 已在系统层源码编译成功。
- 共享机占用：chip0/chip5 有他人 kernel_eval 任务 → 分配 Pocket2Mol=chip2(device 4)、ProSST=chip4(device 8)。

## 2026-11-04 11:12 · 派出两条迁移线
- `p2m-migrator`（task-1）、`prosst-migrator`（task-2）各自 claim 共享任务并开始执行；协议：每阶段采指标 + skill 调用即时记账 + 里程碑 `send_message` 汇报。

## 2026-11-04 11:19 · 巡检
- p2m：已提交 PyG shim（`utils/pyg_shim.py`，cdist+topk，语义对齐 PyG≤2.5 文档），改 `models/common.py`、`models/maskfill.py`、`sample.py`、`sample_for_pdb.py`、`utils/transforms.py`（device 抽象 + shim 导入替换）。
- p2m：`verify_shim_cpu.json` 显示 k=1/8/32 与参考实现 exact order match、neighbour set 一致。
- prosst：处于代码/依赖分析阶段，已记录 `npu-arch`、`model-infer-migrator` 两条 skill 台账。

## 2026-11-04 11:25 · 巡检
- p2m：`verify_shim_npu.json` 已产出（NPU 上 shim 校验通过，见 track 产物）。
- prosst：仍无远程 runs 产物，但在补齐 `refs/prosst/` 与台账，判断在 quantizer/model 加载路径分析。
- 台账 5 行全部为合法 UTF-8 JSON（Python 校验 ok=5 bad=0）。

## 2026-11-04 11:30–11:40 · 首轮真实数据 + 噪声发现
- p2m：CPU smoke 出炉（2 样本 × beam2 × 3 步，threads=1）：episode 36.1s，单次 forward p50≈5.0s，model build 3.9s。NPU smoke 已发起。
- prosst：CPU baseline 跑通：`PdbQuantizer(2048)` 可用（quantize 5.0s，n=75 残基），`AutoModelForMaskedLM.from_pretrained(local, trust_remote_code)` 成功，**117.1M 参数**，L=77；e2e p50≈5.1s，forward-only p50=1114ms。
- **重要噪声发现（prosst 实测）**：宿主 loadavg 325→377，torch 默认 640 线程严重超订——同一 forward 1 线程 1114ms，4/8/16/32 线程反而 14–18s（15× 退化）；quantizer 640 线程 27.5s vs 1 线程 5.0s。→ 全实验 CPU 口径统一 `torch.set_num_threads(1)`。
- **设备映射纠正**：`npu-smi` 的 Phy-ID 与 `ASCEND_RT_VISIBLE_DEVICES` 在本机 1:1。11:40 实测 Phy-ID 4/6 AICore=100%（他人任务），Phy-ID 8/9/10/12/14 空闲。→ prosst 继续 device 8；p2m 由 device 4 改为 **device 12**，并作废受污染的 NPU smoke 样本（保留为「污染样本」证据）。
- 台账 6 行，UTF-8 JSON 合法。

## 2026-11-04 11:45–13:05 · 攻坚期：NPU 兼容问题与设备稳定性
- prosst：NPU 首次 forward 在 `ProSSTEmbeddings` 段挂死（197%CPU / eventfd_read / AICore=0，>420s 不返回，无 aicore error）；拆子算子 + sync 逐段定位中。副产物：`position_ids` buffer 分支必崩（CPU 因父模块先填 token_type_ids 绕过）、CANN 必须先 source 再 import torch（否则 torch_npu 加载 libhccl.so 失败）。
- **Lead 独立读 plog 的结论**：本机近期大量无关进程报 `507034 vector core timeout` / `507035 vector core exception`（含其他用户 `dilation_probe` 在 device13 崩），说明共享机 device 侧不稳定，挂死后残留 context 会污染后续 run。→ 要求两条线统一「run 前 npu-smi AICore=0 + canary；>120s 无输出且 AICore=0 视为 device 挂死，kill + 换空闲 Phy-ID」的流程，并把 device 事件写进报告。
- p2m：NaN 根因定位为**自写 scatter_softmax 的全局 max 平移**在组间动态范围大时下溢为 0/0（CPU 也复现，排除 device），改 per-group max 后修复，且与 torch_scatter CPU 参考 allclose(max_abs=0)。
- p2m 其他 NPU 兼容缺口（已修/规避）：rdkit import 顺序 SIGSEGV、torch_scatter 2.1.2 CPU-only、`aclnnUniqueDim` 崩溃、`MultinomialWithReplacement` aicpu 崩溃。
- **p2m NPU 冒烟通过**（Phy-ID 12）：3 个 episode，4 forwards，forward p50=451/478/632ms（CPU ~5000ms，≈8–11×），step p50=1.06–1.45s，init_ms≈11s（device 初始化+首编译）。旧 chip4 样本作废保留为「受污染样本」。
- 台账 10 行（6 个 distinct skill：remote-cann-development / npu-arch / model-infer-migrator / model-infer-runtime-debug / ascendc-env-check / model-infer-precision-debug）。

## 2026-11-04 12:00–12:25 · 两条线收口 + Lead 独立复核
- **ProSST（task-2 done）**：NPU forward 稳定（device 8，canary×3、3 次 run rc=0）；fp32 对齐 max_abs 0.0443 / cos 0.9999994 / argmax 77-77 / zero-shot ρ 0.999916；10 组优化全出数：eager fp32 52.3×（21.29ms）、npugraph_ex bf16 **102.2×（10.90ms）**、图+bs4 **375.4×/样本**、e2e 1.40–1.52×；结论是 e2e 99% 瓶颈在 CPU 结构量化（numpy O(E²) 子图匹配 3.26s）。
- **Pocket2Mol（task-1 done）**：NPU 端到端 episode p50 19.71s（CPU 49.23s，2.50×），单步 11.2×/forward 6.9×；合法性 run 200 forwards 后 finished=2、RDKit 重建 **2/2 单片段合法**并落盘 SMILES/SDF；固定输入分段对齐 max_rel ≤5.16e-6、cosine ≥0.9999998、element/bond argmax 与 frontier sign 100%、kNN 边索引 CPU↔NPU 逐元素相同；优化 3 组：bf16 0.86×（拒绝）、inductor/npugraph_ex 编译 >10min 超预算；发现 NPU 单步 472ms 中裸 forward 仅 57.6ms（**88% host/device 开销**）。
- **Lead 独立复核（不依赖 teammate 数字）**：
  - ProSST：在 device 8 重跑 `npu_align.py`（rc=0）→ fp32 p50 **22.859ms**、max_abs **0.044343**、cos **0.999999398**、argmax **77/77**，与 track 完全一致；重跑优化组得到 bs4+graph p50 **12.39ms / 359.7×**（track 11.87ms/375.4×，差 ~4%，共享机噪声内）。
  - Pocket2Mol：在 Phy-ID 12 重跑 `bench_quick.py` → fp32 **56.94ms**（track 57.60ms）、bf16 **66.00ms**（track 67.28ms），一致；用 RDKit 复核交付 SMILES：2/2 parse 成功、fragments=1，与合法率结论一致。
  - 复核期间在 Phy-ID 10/14 各遇到一次 `507034 vector core timeout`（连 matmul+embedding canary 都超时），杀死重试/换卡后正常 → 再次证明设备故障是间歇性的，canary 协议有效。
- 台账终态 14 行 / 7 个 distinct skill；两份 track_report.md + metrics + patch 已本地落盘并与远程一致。

## 2026-11-04 14:20–14:35 · 后续追问：结构量化器能否迁 NPU（Lead 实测）
- 用户追问「CPU 结构量化器是否有方法迁移到 NPU」。Lead 拆解 `PdbQuantizer` 并做分段实测 + NPU 原型（script `scripts/probe_quantizer_npu.py`，device 8，canary 通过）。
- **关键发现（上游算法缺陷）**：`process_pdb_file` 对每个 anchor 调一次 `generate_pos_subgraph`，而后者每次重建全部 anchor（第 223 行把 `anchor_nodes` 覆盖成 `len(aa_seq)`）→ 建了 5625 个子图，实际只需 75 个，**75× 冗余**。
- 分段实测：解析+图构建 8.31 ms（留 CPU）；子图构建单次全量 41.58 ms（上游因冗余 ~3.1 s）；**GVP encoder 610.12 ms → NPU 19.82 ms（30.8×，max_abs 2.59e-6）**；**KMeans 4.32 ms → NPU 0.17 ms（标签 75/75 一致）**。
- 组合实测：量化器 3.665 s → **73.9 ms**；端到端（量化+tokenize+forward）：
  A 上游+CPU forward 4431.3 ms / B 上游量化器+NPU forward 3703.8 ms（1.20×）/ **C 修冗余+GVP/KMeans NPU+NPU forward 95.7 ms（46.3×，p90 96.5）** / D 再加 npugraph_ex 99.8 ms（有 8.5 s 离群，不稳定）。
- 结构 token 与上游 CPU **75/75 完全一致**；相对原报告 CPU 基线 5072.2 ms 为 **53.0×**。
- 主报告已同步更新（TL;DR、§5.4、§6、§8、§10 与新增附录 C），并新增 `reports/quantizer-npu-feasibility.md`。





## 2026-11-04 15:50–16:05 · 继续优化：量化器 95.7 → 37.5 ms（三轮）
- 用户要求「继续按你的思路优化」。Lead 按上一轮拆出的瓶颈继续做，全部在 device 8、canary 通过、threads=1 下实测。
- **第二轮（向量化 + 去 PyG 批处理）**：
  - 子图构建从上游 O(E×E_sub) 全对比较改为边哈希（key=u*L+v → argsort + searchsorted），子图+PyG 组装 **46.92 → 5.32 ms（8.8×）**；
  - 去掉 75 个 	orch_geometric.Data + Batch.from_data_list，直接拼一份 (node_s, node_v, edge_index+偏移, edge_s, edge_v, batch) 张量；
  - 量化器 **73.9 → 26.4 ms**，e2e **95.7 → 45.9 ms**（eager forward）→ 96.6×。
- **第三轮（forward 图模式）**：ProSST forward 	orch.compile(npugraph_ex, dynamic=False) fp32 **21.3 → 12.1 ms**；e2e **37.51 ms（p90 37.55, max 37.62, n=7）** → **118.1× vs 同场 CPU 4431.3 ms / 135.2× vs 原基线 5072.2 ms**。
- **负收益记录**：GVP encoder 自身图模式 19.6→21.2 ms（模型小、capture 开销高）→ 否否；bf16 forward 与 fp32 图模式持平（37.68 vs 37.51）→ 弃用。
- **踩坑**：上一轮 npugraph_ex 的 8.5 s 离群根因是 capture 区间内做 H2D 拷贝（.to(dev) 写在被编译函数里）；把输入先搬 device 后稳定。
- 一致性：结构 token 与上游 CPU **75/75 一致**；产物 erify/{quantizer_fast,quantizer_fast_graph,e2e_graph_fwd}.json，报告附录 C §C.4 已更新，Word 文档已重新生成。
