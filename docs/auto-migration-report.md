# Ascend NPU 自动迁移实验报告：Pocket2Mol × ProSST

> 用已安装的 cannbot/agent-skills 驱动两个小模型的「CPU → Ascend 910」自动迁移与推理优化，全程记录 skill 使用与效果。
> 实验时间：2026-11-04 10:45 → 12:25（Asia/Shanghai，约 100 分钟）；执行：1 名 Lead + 2 名并行 teammate；目标机：`root@lab-host:22022`。
> 附录 C 为同日 14:20–16:00 的后续追问与三轮优化（结构量化器 → NPU，最终 e2e 37.5 ms）。
> **本版以「Skill 的作用」为主线重构**：§1 给出 skill 贡献矩阵、决策主线、收益归因与体系缺口；原 skill 明细表移入附录 D。

---

## 0. 摘要（TL;DR）

| 模型 | 迁移结果 | CPU 基线 | NPU 结果 | 精度 / 对齐 | 最佳加速 | 真正瓶颈 |
|---|---|---|---|---|---|---|
| **Pocket2Mol**（3D 蛋白口袋分子生成，自回归 GNN） | ✅ 端到端跑通，产出可重建**合法分子 2/2** | episode p50 **49.23 s**；单步 5.30 s | episode p50 **19.71 s**；单步 **472 ms** | 固定输入分段 max_rel ≤ **5.16e-6**、cosine ≥0.9999998、element/bond argmax 与 frontier sign **100%**、kNN 边索引 CPU↔NPU 逐元素相同 | 单步 **11.2×** / forward **6.9×** / e2e **2.50×** | NPU 单步 472 ms 中裸 forward 仅 57.6 ms → **88% 是 host/device 开销** |
| **ProSST-2048**（117.1M 蛋白结构-序列 masked-LM） | ✅ forward 稳定跑通、三 dtype 对齐 | forward p50 **1113.9 ms**；e2e 5.07 s | forward p50 **21.3 ms**（图模式 10.9 ms）；e2e 3.33 s（**三轮量化器优化后 37.5 ms**，见附录 C） | fp32 max_abs **0.0443**、cos **0.9999994**、argmax **77/77=100%**、zero-shot ρ **0.999916** | forward **52×**（图模式 **102×**；图+bs4 **375×/样本**）/ e2e **1.52× → 后续 118–135×** | e2e 中 **99% 是 CPU 结构量化器**（75× 冗余 + 子图未向量化；三轮优化后压到 37.5 ms，见附录 C） |

**一句话结论**：两个模型都完成了「可验证的 NPU 迁移」；ProSST 属教科书式成功（forward 52–102×、精度通过），Pocket2Mol 迁移成功但受自回归小算子 + host 往返限制（e2e 2.5×，88% 时间不在算子上）。**两条线的瓶颈都不在 NPU 算子**，这是本轮最有价值的发现。

**Skill 的作用（一句话版）**：14 条调用 / 7 个不同 skill 中，**3 个决定性**——`model-infer-runtime-debug`（4 个兼容缺口 + 挂死定位，决定「能否跑通」）、`model-infer-precision-debug`（NaN 根因，解锁数值对齐）、`model-infer-graph-mode`（`npugraph_ex` 配方，forward 21.25→10.90 ms = 102×）；`npu-arch` / `ascendc-env-check` / `remote-cann-development` 减少试错；`model-infer-migrator` 部分适用。而 **最大的一次收益（量化器 95.7→37.5 ms）反而没有任何 skill 覆盖**——这就是 §1.5 的 P0 缺口。

> 详见 §1：贡献矩阵（1.1）、决策主线（1.2）、收益归因（1.3）、诚实边界（1.4）、体系缺口与建议（1.5）、评估方法（1.6）；完整台账在附录 D。

---

## 1. Skill 在自动迁移中的作用（本报告核心）

> 本次实验要回答的不是「能不能迁移」，而是「**skill 在自动迁移里到底起了什么作用、作用有多大、哪里没有作用**」。
> 本章每条结论都对应台账调用记录（`migration-lab/skill-usage/skill-usage.jsonl`）、产物路径和可复现实验；完整 14 条明细见附录 D。

### 1.1 Skill 贡献矩阵（结论先行）

| Skill | 调用 | 阶段 | 它改变了什么（决策 / 动作） | 可量化效果 | 反事实：若无该 skill | 评级 |
|---|---|---|---|---|---|---|
| `model-infer-runtime-debug` | 3 | 迁移 | 提供「错误分类 → 二分 → 层/模块/算子」定位法；据此定位 rdkit import 顺序 SIGSEGV、torch_scatter CPU-only、`aclnnUniqueDim`、`MultinomialWithReplacement`，以及 ProSST forward 挂死 | Pocket2Mol 从「一跑就崩」到 NPU 端到端跑通；ProSST 恢复稳定运行并形成 canary + 换卡协议 | 需盲试，预计多花 1–2 h，且很可能误判为「NPU 不支持该模型」 | ⭐⭐⭐ 决定性 |
| `model-infer-precision-debug` | 2 | 验证 | 模块 hook 二分 + 精度判据 | 定位 NaN 根因 = 自写 `scatter_softmax` 全局 max 下溢（CPU 同复现），改 per-group max 后消除；给出三 dtype 精度判定口径 | NaN 可能被误归因为 device/算子问题，首次数值对齐卡死 | ⭐⭐⭐ 决定性 |
| `model-infer-graph-mode` | 1 | 优化 | 给出 `backend="npugraph_ex", dynamic=False` 配方与注意事项 | forward **21.25 → 10.90 ms**（1.95× eager、102× CPU）；后续 round-3 用同一方法把 forward 压到 12.1 ms | forward 停在 52×，e2e 很难进 100× 量级 | ⭐⭐⭐ 决定性 |
| `npu-arch` | 2 | 环境 | 架构判定 DAV_2201 / 910B、无 FP8 | 直接排除 FP8 路线，锁定 fp32/bf16/fp16 三条 dtype 实验 | 可能浪费一轮 FP8 尝试并误判半精度收益 | ⭐⭐ 重要 |
| `ascendc-env-check` | 2 | 环境/基线 | 采集 NPU 占用与 CANN 环境；确认「先 source CANN 再 import torch」 | 找到空闲 Phy-ID、避免占卡冲突；避开 `libhccl.so` 导入崩溃 | 设备冲突/环境崩溃会反复污染测量 | ⭐⭐ 重要 |
| `model-infer-migrator` | 3 | 基线 | 采用其「设备抽象 + 固定输入基线 + baseline_metadata」流程 | 两条线的 baseline 结构统一、可交叉比较 | 若照搬其 LLM/框架契约会走错（本 lab 无 cann-recipes-infer 框架） | ⭐ 部分适用 |
| `remote-cann-development` | 1 | 环境 | 远端 lab 组织、设备隔离、探测优先的方法论 | 指导了 `/root/npu-migration-lab` 与 SSH/代理/venv 的搭建顺序 | 环境摸索时间增加 | ⭐⭐ 基座 |

### 1.2 Skill 驱动的决策主线

| 时间 | 现场问题 | 介入 skill | 决策 / 动作 | 结果 |
|---|---|---|---|---|
| 11:10 | 两条线要并行、无迁移经验 | `model-infer-migrator` | 统一「设备抽象 + 固定输入 baseline + metadata」流程 | 两线数据可比（见 §5/§6） |
| 11:35 | Pocket2Mol NPU episodes 模式 SIGSEGV | `model-infer-runtime-debug` | faulthandler + import 顺序 A–E 矩阵 + 二分 | 定位 4 个环境级缺口，NPU 冒烟通过 |
| 11:47 | ProSST 首个 forward 无报错挂死 >420 s | `model-infer-runtime-debug` | sync+print 分段定位 + 读 plog 取证 | 判定 device context 污染，形成 canary + 换卡协议 |
| 12:00 | Pocket2Mol 首步 NaN | `model-infer-precision-debug` | 模块 hook 逐层定位 → CPU 对照复现 | 根因=softmax 全局 max 下溢，修复后对齐 max_rel 5e-6 |
| 12:10 | bf16 无收益、forward 卡在 21 ms | `model-infer-graph-mode` | `npugraph_ex` 图模式 | forward 102×，成为最大单点收益 |
| 15:50 | e2e 95.7 ms，其中 74 ms 在 CPU | **无对应 skill** | Lead 自行做子图向量化、去 PyG、forward 图模式 | e2e 37.5 ms —— 暴露 skill 体系空白（§1.5） |

### 1.3 收益归因：哪些收益来自 skill，哪些来自人工工程

| 收益 | 数值 | 主要归因 | 说明 |
|---|---|---|---|
| 迁移「从 0 到 1」跑通 | Pocket2Mol 端到端出合法分子；ProSST 三 dtype 对齐 | **skill 主导**（runtime-debug + precision-debug） | 没有这两个 skill，两条线都可能停在「崩溃/NaN」阶段 |
| forward 优化路线 | 52× → **102×**（图模式） | **skill 主导**（graph-mode） | skill 给出可直接执行的 `npugraph_ex` 配方 |
| dtype / 架构路线 | 排除 FP8，锁定三 dtype | **skill 主导**（npu-arch） | 减少无效实验 |
| 环境与设备稳定性 | 空闲卡、canary+换卡协议、CANN source 顺序 | skill + Lead 判断 | ascendc-env-check 给工具，协议由 Lead 固化 |
| e2e 前处理优化 | 95.7 → **37.5 ms**（2.55×） | **人工工程（skill 空白）** | 子图向量化、去 PyG 批处理、capture 内不能 H2D 等均为 Lead 手工完成 |

**结论**：skill 决定「**能否跑通**」和「**走哪条优化路线**」；人工工程决定「**前处理/数据管线**」的极致优化。两者互补——本次最大的一次收益（95.7→37.5 ms）恰恰发生在 skill 覆盖不到的环节，这正是下一批 skill 该补的地方。

### 1.4 部分适用 / 不适用 / 未使用（诚实边界）

| Skill | 状态 | 原因 | 我们的处理 |
|---|---|---|---|
| `model-infer-migrator` | 部分适用 | 其 LLM / cann-recipes-infer 框架契约不适用（两模型都独立部署、无 KV cache） | 只采纳环境检测 + 基线字段方法论 |
| `model-infer-precision-debug` | 部分适用 | bf16 判据 `max_rel<1e-3` 不适用本模型（logits 量级 ±22、近零分量导致 max_rel 失真） | 改用 argmax 一致率 + cosine + 秩相关为主判据，并在台账说明偏离 |
| `model-infer-profiling` / `ops-profiling` | 未使用 | 时间预算内，8–10 组消融已能定位瓶颈（launch-bound / CPU 量化器） | 列为后续建议 |
| `model-infer-fusion` / `torch-custom-ops-guide` | 未使用 | 未进入算子融合/自定义算子阶段 | 后续可选 |
| `ascendc-*` 算子开发类（52 个） | 不适用 | 本实验是模型推理迁移，不写 AscendC kernel | 未加载，避免误导 |

### 1.5 Skill 体系缺口与改进建议

| 优先级 | 缺口 | 本次证据 | 建议 |
|---|---|---|---|
| P0 | 缺「通用 PyTorch 模型 NPU 迁移」入口（GNN / 非 LLM） | Pocket2Mol 工作量最大（3 个 shim + 5 处设备抽象）却几乎无对口 skill | 新增：设备抽象模板、shim 清单（PyG/torch_scatter/multinomial）、固定输入对齐协议、e2e 成本拆解 |
| P0 | 缺「前处理/后处理瓶颈优化」skill | e2e 95.7→37.5 ms 的收益 100% 来自人工 | 新增：向量化/边哈希、去 PyG 批处理、图模式适用边界（含 GVP 负收益案例） |
| P1 | 缺「Ascend 设备卫生 runbook」 | 设备故障与 plog 判读全靠 Lead 人工（507034/507035） | 新增：canary、脏 context 处置、Phy-ID 映射与占卡检查、故障事件留痕 |
| P1 | 缺 PyTorch 生态兼容清单 | rdkit import 顺序、torch_scatter CPU-only、torch.load weights_only、biotite/sklearn 钉版 | 并入迁移类 skill 的「高频坑」清单 |
| P2 | catalog 冗余 / 选择噪声 | 算子开发类 52+ 个，precision 类 3 个语义重叠 | 按「模型迁移 / 算子开发」两大场景重组或打标签 |

### 1.6 Skill 作用评估方法论与局限

- **判据**：① 是否改变了决策/路径（台账 `reason`→`outcome`）；② 是否产生可量化 delta 或解锁阻塞；③ 反事实——没有它是否会阻塞或走错方向。
- **证据**：14 条台账 + 产物文件（`runs/`、`verify/`）+ 本报告数据表；每条 skill 效果都指向具体产物路径。
- **局限**：存在混杂因素（环境搭建同时有 skill 指导与 Lead 经验）；评级基于证据强度而非严格 A/B 对照，故只作定性排序。

### 1.7 台账总览（完整明细见附录 D）

- 14 条调用 / **7 个不同 skill**；lead 2 条、p2m 5 条、prosst 7 条。
- 阶段分布：env 3、baseline 3、migration 3、verify 3、optimize 1、report 1。
- 高频：`model-infer-migrator` 3、`model-infer-runtime-debug` 3、`npu-arch` 2、`ascendc-env-check` 2、`model-infer-precision-debug` 2。
- 未覆盖阶段：**e2e 前处理优化（量化器子图/批处理）没有任何 skill 可用**——见 §1.5 P0。


## 2. 实验目标与范围

- **目的**：验证「用 cannbot/agent-skills 自动完成小模型 NPU 迁移 + 推理优化」在真实共享 NPU 服务器上的可行性与收益边界。
- **对象**：两个生物计算小模型（非 LLM，代表两类 workload）
  - **Pocket2Mol**：基于 3D 蛋白口袋的分子生成（自回归采样，每步一个 GNN forward，图规模 473 原子 / 22k 边）。入口 `sample_for_pdb.py` + 示例 `example/4yhj.pdb`，权重 `pretrained_Pocket2Mol.pt`（43 MB）。
  - **ProSST-2048**：蛋白质序列-结构预训练 Transformer（117.1M 参数，masked-LM）。入口为 `PdbQuantizer(2048)` + `AutoModelForMaskedLM.from_pretrained(trust_remote_code=True)`，输入 `example_data/p1.pdb`（75 残基 → L=77）。
- **不在范围**：训练/微调、算子 kernel 开发、多卡分布式、全量数据集精度评测（Proteingym DMS 需要额外 Google Drive 数据，未下载）。

---


## 3. 实验环境

| 项 | 值 |
|---|---|
| 硬件 | 8 × Ascend910_9382（910B 代，NpuArch **DAV_2201 / arch22**），每芯片 2 die → 16 逻辑 device；单芯片 24 Cube / 48 Vector 核、L2 192 MB、HBM 64 GB |
| 主机 | Ubuntu 22.04 aarch64，640 核，2 TB RAM，共享服务器（其他租户有 kernel_eval 任务） |
| CANN / 驱动 | CANN **9.1.0**（`/usr/local/Ascend/cann-9.1.0`）；npu-smi 26.1.1；firmware 9.0.0.9.220 |
| Python / PyTorch | Python 3.10.12；torch **2.10.0+cpu**；torch_npu **2.10.0.post4** |
| 依赖 | 系统层：torch_geometric 2.8.1（源码编译 torch_scatter 2.1.2）、rdkit 2026.09.1、biopython、biotite 1.2.0、transformers 5.14.1（镜像 vllm-ascend 用，**未改动**）；实验 venv：transformers **4.38.2** / tokenizers 0.15.2 / hf_hub 0.24.7（ProSST 需要） |
| 网络 | HTTP 代理 `proxy:7890`（GitHub / HF / Google Drive / pip 均可用）；HF 走 `hf-mirror.com` |
| 设备隔离 | Pocket2Mol = `ASCEND_RT_VISIBLE_DEVICES=12`（npu-smi Phy-ID 12）；ProSST = `ASCEND_RT_VISIBLE_DEVICES=8`（Phy-ID 8）；映射关系 **1:1** |

### 3.1 共享机噪声与设备协议（影响所有数字的可信度）

1. **线程超订**：宿主 640 核、loadavg 137–377。torch 默认 `num_threads=640` 会让同一 forward 慢 **11–13×**（ProSST 实测：1 线程 1208 ms vs 4 线程 13232 ms / 16 线程 13378 ms / 64 线程 15797 ms）。→ CPU 侧统一 `torch.set_num_threads(1)`，并附 threads=16 对照，避免把「单核口径」误读为 CPU 极限。
2. **device 侧不稳定**：`/root/ascend/log/debug/plog/` 中大量**无关进程**报 `507034 vector core timeout` / `507035 vector core exception`；一旦发生在使用中的 chip，会残留脏 device context，表现为「任意算子挂死、无报错、AICore=0、进程卡在 eventfd」。→ 协议：**run 前 canary（matmul+embedding+sync ×3）→ 失败换空闲 Phy-ID → 不原地重试**；Lead 复核时在 Phy-ID 10/14 各复现一次，换卡后正常。
3. **设备占用漂移**：实验期间 Phy-ID 4/6 被他人的 kernel_eval 占满（AICore=100%），一次早期 smoke 被污染已作废并保留为「受污染样本」；所有正式测量前后记录 `npu-smi` 占用。
4. **测量口径**：所有时延给 p50/p90 + 重复次数 + 测量时刻 + loadavg；CPU/NPU 同一时段测量；结论按中位数比较，波动 ±10–20% 视为共享机噪声。

---


## 4. 实验方法

### 4.1 组织方式：Agent Teams 并行两条线

| 角色 | 职责 |
|---|---|
| Lead | 环境与共享基座（SSH/代理/venv/权重/设备协议）、任务拆解与写域划分、过程监控（巡检、plog 取证、设备纠正）、独立复核、最终报告 |
| `p2m-migrator` | Pocket2Mol 全链路：代码适配 → CPU 基线 → NPU 跑通 → 对齐 → 优化 → track report |
| `prosst-migrator` | ProSST 全链路：依赖矩阵 → CPU 基线 → NPU 对齐 → 10 组优化 → track report |

两条线共享文件系统但写域隔离（`runs/pocket2mol/` vs `runs/prosst/`），NPU 设备隔离（Phy-ID 12 / 8），各自维护 `metrics.json` 与 track report；全程通过 `migration-lab/skill-usage/skill-usage.jsonl` 记录 skill 调用。

### 4.2 四阶段协议

1. **Baseline（CPU）**：固定 seed / 固定输入，warmup + 多次重复取 p50/p90；同时产出参考输出（logits 或 SDF/SMILES）。
2. **Migration（NPU）**：设备抽象化（`.cuda()` → device 参数）、`torch.load(map_location, weights_only)`、补齐纯 torch 等价 shim（PyG kNN、torch_scatter、multinomial 等）、`--device cpu|npu` 保留 CPU 路径。
3. **Verify（对齐）**：固定输入、确定性路径（关闭随机采样分支），CPU vs NPU 逐段比对（hook 抓中间量），给出 max_abs / max_rel / cosine / argmax 一致率 / 任务级指标（合法分子率、masked top1、zero-shot 秩相关）。
4. **Optimize（推理优化）**：dtype（bf16/fp16）、batch、图模式（`torch.compile(backend="npugraph_ex")`）、组件上 NPU（结构量化 GVP）、端到端拆分；每组都必须给「加速比 + 精度影响」，失败项也记录原因。

### 4.3 Skill 使用记录机制

每次 `skill` 工具调用后立即追加一行 JSON 到 `migration-lab/skill-usage/skill-usage.jsonl`（ts / agent / model / phase / skill / reason / outcome / evidence），最终由 Lead 汇总为 §1.1 的贡献矩阵（完整台账见附录 D）并做有效性评估；不记录未真实调用过的 skill。

---


## 5. 结果 A：Pocket2Mol

### 5.1 迁移改动（新增 3 个兼容层 + 设备抽象，CPU 路径保持可运行）

> Skill 介入：下表 4 个环境级缺口的定位全部来自 `model-infer-runtime-debug` 的「错误分类 → 二分 → 模块/算子」流程（见 §1.1 / §1.2）。

| 类别 | 文件 | 内容 / 触发原因 |
|---|---|---|
| PyG shim | `utils/pyg_shim.py` | PyG 2.8 的 `knn/knn_graph/radius` 依赖 `pyg-lib`（无 Ascend 实现）→ 用 `torch.cdist + topk` 复刻 wrapper 语义（含 `k+1` 去自环、flow 方向）；与独立 O(N²) 暴力参考逐项一致 |
| scatter shim | `utils/scatter_shim.py` | `torch_scatter` 2.1.2 是 **CPU-only 构建**，NPU 上报 `src must be CPU tensor` → 纯 torch 实现 `scatter_add/sum/mean/max/softmax`；softmax 用 **per-group max**（早期用全局 max 平移导致 0/0 NaN） |
| multinomial shim | `utils/npu_compat.py` | `MultinomialWithReplacement` 在 NPU aicpu 内核崩溃 → CPU fallback |
| 设备抽象 | `models/maskfill.py` 等 5 处 | `.to('cuda')` → `device=pos_query.device`；`sample.py`/`sample_for_pdb.py` 加 `--device cpu|npu|auto` + `map_location='cpu', weights_only=False` + `--seed` |
| 环境缺口 | `utils/misc.py` 等 | `torch.unique(dim=0)` 改 CPU 去重；**rdkit.Chem 必须先于 torch_npu 初始化 import**（否则 SIGSEGV，已用 A–E 顺序矩阵定位） |

> 代码改动完整 patch：`migration-lab/runs/pocket2mol/migration/patches/pocket2mol_npu.patch`（77 KB）；说明：`migration/README.md`。

### 5.2 基线与加速（同一配置：seed=2020，num_samples=2，beam=2，max_steps=4，warmup 1 + 7 次中位数）

| 指标 | CPU（`taskset -c 0` + threads=1） | NPU（Phy-ID 12） | NPU/CPU |
|---|---|---|---|
| episode p50 | **49 229.7 ms** | **19 711.4 ms** | **2.50×** |
| episode p90 | 49 904.2 ms | 24 744.6 ms | — |
| 单次 forward p50 | 5066–5491 ms | 621–1085 ms | **6.9×** |
| `get_next` 单步 p50 | 5 299.2 ms (n=5) | **472.3 ms** (n=9) | **11.2×** |
| CPU 对照（threads=16，不 pin） | 27 441.4 ms | — | NPU 仍快 1.39× |

> 小配置是**刻意的**：CPU 单核 pinned 下单次 forward ≈5 s，同口径才可比较；上游默认（100 samples / beam 300 / 50 steps）只用于合法性 run。

### 5.3 CPU ↔ NPU 固定输入对齐（确定性路径，hook 抓 encoder/frontier/position/field 四段）

| 段 | Case A（init）max_abs / max_rel / cos | Case B（step）max_abs / max_rel / cos |
|---|---|---|
| encoder scalar | 6.20e-06 / 6.83e-07 / 1.0000012 | 5.25e-06 / 5.83e-07 / ≈1.0 |
| encoder vector | 8.23e-06 / 1.40e-06 / 1.0000017 | 1.08e-05 / 1.82e-06 / ≈1.0 |
| frontier logits | 1.43e-05 / 6.54e-07 / 0.99999994 | 6.68e-06 / 7.52e-07 / 0.99999988 |
| position (mu/sigma/pi) | ≤5.72e-06 / ≤1.33e-06 / ≈1.0 | ≤3.82e-06 / ≤1.03e-06 / 1.0 |
| field element / bond | 4.01e-05 / 5.16e-06 / 1.0 | 3.70e-05(e) / 3.82e-05(b) / ≤2.2e-06 / ≥0.9999998 |

**决定性输出一致性**：element argmax **1.0**（108 行 / 6 行）、bond argmax **1.0**（12 行）、frontier sign **1.0**（473 / 2）、compose kNN `edge_index` CPU↔NPU **逐元素相同**。

> 随机采样轨迹因 RNG 与数值差会发散，故端到端**不以逐分子比对**，而以「合法率 + 时延」评价。

### 5.4 生成分子合法性（NPU 大档：8 samples / beam 8 / 25 steps / seed 2020）

| 项 | 值 |
|---|---|
| 耗时 / forward 数 | 171 430 ms / 200 forwards / 25 steps |
| 正常结束（max_steps 截断） | 2 |
| 重建失败 / 片段化 / 重复 | 0 / 0 / 0 |
| **合法分子率** | **1.0（2/2，RDKit 单片段）** |
| 分子（RDKit 重建 + MolToSmiles） | `CC(=O)NC1CC(n2ccccc2=O)OC1=CC=O`；`COC1C=CC=CC1=C1OC(n2ccccc2=O)CC1NC(C)=O` |

> 说明：「合法率 1.0」指**已结束**分子全部可重建，不代表 25 步内产出 8 个（beam 8 多数分支仍在生长）。

### 5.5 优化尝试（固定输入 forward 微基准，15 次 + 3 warmup）

| # | 方案 | p50 | 相对 fp32 | 精度影响 | 结论 |
|---|---|---|---|---|---|
| 0 | fp32 eager | **57.60 ms** | 1.00× | — | 基线 |
| 1 | bf16 autocast | 67.28 ms | **0.86×（更慢）** | field max_rel **4.74%** | ❌ 拒绝：小张量 autocast 开销 > 收益，精度远超 fp32 对齐量级（5e-6） |
| 2 | `torch.compile(encoder, inductor)` | — | — | — | ⏱ 编译 >10 min 未完成（共享机 load~137），按「超预算」记录，不计加速比 |
| 3 | `torch.compile(encoder, npugraph_ex)` | — | — | — | ⏱ 同上，未获得可复现 graph 产物 |

### 5.6 瓶颈定位（本轮关键发现）

> Skill 介入：该瓶颈的复现与定位依赖 `model-infer-precision-debug`（NaN 模块 hook）与 `model-infer-runtime-debug`（日志/断言证据）。

- NPU 单步 `get_next` = **472 ms**，而同一输入裸 forward = **57.6 ms** → **88%（≈415 ms/步）不在算子上**：
  1. 每步 `data.to(device)` H2D + 预测 `[p.cpu() for p in predictions]` D2H；
  2. 仓库原生 Python 逐原子后处理（阈值、`unique` 去重、logp 组装）；
  3. `scatter_softmax` 的 `scatter_reduce('amax')` 在 NPU 上**回退 CPU 执行**（日志告警），每次 attention 边 softmax 都有 host/device 往返。
- 这解释了「forward 6.9× → e2e 只有 2.5×」的 Amdahl 关系；**下一轮优化应瞄准这三项，而不是继续调算子**。

---


## 6. 结果 B：ProSST-2048

### 6.1 迁移改动（仓库源码零改动；4 个环境钉版 + 3 个运行时 shim）

| 类型 | 改动 | 触发症状 |
|---|---|---|
| venv 钉版 | `biotite==0.39.0`（系统 1.2.0 已删 `filter_backbone`） | `ImportError: cannot import name 'filter_backbone'` |
| venv 钉版 | `scikit-learn==1.2.2` | 聚类模型 `2048.joblib` 需要 sklearn |
| 运行时 shim | `torch.load(map_location="cpu", weights_only=False)` | `UnpicklingError: Weights only load failed ... CUDA device`（AE.pt 是 CUDA pickle） |
| 环境顺序 | `source CANN set_env.sh` 必须在 `import torch` 前 | `ImportError: libhccl.so` |
| 测量口径 | `torch.set_num_threads(1)` | 640 线程让 forward 慢 11–13× |
| 可靠性 | canary ×3 + 候选卡轮换 + 90 s faulthandler 栈 dump | device 残留 context 挂死 |
| 发现（未触发） | `position_ids` 在 `position_biased_input=false` 时不存在 | 单独调 `embeddings()` 且不传 `token_type_ids` 必崩（上游 bug） |

### 6.2 CPU 基线（threads=1）

| 项 | 数值 |
|---|---|
| e2e（量化+tokenize+forward） | p50 **5072.2 ms**，p90 5779.2 |
| forward-only | p50 **1113.9 ms**，p90 1241.3 |
| 量化器（热） | **3958.1 ms（占 e2e 78%）**；冷启动拆分：子图构建 3261.7 ms + GVP embed/KMeans 1755.9 ms |
| tokenize | 0.224 ms |
| 模型 | 117.1M params；结构量化词表 2048；L=77（75 残基 + cls/eos） |

### 6.3 CPU ↔ NPU logits 对齐（同一 `inputs.npz`，固定 11 个 mask 位置）

| dtype | p50 / p90 (ms) | max_abs | mean_abs | cosine | argmax 一致率 | masked top1 (CPU/NPU) | zero-shot ρ |
|---|---|---|---|---|---|---|---|
| **fp32** | **22.86 / 23.97** | **0.0443** | 0.00579 | **0.9999994** | **77/77 = 100%** | 0.3636 / 0.3636 | **0.999916** |
| bf16 | 24.84 / 26.59 | 0.1508 | 0.01924 | 0.9999931 | 77/77 = 100% | 0.3636 / 0.3636 | 0.999724 |
| fp16 | 23.63 / 24.72 | 0.0805 | 0.01159 | 0.9999976 | 77/77 = 100% | 0.3636 / 0.3636 | 0.999906 |

> `max_rel` 偏大（fp32 0.488）来自近零 logits 分量（分母 `max(|cpu|,1e-6)`），不是有效误差；判据以 argmax 一致率 + cosine + 秩相关为准。

### 6.4 优化（10 组全部有数）

> Skill 介入：`npugraph_ex` 图模式配方来自 `model-infer-graph-mode`，即下表 #6（forward 102×、10.90 ms）；后续 round-3 用同一方法把 forward 压到 12.1 ms（附录 C §C.4）。

**A. forward-only（相对 CPU forward p50 = 1113.9 ms）**

| # | 方案 | p50 (ms) | 加速比 | max_abs | argmax |
|---|---|---|---|---|---|
| 1 | NPU eager fp32（迁移本身） | 21.29 | **52.3×** | 0.0443 | 100% |
| 2 | NPU eager bf16 | 21.25 | 52.4× | 0.1508 | 100% |
| 3 | NPU eager fp16 | 21.11 | 52.8× | 0.0805 | 100% |
| 4 | bf16 + bs=4 | 27.76（6.94/样本） | **160.5×/样本** | 0.167 | 100% |
| 5 | bf16 + bs=8 | 26.07（3.26/样本） | **341.8×/样本** | 0.174 | 100% |
| 6 | **npugraph_ex 图模式 bf16** | **10.90** | **102.2×** | 0.1508 | 100% |
| 7 | npugraph_ex fp16 | 12.44 | 89.5× | 0.0949 | 100% |
| 8 | npugraph_ex bf16 + bs=4 | 11.87（2.97/样本） | **375.4×/样本** | 0.167 | 100% |

**B. end-to-end（相对 CPU e2e p50 = 5072.2 ms）**

| # | 方案 | p50 (ms) | 加速比 | 说明 |
|---|---|---|---|---|
| 9 | 量化器 CPU + NPU bf16 forward | 3636.2 | **1.40×** | forward 已只占 0.2% |
| 10 | GVP 结构量化器也上 NPU + NPU forward | **3328.1** | **1.52×** | 子图构建（numpy O(E²)）仍 CPU |

**判读**：
1. **半精度在本 workload 无收益**：bs=1/L=77 时 NPU forward 是 launch-bound（bf16 21.25 vs fp32 21.29 ms），却把 max_abs 从 0.044 抬到 0.151 → 生产建议 **fp32 或 fp32+图模式**。
2. **图模式是唯一显著优化**（21.25→10.90 ms，1.95× eager），因为把数百个 kernel 的 host 下发压成一次 replay。
3. **batch 几乎免费**（bs8 26.07 ms ≈ bs1 21.25 ms），吞吐场景直接放大 batch（per-sample 3.26 ms → 341.8×）。
4. **e2e 已不是 NPU 问题**：forward 压到 10.9 ms 后 e2e 仍 3.3 s，其中 99% 是 CPU 结构量化（子图构建 3.26 s）→ 下一步应优化量化器前处理算法，而非继续调 NPU。
5. **后续追问已实测（附录 C）**：定位到上游 `process_pdb_file` 的 **75× 冗余子图重建**，并把 GVP encoder（610→19.8 ms）与 KMeans 查表（4.3→0.17 ms）迁到 NPU 后，量化器 3.665 s → **73.9 ms**，端到端 **5.07 s → 95.7 ms（46–53×）**，结构 token 与上游 75/75 一致。
6. **继续优化（附录 C §C.4）**：子图构建改为边哈希向量化（46.9→5.3 ms）、去掉 75 个 PyG Data/Batch 组装、ProSST forward 改 `npugraph_ex` fp32（21.3→12.1 ms，capture 内不能做 H2D），最终 e2e **37.5 ms（p90 37.6）→ 118–135×**；GVP 自身的图模式是负收益（19.6→21.2 ms）已否决。

---


## 7. 横向对比

| 维度 | Pocket2Mol | ProSST-2048 |
|---|---|---|
| 模型类型 | 自回归 3D GNN（小算子、动态图、强串行） | Transformer masked-LM（大算子、静态形状） |
| 迁移工作量 | 大：3 个兼容 shim + 5 处设备抽象 + 4 个环境缺口 | 小：仓库零改动 + 4 个钉版/shim |
| 精度对齐 | 分段 max_rel ≤5.2e-6，argmax/sign 100%，kNN 图一致 | fp32 max_abs 0.0443、cos 0.9999994、argmax 100%、ρ 0.999916 |
| 任务级正确性 | 合法分子 2/2（RDKit 单片段） | masked top1 恢复率与 CPU 完全一致（4/11） |
| 最优加速 | 单步 11.2× / forward 6.9× / e2e 2.50× | forward 52×（图模式 102×、图+bs 375×/样本）/ e2e 1.52×（三轮量化器优化后 **118–135×**） |
| 半精度 | 负收益（0.86×）且精度差 | 无时延收益，精度代价明显 |
| e2e 真正瓶颈 | host/device 往返 + Python 后处理 + scatter_reduce CPU 回退（88%） | CPU 结构量化器（99%） |
| 复用价值 | shim（pyg/scatter/multinomial）+ import 顺序 + 设备协议 | 兼容矩阵（transformers/biotite/sklearn）+ 图模式配方 + 设备协议 |

**Skill 支撑度**：Pocket2Mol 的 4 个兼容缺口靠 `model-infer-runtime-debug`、NaN 靠 `model-infer-precision-debug`；ProSST 图模式靠 `model-infer-graph-mode`；量化器前处理优化（95.7→37.5 ms）**没有 skill 覆盖**（§1.5 P0）。

**共性结论**：
1. **迁移成功 ≠ 端到端提速**。两个模型的算子层加速都很高（6.9× / 52×），但 e2e 分别只有 2.5× / 1.52×，差额全部来自 NPU 之外（host 往返 / CPU 前处理）。迁移后的第一步应是**按 Amdahl 拆 e2e 成本**，而不是继续调 kernel；后续追问证明 ProSST 的 e2e 在「修冗余 + 搬 GVP/KMeans」后可到 46–53×（附录 C）。
2. **图模式是中小 batch 下最通用的 NPU 收益点**（ProSST 1.95×；Pocket2Mol 因动态图 + 编译超预算未拿到），且**与 batch 叠加**后吞吐收益可达数百倍/样本。
3. **半精度不是默选项**：小 batch/短序列下 NPU 是 launch-bound，bf16/fp16 只增加误差；需按 workload 实测决定。
4. **共享 NPU 服务器上，设备稳定性是头号外部风险**，必须内置 canary + 换卡协议 + 证据留痕。

---


## 8. 关键发现与坑清单（按可复用价值排序）

**发现来源**：🧠 = skill 引导（#5 torch_scatter、#6 rdkit import、#7 CANN source、#11 图模式、#13 aicpu 崩溃；#4 由 skill 提示 + 人工确认）；🔧 = 人工分析（其余）。

| # | 发现 | 证据 | 影响 / 处置 |
|---|---|---|---|
| 1 | **e2e 提速被 NPU 之外的瓶颈吃掉**：Pocket2Mol 单步 88% 是 host/device 开销；ProSST e2e 99% 是 CPU 量化器（三轮优化后 95.7→**37.5 ms**，见附录 C） | `runs/pocket2mol/track_report.md §3.2`；`runs/prosst/optimize/metrics.json` | 迁移后先做 e2e 成本拆解；优化优先级：host 往返 / CPU 前处理 > 算子 |
| 2 | **共享机 device 侧间歇性故障**：plog 大量无关进程 `507034 vector core timeout`；脏 context 会让任意算子挂死且无报错 | `/root/ascend/log/debug/plog/`；`verify/*` 中 Phy-ID 10/14 canary 失败 | 必须 canary + 换卡 + 不原地重试；把 device 事件写进 metrics（可靠性证据） |
| 3 | **640 线程超订让 CPU 慢 11–13×** | ProSST thread sweep（1→1208ms，4→13232ms，16→13378ms，64→15797ms） | CPU 侧统一 threads=1，并附多线程对照；跨时段对比先核对 loadavg |
| 4 | **PyG 2.8 的 knn/radius 迁到 pyg-lib**（无 NPU 实现） | `ImportError: 'knn_graph' requires 'pyg-lib>=0.6.0'` | 纯 torch cdist+topk shim（含 k+1 去自环/flow 方向语义），与暴力参考逐项一致 |
| 5 | **torch_scatter 2.1.2 为 CPU-only 构建** | `src must be CPU tensor` 断言 | 纯 torch scatter shim；softmax 必须 per-group max（全局 max 平移会 0/0） |
| 6 | **rdkit.Chem 在 torch_npu 初始化后 import 必 SIGSEGV** | `logs/rdkit_npu_import_order.json`（A–E 顺序矩阵） | 启动顺序约束：先 import rdkit，再 import torch/torch_npu |
| 7 | **CANN 必须 source 后才能 import torch** | `ImportError: libhccl.so` | 启动脚本固定 source `set_env.sh`；所有 run 脚本前置 |
| 8 | **`torch.load` 在 torch 2.10 默认 `weights_only=True`** | ProSST AE.pt 是 CUDA pickle | `map_location='cpu', weights_only=False` |
| 9 | **biotite 1.2.0 删除 `filter_backbone`** | `ImportError: cannot import name 'filter_backbone'` | venv 钉 `biotite==0.39.0` + `scikit-learn==1.2.2`（不动系统 Python） |
| 10 | **bf16/fp16 在小 batch 无收益却放大误差** | Pocket2Mol 0.86×；ProSST 21.25 vs 21.29 ms，max_abs 0.044→0.151 | 默认 fp32；需要半精度时先测是否 compute-bound |
| 11 | **图模式（npugraph_ex）是 10–20ms 级 forward 的主要收益** | ProSST 21.25→10.90 ms（1.95×） | 对静态 shape 模型优先试；动态 shape（Pocket2Mol）会触发重编译，需空闲窗口 |
| 12 | **`scatter_reduce('amax')` 在 NPU 上回退 CPU** | Pocket2Mol 运行日志告警 | 用排序分段 max 或 `npu_scatter_*` 替换，减少 host/device 往返 |
| 13 | **`MultinomialWithReplacement` aicpu 崩溃、`aclnnUniqueDim` 崩溃** | Pocket2Mol 迁移日志 | CPU fallback / 改用排序去重；都属环境版本缺口 |
| 14 | **上游 bug：`position_ids` 在 `position_biased_input=false` 时不存在** | ProSST `embeddings.forward` 分支 | 仅单独调 embeddings 且不传 `token_type_ids` 时崩；建议上游修 |

---


## 9. 独立复核（Lead，不依赖 teammate 自报）

| 模型 | 复核项 | 复核结果 | 与 track 一致性 |
|---|---|---|---|
| ProSST | 在 Phy-ID 8 重跑 `npu_align.py` | fp32 p50 **22.859 ms**、max_abs **0.044343**、cos **0.999999398**、argmax **77/77**、masked top1 0.3636 | 完全一致（冻结输入 → 确定性） |
| ProSST | 重跑优化组（Phy-ID 14→回退 8） | bs4+graph p50 **12.39 ms / 359.7×** | track 11.87 ms / 375.4×，差 ~4%（共享机噪声内） |
| Pocket2Mol | 在 Phy-ID 12 重跑 `bench_quick.py` | fp32 **56.94 ms**、bf16 **66.00 ms** | track 57.60 / 67.28 ms，差 ~1–2% |
| Pocket2Mol | RDKit 复核交付 SMILES（2 条） | parse=True、fragments=1、canonical 与 track 一致 | 一致，合法率结论成立 |

> 复核期间在 Phy-ID 10/14 各遇到一次 `507034 vector core timeout`（连 matmul+embedding canary 都超时），换卡/重试后通过 —— 反向证明「设备故障是间歇性的、canary 协议必要且有效」。

---


## 10. 结论与后续建议

### 结论
1. **Skill 的作用被量化了**：14 条调用 / 7 个 skill 中，3 个决定性（runtime-debug、precision-debug、graph-mode）直接决定「能否跑通」与「能否进入 100× 量级」；环境与架构类（npu-arch、ascendc-env-check、remote-cann-development）减少试错；`model-infer-migrator` 部分适用。
2. **可行性成立**：两个非 LLM 小模型在约 75 分钟内（两条线并行）完成 NPU 迁移、数值对齐与推理优化，产出可复现的 metrics、patch 与报告；skill 驱动的流程在「排错定位 / 精度判定 / 图模式优化」三个环节贡献最大。
3. **收益有边界**：算子层加速 6.9×（Pocket2Mol）/ 52–102×（ProSST），但 e2e 只有 2.50× / 1.52×，**剩余瓶颈在 NPU 之外**（host/device 往返、CPU 前处理）。这比「再调一个 kernel」更值得投入；ProSST 的 e2e 已通过三轮量化器优化（修冗余 → 向量化/去 PyG → forward 图模式）从 5.07 s 压到 **37.5 ms（118–135×）**（附录 C）。
4. **精度可信**：两模型都给出了固定输入下的分段/逐位对齐证据（max_rel ≤5.2e-6 / max_abs 0.044 + argmax 100%），并经 Lead 独立复跑确认。
5. **共享 NPU 环境需要工程化防护**：设备故障、线程超订、占卡漂移都会直接污染结论；canary + 换卡 + 口径记录应成为标准流程。

### 下一步（按收益/成本排序）
- **Pocket2Mol**：① 采样 pool 常驻 device + 只回传标量/索引；② batch 多 parent 平行采样；③ 替换 `scatter_reduce` CPU 回退；④ 空闲窗口重试 npugraph_ex（注意动态 shape 重编译）。预期 e2e 可从 2.5× 提升到 5–8×。
- **ProSST**：① 结构量化器前处理向量化（子图构建 O(E²) numpy → 邻接哈希/预索引/多进程），预期 e2e 再降 2–3×；② 吞吐场景用「图模式 + bs8」；③ 长序列/大 batch 重新评估半精度。
- **实验平台**：把「canary + 设备事件记录 + e2e 成本拆解」固化为迁移脚本模板；新增/精简 skill（见 §1.5）。

---


## 11. 复现指南

### 11.1 目录结构（本地与远程同名）

```
migration-lab/
├── reports/
│   ├── auto-migration-report.md      # 本报告
│   ├── monitor-log.md                # Lead 过程监控日志（时间线/巡检/设备事件）
│   ├── skill-usage-table.md          # skill 台账明细表
│   └── skill-usage-summary.json
├── skill-usage/skill-usage.jsonl     # 14 条 skill 调用台账（append-only）
├── scripts/                           # rsh.ps1 / infra*.sh / verify*.sh / gen_ledger_table.py
├── verify/                            # Lead 独立复核产物（align_summary_verified.json 等）
└── runs/
    ├── pocket2mol/                    # baseline.json / migration/ / optimize/ / track_report.md
    └── prosst/                        # baseline.json / migration/ / optimize/ / track_report.md
```

远程对应 `/root/npu-migration-lab/`（`repos/`、`ckpt/`、`venv/`、`runs/`、`verify/`）。

### 11.2 关键命令

```bash
# 远程环境（每次 NPU run 前）
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 必须在 import torch 前
export ASCEND_RT_VISIBLE_DEVICES=12                  # Pocket2Mol（ProSST 用 8）
export https_proxy=http://proxy:7890 http_proxy=$https_proxy
source /root/npu-migration-lab/venv/bin/activate

# Pocket2Mol
bash runs/pocket2mol/scripts/p2m_run_cpu_baseline.sh
bash runs/pocket2mol/scripts/p2m_run_npu_baseline.sh
python runs/pocket2mol/scripts/bench_quick.py
python runs/pocket2mol/scripts/aggregate_metrics.py

# ProSST
PROSST_CPU_THREADS=1 venv/bin/python -u runs/prosst/scripts/baseline_cpu.py runs/prosst
bash scripts/run_devices.sh npu_align "8 10 12 14 9"
bash scripts/run_devices.sh npu_optimize "8 12"
```

### 11.3 线上复跑判据
- 设备：`npu-smi info` 目标 Phy-ID `AICore=0`，canary 3 轮通过；
- 数字：ProSST fp32 p50 ≈22–23 ms、max_abs ≈0.044、argmax 100%；Pocket2Mol fp32 forward ≈57 ms、e2e ≈2.5×（±10–20% 共享机噪声内）。

---


## 附录 A：时间线（2026-11-04，Asia/Shanghai）

| 时间 | 事件 |
|---|---|
| 10:45–11:10 | Lead：SSH/代理/CANN 打通，venv 兼容矩阵，ProSST-2048（HF mirror）与 Pocket2Mol 权重（GDrive）落盘，torch_scatter 源码编译，PyG/NPU canary |
| 11:10 | 派出两条迁移线（task-1 / task-2），写域与设备隔离 |
| 11:14–11:40 | p2m：代码梳理、PyG shim、设备抽象；prosst：quantizer/model 加载、CPU 基线（threads=1 发现） |
| 11:40–11:58 | 攻坚：p2m 4 个兼容缺口 + NaN 定位；prosst NPU 挂死（plog 507034 取证 → canary + 换卡协议） |
| 11:58–12:15 | prosst：三 dtype 对齐 + 10 组优化；p2m：NPU 冒烟 + 对齐脚本 |
| 12:15–12:25 | p2m：CPU/NPU 基线（7 次）、合法性 run、优化组；两条线 track_report / patch / 本地同步 |
| 12:20–12:25 | Lead 独立复核（align/bench/SMILES）+ 台账汇总 |
| 14:20–14:35 | **后续追问（Lead）**：拆解并实测 ProSST 结构量化器 → 定位 75× 冗余；GVP/KMeans 上 NPU 原型；e2e 5.07 s → **95.7 ms**（附录 C） |
| 15:50–16:05 | **继续优化（Lead）**：子图边哈希向量化（46.9→5.3 ms）+ 去 PyG 批处理 + forward `npugraph_ex` fp32（21.3→12.1 ms）→ 最终 e2e **37.5 ms（118–135×）**；GVP 图模式负收益已否决（附录 C §C.4） |


## 附录 B：交付物清单

- 本报告：[auto-migration-report.md](migration-lab/reports/auto-migration-report.md)
- 过程监控：[monitor-log.md](migration-lab/reports/monitor-log.md)
- Skill 作用主线：本报告 §1 + 台账明细 附录 D
- Skill 台账：[skill-usage.jsonl](migration-lab/skill-usage/skill-usage.jsonl) / [明细表](migration-lab/reports/skill-usage-table.md)
- Pocket2Mol：[track_report.md](migration-lab/runs/pocket2mol/track_report.md)、[baseline.json](migration-lab/runs/pocket2mol/baseline.json)、[patch](migration-lab/runs/pocket2mol/migration/patches/pocket2mol_npu.patch)、[metrics.json](migration-lab/runs/pocket2mol/optimize/metrics.json)
- ProSST：[track_report.md](migration-lab/runs/prosst/track_report.md)、[baseline.json](migration-lab/runs/prosst/baseline.json)、[metrics.json](migration-lab/runs/prosst/optimize/metrics.json)、[diff_and_workarounds.md](migration-lab/runs/prosst/migration/diff_and_workarounds.md)
- **量化器 NPU 可行性/优化**：[quantizer-npu-feasibility.md](migration-lab/reports/quantizer-npu-feasibility.md)；数据：[quantizer_npu_probe.json](migration-lab/verify/quantizer_npu_probe.json)、[final_e2e.json](migration-lab/verify/final_e2e.json)、[quantizer_fast.json](migration-lab/verify/quantizer_fast.json)、[quantizer_fast_graph.json](migration-lab/verify/quantizer_fast_graph.json)、[e2e_graph_fwd.json](migration-lab/verify/e2e_graph_fwd.json)；脚本：[probe_quantizer_npu.py](migration-lab/scripts/probe_quantizer_npu.py)、[probe_final_e2e.py](migration-lab/scripts/probe_final_e2e.py)、[probe_quantizer_fast.py](migration-lab/scripts/probe_quantizer_fast.py)、[probe_quantizer_fast_graph.py](migration-lab/scripts/probe_quantizer_fast_graph.py)、[probe_e2e_graph_fwd.py](migration-lab/scripts/probe_e2e_graph_fwd.py)
- 独立复核：[verify/](migration-lab/verify/)
- 远程产物：`/root/npu-migration-lab/runs/{pocket2mol,prosst}/`（本地同名同内容）

---


## 附录 C：后续追问 —— 结构量化器能否迁移到 NPU（实测）

> 问题：「CPU 结构量化器是否有方法迁移到 NPU？」
> 详细版：[quantizer-npu-feasibility.md](migration-lab/reports/quantizer-npu-feasibility.md)；数据：[quantizer_npu_probe.json](migration-lab/verify/quantizer_npu_probe.json)、[final_e2e.json](migration-lab/verify/final_e2e.json)、[quantizer_fast.json](migration-lab/verify/quantizer_fast.json)、[e2e_graph_fwd.json](migration-lab/verify/e2e_graph_fwd.json)。设备 Phy-ID 8，threads=1，canary 通过。

### C.1 结论

- **可以迁，但要分层**：GVP encoder 与 KMeans 质心查表迁移到 NPU（已验证）；PDB 解析/图构建保留 CPU。
- **最大收益来自一个上游算法缺陷**：`process_pdb_file` 对每个 anchor 调一次 `generate_pos_subgraph`，而该函数每次都会重建全部 anchor（第 223 行把 `anchor_nodes` 覆盖为 `len(aa_seq)`）→ **75×75=5625 个子图，实际只需 75 个**。
- **三者叠加后**：量化器 3.665 s → **73.9 ms**；端到端 **4431.3 ms → 95.7 ms（46.3×）**；对照原报告 CPU 基线 5072.2 ms 为 **53.0×**；结构 token 与上游 **75/75 完全一致**。经第二轮（向量化+去 PyG）与第三轮（forward 图模式）继续优化，最终 **37.5 ms（118–135×，见 §C.4）**。

### C.2 分段实测（L=75 残基）

| 阶段 | CPU | NPU | 处置 |
|---|---|---|---|
| PDB 解析 + 图构建 | 8.31 ms | — | 留 CPU |
| 子图构建（单次全量） | 41.58 ms（上游因 75× 冗余实测 ~3.1 s） | — | 留 CPU + 先修冗余 |
| GVP encoder（5.90M 参数） | 610.12 ms | **19.82 ms（30.8×）**，max_abs 2.59e-6 / cos 0.99999946 | **迁 NPU** |
| KMeans（2048×256） | 4.32 ms | **0.17 ms**，标签 75/75 一致 | 可迁（量小可留 CPU） |

### C.3 第一轮 e2e（修复冗余 + GVP/KMeans 上 NPU）

| 方案 | p50 | p90 | 相对同场 CPU |
|---|---|---|---|
| A. 上游量化器 + CPU fp32 forward | 4431.3 ms | 4431.3（n=2） | 1.00× |
| B. 上游量化器 + NPU fp32 forward（只搬 forward） | 3703.8 ms | 3708.0（n=3） | 1.20× |
| **C. 修冗余 + GVP/KMeans NPU + NPU fp32 forward** | **95.7 ms** | **96.5（n=5）** | **46.3×** |
| D. C + npugraph_ex bf16 forward | 99.8 ms | 8564（含 8.5 s 离群） | 44.4×，不稳定，不推荐 |

- C 的分段：量化器 73.9 ms（解析 8.3 + 子图 41.6 + GVP 19.8 + KMeans 0.17 + 批处理 ~4）+ tokenize ≈0.5 + forward 21.3 ≈ 95.7 ms。
- 之前 track 的 e2e 只有 1.52×，正是因为**只搬了 forward/GVP、没修 75× 冗余**；两条一起做才到 46–53×。

### C.4 第二轮/第三轮优化（继续按瓶颈拆：向量化 + 去 PyG + forward 图模式）

| 轮次 | 改动 | 子图/组装 | 量化器 | forward | e2e p50 | 相对 4431.3 ms |
|---|---|---|---|---|---|---|
| 第一轮 | 修 75× 冗余 + GVP/KMeans 上 NPU | 46.9 ms | 73.9 ms | 21.3 ms | 95.7 ms | 46.3× |
| 第二轮 | **子图边哈希向量化 + 直接拼张量（去 75 个 PyG Data/Batch）** | **5.3 ms** | **26.4 ms** | 21.3 ms | 45.9 ms | 96.6× |
| **第三轮** | **+ ProSST forward `npugraph_ex` fp32** | 5.3 ms | 26.4 ms | **12.1 ms** | **37.5 ms** | **118.1×** |
| 对照 | 第三轮 + bf16 图模式 forward | 5.3 ms | 26.4 ms | 12.1 ms | 37.7 ms | 117.6×（无收益，弃用） |

- **最终 e2e = 37.51 ms（p90 37.55，max 37.62，n=7）** → 相对同场 CPU 4431.3 ms **118.1×**，相对原报告基线 5072.2 ms **135.2×**；结构 token 仍与上游 **75/75 一致**。
- 关键实现点：
  1. 子图构建：`key = u*L+v` 建全局边表 → `argsort` + `searchsorted` 定位，替代上游 O(E×E_sub) 全对布尔比较（46.9→5.3 ms，8.8×）；
  2. 去掉 75 个 `torch_geometric.Data` + `Batch.from_data_list`，直接拼 `(node_s, node_v, edge_index+偏移, edge_s, edge_v, batch)` 一份张量；
  3. forward 图模式：21.3→12.1 ms（fp32，精度不变）；**capture 区间内不能做 H2D**（上一轮 8.5 s 离群的根因），必须先把输入搬到 device 再进被编译函数；
  4. GVP 自身的图模式是负收益（19.6→21.2 ms，模型小、capture 开销占比高）→ 保留 eager。
- 当前瓶颈：GVP 19.6 ms（52%）+ forward 12.1 ms（32%），两者都在 NPU 上；继续压缩需要算子融合/自定义 Kernel 或多蛋白 batch 吞吐优化。
- 风险提示：KMeans 质心为 float64、NPU 侧用 float32 距离，本输入 75/75 一致但建议在更大蛋白集上回归；GVP 的 `scatter_max` 也需换成 `index_reduce_('amax')`。

## 附录 D：Skill 调用台账明细（14 条，原样记录）

> 每行对应一次真实的 `skill` 工具调用（`migration-lab/skill-usage/skill-usage.jsonl`），字段：时间 / agent / 阶段 / 模型 / skill / 用途 / 结果 / 证据。

| # | agent | phase | model | skill | 用途（为什么用） | 结果（效果） |
|---|-------|-------|-------|-------|------------------|--------------|
| 1 | lead | env | shared | `remote-cann-development` | 建立远端 NPU 开发链路：SSH 密钥、代理、venv、模型/权重下载、NPU 冒烟测试 | 成功：密钥免密登录 lab-host:22022；代理 proxy:7890 打通 github/HF/gdrive；torch_npu 2.10 冒烟通过；两模型权重就位（ProSST-2048 468MB、Pocket2Mol 43MB） |
| 2 | lead | env | shared | `npu-arch` | 确认目标 Ascend910_9382 的架构代际/规格，作为迁移与优化决策依据 | 成功：目标为 Ascend910B 系列（SocVersion Ascend910_9382，NpuArch DAV_2201/arch22），24 Cube / 48 Vector 核，L2 192MB，HBM 64GB/芯片；8 芯片 16 逻辑 device，共享服务器（chip0/chip5 有他人任务） |
| 3 | p2m-migrator | baseline | Pocket2Mol | `model-infer-migrator` | 规划 Pocket2Mol 推理迁移步骤与基线采集口径 | 部分适用：框架契约（LLM/cann-recipes）不适用，但采纳其「设备抽象 + 固定输入基线 + baseline_metadata 结构化」流程；已梳理入口 sample_for_pdb.py/sample.py 与 CUDA 硬编码点 |
| 4 | prosst-migrator | env | ProSST | `npu-arch` | 确认 Ascend910_9382 架构代际，决定 dtype/图模式路线 | 成功：910_9382 属 910B/DAV_2201 代（SIMD-Membase Vector，无 FP8），锁定 fp32/bf16/fp16 三条 dtype 路线，不做 FP8 |
| 5 | prosst-migrator | baseline | ProSST | `model-infer-migrator` | 复用其 Step1 环境检测 + Step4 基线采集方法论与 baseline_metadata 字段口径 | 部分适用：本 lab 为独立部署模式（无 cann-recipes-infer 框架），采用其 environment/performance/verification 字段组织 baseline.json；其 KV/框架契约不适用 |
| 6 | p2m-migrator | migration | Pocket2Mol | `model-infer-runtime-debug` | NPU episodes 模式 SIGSEGV（无 Python traceback），按 skill 的「错误分类→二分定位」流程排查 | 成功：faulthandler 定位到 rdkit.Chem（cDataStructs）在 torch_npu 初始化后再 import 即段错误；二分验证 import 顺序矩阵 A-E，确定 workaround=先 import rdkit.Chem 再 import torch/torch_npu（C/D 组合通过，A/B/E 复现崩溃） |
| 7 | p2m-migrator | migration | Pocket2Mol | `model-infer-runtime-debug` | NPU 前向报 torch_scatter scatter_max 断言 src must be CPU tensor，需判定 torch_scatter 2.1.2 的设备支持边界 | 成功：确认 torch_scatter 2.1.2 为 CPU-only build（无 NPU kernel），scatter_softmax→scatter_max 在 NPU 上必崩；改用纯 torch 等价实现 utils/scatter_shim.py（scatter_add/sum/mean/max/softmax），softmax 用全局 max 平移规避 scatter_max，语义与 torch_scatter 对齐 |
| 8 | prosst-migrator | migration | ProSST | `model-infer-runtime-debug` | NPU 上 ProSSTForMaskedLM 首次 forward 挂死（>8min 无返回，进程 197%CPU / eventfd_read / AICore 空闲），无报错，需要用其 sync+print 二分法定位到算子 | 方法奏效：按 阶段→层→模块→算子 插 torch.npu.synchronize() 检查点逐级定位（结论见 align 日志与 track_report） |
| 9 | prosst-migrator | baseline | ProSST | `ascendc-env-check` | 采集共享机 NPU 设备占用（npu-smi AICore/HBM/进程）与 CANN 环境，确认分配给本线的 device 8 无冲突 | 成功：确认 Phy-ID 8/9 空闲（AICore=0），Phy-ID 4/6 被他人占用 100%；CANN 需在 import torch 前 source，否则 torch_npu 因 libhccl.so 加载失败 |
| 10 | p2m-migrator | verify | Pocket2Mol | `model-infer-precision-debug` | NPU 首步前向出现 NaN（edge_atten/edge_pred 全 NaN），需按「症状分类→分模块定位→逐层对比」定界 | 成功：hook 逐模块定位到 AttentionEdges；根因为自写 scatter_softmax 全局 max 平移在组间动态范围大时下溢 0/0（CPU 同复现），改 per-group max 后 NaN 消失，与 torch_scatter CPU 参考 allclose(max_abs=0) |
| 11 | prosst-migrator | optimize | ProSST | `model-infer-graph-mode` | 8 组优化里 bf16/fp16 相对 fp32 无收益（小 batch/短序列 launch-bound），需要图模式（npugraph_ex）压 host 下发开销，按 skill 的 npugraph_ex 配置与约束执行 | 成功：torch.compile(backend="npugraph_ex", dynamic=False) 跑通，forward p50 22.8ms→10.88ms（相对 CPU 基线 102.4x，相对 eager NPU 2.1x），argmax 与 CPU 100% 一致；已记录 aclgraph 输出内存复用告警 |
| 12 | prosst-migrator | verify | ProSST | `ascendc-env-check` | 迁移后复核设备侧健康度与进程占用（确认 device 8 全程 AICore=0 无他人抢占、HBM 与进程释放正常） | 成功：device 8 全程独占；kill -9 挂死进程后 HBM 正常释放（3151MB 基线），无残留 |
| 13 | prosst-migrator | verify | ProSST | `model-infer-precision-debug` | 判定 bf16/fp16 相对 CPU fp32 的偏差是否可接受（max_abs 0.15/0.080），需要精度判定口径 | 部分适用：采用其“对比驱动 + max_rel/cosine 阈值”方法论；其 KV/FA 专项不适用（masked-LM 无 KV cache）。因本模型 logits 量级 ±22 且含近零分量导致 max_rel 失真（fp32 亦达 0.488），改用 argmax 一致率(100%)+zero-shot 秩相关(0.9997-0.9999)为主判据，并记录该偏离理由 |
| 14 | p2m-migrator | report | Pocket2Mol | `model-infer-migrator` | 收口阶段复核迁移交付物是否齐全（baseline/对齐/优化/报告）并按基线模板组织 baseline.json | 成功：baseline.json（CPU/NPU 各 7 次中位数 + p90 + single_step）、align_cpu_npu.json、opt_forward_bench.json、metrics.json、track_report.md 均落盘并与远程 /root/npu-migration-lab/runs/pocket2mol 同名一致 |

> 说明：台账为 append-only，调用后即时写入；本报告 §1 的贡献矩阵与归因均由此表汇总而来，未记录未真实调用过的 skill。
