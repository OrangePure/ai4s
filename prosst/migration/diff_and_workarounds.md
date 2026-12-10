# ProSST-2048 CPU→Ascend 910 迁移改动（diff & runtime workarounds）

> 结论先行：**仓库源码零改动**。`repos/ProSST` 的 `git status --porcelain` 仅出现运行产生的
> `prosst/structure/__pycache__/`、`prosst/structure/encoder/__pycache__/`（生成的字节码缓存，
> 非源码修改）；HEAD 仍为 `57ecaacc01ea3220c8ec0f81750eaf9b4527d104`。
> 所有适配集中在 **① venv 依赖钉版 ② 运行时 shim ③ 设备/测量卫生** 三个层面。
> 系统 Python 完全未动（`/usr/bin/python3` 的 transformers 仍为 5.14.1，供镜像内 vllm-ascend 使用）。

---

## 0. 汇总表

| # | 类型 | 改动 | 触发症状（真实日志） | 影响面 |
|---|---|---|---|---|
| W1 | venv 钉版 | `biotite==0.39.0`（系统为 1.2.0） | `ImportError: cannot import name 'filter_backbone' from 'biotite.structure'` | 结构量化器 |
| W2 | venv 钉版 | `scikit-learn==1.2.2`（venv 原本缺失） | `2048.joblib` 是 sklearn 聚类模型，`predict()` 需要 sklearn | 结构量化器 |
| W3 | 运行时 shim | `torch.load(..., map_location="cpu", weights_only=False)` | `_pickle.UnpicklingError: Weights only load failed ... Attempting to deserialize object on a CUDA device` | 结构量化器 |
| W4 | 环境顺序 | 必须先 `source ascend-toolkit/set_env.sh` 再 `import torch` | `ImportError: libhccl.so: cannot open shared object file` | 全部 NPU 进程 |
| W5 | 测量口径 | `torch.set_num_threads(1)` | 640 线程默认值在共享机上让 forward 慢 13× | CPU 基线 |
| W6 | 可靠性 | canary 探针 + 换卡协议 + faulthandler watchdog | device 侧 vector core 超时残留污染 | 全部 NPU 运行 |
| W7 | 发现（未触发） | `self.position_ids` 在 `position_biased_input=false` 时不存在 | `AttributeError: 'ProSSTEmbeddings' object has no attribute 'position_ids'` | 仓库潜在 bug |
| W8 | 已知限制 | `npugraph_ex`/aclgraph 输出 tensor 内存复用告警 | acl_graph.py:1470 warning | 图模式精度 |

---

## W1 — biotite 版本（结构量化器直接 ImportError）

`prosst/structure/quantizer.py:17`：

```python
from biotite.structure import filter_backbone, get_chains
```

系统层 biotite 1.2.0 已移除 `filter_backbone`（现仅 `filter_amino_acids` / `filter_peptide_backbone` /
`filter_side_chain` 等）。仓库 `requirements.txt` 钉的是 `biotite==0.39.0`，因此按 venv 钉版修复：

```bash
/root/npu-migration-lab/venv/bin/pip install --proxy http://proxy:7890 \
    "biotite==0.39.0" "scikit-learn==1.2.2"
```

安装日志：`Successfully installed biotite-0.39.0 scikit-learn-1.2.2 threadpoolctl-3.7.0`，
系统 dist-packages 的 1.2.0 未被卸载（venv 的 site-packages 优先级更高）。
`filter_backbone`/`get_chains` 复检为 `True`。

## W2 — scikit-learn 缺失

`PdbQuantizer.cluster_model = static/2048.joblib` 由 `joblib.load` 载入后调用 `.predict()`
（预训练 KMeans 聚类），venv 中无 sklearn → 必须补 `scikit-learn==1.2.2`（与 joblib 模型同版本代际）。

## W3 — torch.load 兼容 shim（torch ≥ 2.6 行为变更）

torch 2.10 中 `torch.load` 默认 `weights_only=True`，而 `static/AE.pt`（GVP 图自编码器权重）
是 CUDA 设备上保存的旧式 pickle，两处都不满足：

```
_pickle.UnpicklingError: Weights only load failed ... Attempting to deserialize object on a CUDA
device but torch.cuda.is_available() is False. ... please use torch.load with map_location=...
```

`quantizer.py:515` 的调用是 `torch.load(self.model_path)`，无 `map_location`/`weights_only`。
为**不改仓库源码**，在加载量化器之前安装运行时 shim（`scripts/baseline_cpu.py`、`npu_optimize.py` 内）：

```python
_orig_load = torch.load
def _compat_load(*a, **kw):
    kw.setdefault("map_location", "cpu")
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)
torch.load = _compat_load
```

等价于把 `quantizer.py:515` 改成 `torch.load(self.model_path, map_location="cpu", weights_only=False)`。
（若后续要提 PR，这是最小上游改动。）

## W4 — CANN 环境必须在 import torch 之前 source

`venv` 用 `include-system-site-packages = true`，torch/torch_npu 均来自系统 dist-packages。
torch 2.10 会自动加载 device backend（`torch_npu`），而 `torch_npu._C` 依赖 CANN 运行时：

```
ImportError: libhccl.so: cannot open shared object file: No such file or directory
RuntimeError: Failed to load the backend extension: torch_npu.
```

→ 所有 NPU 脚本模板统一为：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 必须先
export ASCEND_RT_VISIBLE_DEVICES=<dev>               # 本次用 8
$VENV/bin/python ...
```

另注：`set_env.sh` 内部对未定义变量做追加，若脚本用 `set -u` 会报
`LD_LIBRARY_PATH: unbound variable`，因此远程脚本不加 `set -u`。

## W5 — CPU 线程数（测量有效性，非功能改动）

共享机 640 逻辑核 + loadavg 325–377，torch 默认 `torch.get_num_threads()=640`，
小 op 上线程栅栏开销压垮一切。实测同一 forward：

| torch threads | forward p50 |
|---|---|
| 1 | **1208 ms** |
| 4 | 13232 ms |
| 16 | 13378 ms |
| 64 | 15797 ms |

→ CPU 基线与 NPU 脚本统一 `torch.set_num_threads(1)`。这是**测量口径**改动，不代表 CPU 硬件能力。

## W6 — 设备可靠性协议（本次实验的关键工程改动）

现象：首轮 NPU 脚本在 `ProSSTEmbeddings.forward` 的首个算子上 >420 s 不返回；
进程 197% CPU、`/proc/<pid>/wchan = eventfd_read`、`npu-smi` AICore=0、无任何报错。
kill -9 后**同一 device、同一脚本重跑即通过**（fp32 p50=22.9 ms）。

根因（Lead 从 `/root/ascend/log/debug/plog/` 取证）：本机大量无关进程报
`ErrCode=507034 [vector core timeout]` / `507035 [vector core exception]`，
vector core 超时后残留的 device context 会污染后续 run。

落地协议（`scripts/run_devices.sh` + 每个 NPU 脚本内置 canary）：

1. 正式 run 前 3 轮 canary：`matmul + nn.Embedding + synchronize`；
   canary 失败 → 脚本 `SystemExit(2)`，外层自动换下一个空闲 Phy-ID。
2. 候选卡列表 `8 10 12 14 9`，每卡独立日志 `logs/<script>_dev<dev>.log`。
3. `faulthandler.dump_traceback_later(90, repeat=True)`：任一 op 卡住 90 s 自动打印 Python 栈，
   直接给出卡住的算子位置（不用猜）。
4. 单卡连续重试无意义 → 失败即换卡；事件写 `logs/device_events.log`。

## W7 — 仓库潜在 bug（本次绕开，未改源码）

`modeling_prosst.py:860-863`：

```python
if token_type_ids is None:
    token_type_ids = torch.zeros(input_shape, dtype=torch.long,
                                 device=self.position_ids.device)   # ← 该属性可能不存在
```

`position_ids` 只有当 `position_biased_input=True` 时才注册为 buffer，而 ProSST-2048 的
`config.json` 是 `"position_biased_input": false`，因此**直接调用 `model.prosst.embeddings(...)`
且不传 `token_type_ids` 必崩**（实测 `AttributeError`）。
CPU 基线之所以正常：`ProSSTModel.forward:1023` 已先构造好 `token_type_ids` 再传入。
→ 调用方必须经 `ProSSTModel/ProSSTForMaskedLM.forward` 进入，不要单独调 embeddings。

## W8 — npugraph_ex / aclgraph 精度注意事项

启用 `torch.compile(..., backend="npugraph_ex")` 时 torch_npu 告警：

> Because acl graph fixes memory addresses, acl graphs do not have a great way of handling live
> tensors from a previous invocation. The retained memory of acl graph output tensors will be
> overwritten by subsequent executions, which may cause precision issues.

→ 图模式输出 logits 若要与参考逐次比对，必须在下次 replay 前 `clone()`/落盘，
本次实现已即时 `.float().cpu().numpy()` 拷贝，故对齐结论不受影响。

---

## 附：NPU 直调脚本

- `scripts/npu_align.py`（本目录 `npu_direct_infer.py`）：canary → 载入冻结输入 → `model.to("npu")`
  → fp32/bf16/fp16 warmup3+reps10 → logits 回 CPU → 与 CPU fp32 参考逐项对齐 → 写
  `migration/align_<dtype>.json` + `align_summary.json`。
- `scripts/npu_optimize.py`：8 组 forward 优化 + 2 组 e2e 优化 → `optimize/metrics.json`。
