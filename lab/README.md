# lab — 实验台构造与设备卫生

两个模型的脚本默认运行在如下实验台布局（脚本顶部 `LAB = "/root/npu-migration-lab"`）：

```
/root/npu-migration-lab/
├── venv/                  # python venv（include-system-site-packages = true）
├── repos/
│   ├── Pocket2Mol/        # @ 836a0c4 + patches/pocket2mol_npu.patch
│   └── ProSST/            # @ 57ecaac（零改动）
├── ckpt/
│   ├── ...                # Pocket2Mol pretrained.pt（路径写入 configs/*.yml）
│   └── prosst2048/        # HF AI4Protein/ProSST-2048 快照
├── runs/
│   ├── pocket2mol/        # 本仓库 pocket2mol/results 的来源
│   └── prosst/            # 本仓库 prosst/results 的来源
└── logs/
```

## 脚本

| 脚本 | 用途 |
|---|---|
| `setup_lab.sh` | 建目录 + clone 两个上游仓库（**含实验环境的代理设置，按需删除**） |
| `check_devices.sh` | `npu-smi` 解析：列出 AICore/HBM 占用，挑空闲 Phy-ID |
| `status_check.sh` | 一次性环境自检：CANN、torch/torch_npu、设备可见性 |
| `run_devices.sh` | **canary 门控的设备轮换**：失败自动换下一张卡，永不原地重试 |
| `diag_plog.sh` | 抓取 `/root/ascend/log/debug/plog/` 中 507034/507035 等故障证据 |

## 设备卫生协议（共享机必需）

1. 正式测量前 3 轮 canary：`matmul + embedding + synchronize`；
2. canary 失败 → 换下一个空闲 Phy-ID（`ASCEND_RT_VISIBLE_DEVICES` 与 `npu-smi` Phy-ID 1:1）；
3. 单卡连续重试无意义：`507034 vector core timeout` / `507035 vector core exception`
   会把 device context 留在脏状态，表现为「任意算子挂死、无报错、AICore=0、eventfd 等待」；
4. 所有正式数字前后记录 `npu-smi` 占用；测量时刻、loadavg、线程数写进结果 JSON。

> 本目录脚本按实验时的路径/代理/设备号编写，公开复用前请按自己的环境调整。
