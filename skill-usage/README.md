# Skill-usage ledger protocol

实验全程记录「用了哪个 skill、为什么用、效果如何」。所有 agent（Lead / 两条迁移线）都往同一个文件追加 JSONL 行：

`migration-lab/skill-usage/skill-usage.jsonl`

每行一个 JSON 对象（UTF-8，单行，不写多行 JSON）：

```json
{"ts":"2026-11-04T11:20:00+08:00","agent":"p2m-migrator","model":"Pocket2Mol","phase":"baseline","skill":"model-infer-migrator","reason":"建立 CPU 基线并规划迁移步骤","outcome":"成功：基线 2.3s/样本","evidence":"runs/pocket2mol/baseline.json"}
```

字段约定：
- `agent`：`lead` / `p2m-migrator` / `prosst-migrator`
- `phase`：`env` / `baseline` / `migration` / `optimize` / `verify` / `report`
- `skill`：DSH skill 名（精确名，如 `model-infer-migrator`、`npu-adapter-reviewer`、`model-infer-profiling`）
- `reason`：为什么在这个节点用它
- `outcome`：实际效果（成功/失败/部分成功 + 关键数字）
- `evidence`：对应产物路径（相对 `migration-lab/` 或远程绝对路径）

约定：
1. **调用 skill 后立刻追加**，不要事后补记。
2. 一次 skill 调用一行；同一个 skill 在不同阶段/不同模型可重复出现。
3. 只记录**真实调用过**的 skill（`skill` 工具加载过），不要虚构。
4. 关键指标另存到 `runs/<model>/metrics_*.json`，ledger 里只放摘要结论。
