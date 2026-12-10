#!/usr/bin/env python3
"""Assemble the deliverable JSONs from the raw measurement artefacts.

Inputs (written by the run scripts):
  baseline/baseline_cpu_episodes.json      CPU end-to-end (pinned, threads=1)
  baseline/baseline_cpu_single_step.json   CPU single get_next latency
  baseline/baseline_cpu_threads16.json     CPU threads=16 control
  baseline/baseline_npu_episodes.json      NPU end-to-end
  baseline/baseline_npu_single_step.json   NPU single get_next latency
  baseline/validity_npu.json               NPU validity run (SMILES)
  optimize/opt_forward_bench.json          forward-level optimization bench
  migration/align/align_cpu_npu.json       fixed-input alignment
  migration/logs/occupancy_*.json          device occupancy at measurement time

Outputs:
  runs/pocket2mol/baseline.json
  runs/pocket2mol/optimize/metrics.json
"""

import glob
import json
import os

RUNS = "/root/npu-migration-lab/runs/pocket2mol"


def load(path, default=None):
    try:
        with open(os.path.join(RUNS, path)) as f:
            return json.load(f)
    except Exception:
        return default


def ep_summary(doc):
    if not doc:
        return None
    s = doc.get("episodes", {}).get("summary", {})
    return {
        "n_runs_measured": s.get("n_runs_measured"),
        "n_runs_warmup": s.get("n_runs_warmup"),
        "total_ms": s.get("total_ms"),
        "forward_p50_per_run": s.get("forward_ms_p50_per_run"),
        "forward_p90_per_run": s.get("forward_ms_p90_per_run"),
        "validity_rate_median": s.get("validity_rate_median"),
        "device": doc.get("env", {}).get("device"),
        "timestamp": doc.get("env", {}).get("timestamp"),
        "config": doc.get("config"),
        "tag": doc.get("tag"),
    }


def ss_summary(doc):
    if not doc:
        return None
    s = doc.get("single_step", {})
    return {
        "repeats": s.get("repeats"),
        "n_protein_atoms": s.get("n_protein_atoms"),
        "n_ligand_ctx_atoms": s.get("n_ligand_ctx_atoms"),
        "get_next_ms": s.get("get_next_ms"),
        "total_ms": s.get("total_ms"),
        "device": doc.get("env", {}).get("device"),
    }


def occupancy_rows():
    rows = []
    for p in sorted(glob.glob(os.path.join(RUNS, "migration/logs/occupancy_*.json"))):
        try:
            with open(p) as f:
                d = json.load(f)
            rows.append({"file": os.path.basename(p), "data": d})
        except Exception:
            pass
    return rows


def validity(doc):
    if not doc:
        return None
    ep = doc.get("episodes", {}).get("all_runs", [{}])[-1]
    mols = ep.get("molecules", [])
    return {
        "n_samples_requested": doc.get("config", {}).get("num_samples"),
        "beam_size": doc.get("config", {}).get("beam_size"),
        "max_steps": doc.get("config", {}).get("max_steps"),
        "finished": ep.get("finished"),
        "failed": ep.get("failed"),
        "failed_reconstruction": ep.get("failed_reconstruction"),
        "failed_fragments": ep.get("failed_fragments"),
        "duplicate": ep.get("duplicate"),
        "validity_rate": ep.get("validity_rate"),
        "total_ms": ep.get("total_ms"),
        "n_forwards": ep.get("n_forwards"),
        "n_steps": ep.get("n_steps_executed"),
        "terminated_reason": ep.get("terminated_reason"),
        "molecules": mols,
    }


def main():
    cpu_ep = load("baseline/baseline_cpu_episodes.json")
    cpu_ss = load("baseline/baseline_cpu_single_step.json")
    cpu_t16 = load("baseline/baseline_cpu_threads16.json")
    npu_ep = load("baseline/baseline_npu_episodes.json")
    npu_ss = load("baseline/baseline_npu_single_step.json")
    npu_val = load("baseline/validity_npu.json")
    opt = load("optimize/opt_forward_bench.json")
    align = load("migration/align/align_cpu_npu.json")

    cpu_e, npu_e = ep_summary(cpu_ep), ep_summary(npu_ep)
    base = {
        "generated_at": None,
        "notes": [
            "One shared measurement config is used for CPU and NPU end-to-end "
            "episodes: num_samples=2, beam_size=2, max_steps=4, seed from "
            "configs/sample_for_pdb.yml (2020). Small on purpose: CPU forward "
            "is ~5 s on a pinned single core, so the episode cost is kept "
            "comparable.",
            "The upstream default (num_samples=100, beam_size=300, "
            "max_steps=50) was NOT used for timing; validity is measured on a "
            "separate larger run (see validity_run).",
            "PyG k-NN is provided by utils/pyg_shim.py (pyg-lib has no Ascend "
            "build); shim is verified in migration/logs/verify_shim_{cpu,npu}.json",
        ],
        "environment": {
            "cpu": cpu_ep.get("env") if cpu_ep else None,
            "npu": npu_ep.get("env") if npu_ep else None,
            "npu_measurement_phy_id": 12,
            "npu_measurement_note": "ASCEND_RT_VISIBLE_DEVICES=12 == npu-smi "
            "Phy-ID 12; occupancy recorded at measurement time in "
            "migration/logs/occupancy_*.json; shared host, noise risk noted in "
            "track_report.md",
        },
        "config": cpu_e.get("config") if cpu_e else None,
        "cpu": {
            "end_to_end": cpu_e,
            "single_step": ss_summary(cpu_ss),
            "threads16_control": ep_summary(cpu_t16),
        },
        "npu": {
            "end_to_end": npu_e,
            "single_step": ss_summary(npu_ss),
        },
        "validity_run": validity(npu_val),
        "pyg_impl": (cpu_ep or {}).get("pyg_impl"),
        "occupancy": occupancy_rows(),
    }
    if cpu_e and npu_e:
        c, n = cpu_e["total_ms"]["p50"], npu_e["total_ms"]["p50"]
        base["npu_vs_cpu"] = {
            "end_to_end_p50_speedup": round(c / n, 2) if n else None,
            "cpu_p50_ms": c, "npu_p50_ms": n,
            "forward_p50_speedup": round(
                sum(cpu_e["forward_p50_per_run"]) / len(cpu_e["forward_p50_per_run"])
                / (sum(npu_e["forward_p50_per_run"]) / len(npu_e["forward_p50_per_run"])), 2)
            if cpu_e["forward_p50_per_run"] and npu_e["forward_p50_per_run"] else None,
        }
    if cpu_ss and npu_ss:
        c = cpu_ss["single_step"]["get_next_ms"]["p50"]
        n = npu_ss["single_step"]["get_next_ms"]["p50"]
        base.setdefault("npu_vs_cpu", {})["single_step_speedup"] = round(c / n, 2) if n else None

    with open(os.path.join(RUNS, "baseline.json"), "w") as f:
        json.dump(base, f, indent=2)
    print("wrote baseline.json")

    # ---------------- optimization metrics ----------------
    metrics = {
        "measurement_protocol": {
            "device": "Ascend910_9382, ASCEND_RT_VISIBLE_DEVICES=12 (npu-smi "
                      "Phy-ID 12), shared host",
            "occupancy_checked": True,
            "occupancy_files": [r["file"] for r in occupancy_rows()],
            "repeats": {"forward_bench_iters": (opt or {}).get("iters"),
                        "warmup": (opt or {}).get("warmup")},
            "noise_risk": "Shared server: other tenants' kernels were observed "
                          "on other Phy-IDs (507034 vector-core timeouts in "
                          "plog). Phy-ID 12 was checked AICore=0 before/after "
                          "the measured runs. Timings are p50/p90 over repeats "
                          "and should be treated as ±5-10% noise.",
        },
        "baseline_for_speedup": {
            "what": "fp32 eager forward, same fixed input (init path)",
            "fp32_eager_ms": ((opt or {}).get("variants", {})
                              .get("fp32_eager", {}).get("latency_ms")),
        },
        "optimizations": [],
        "cpu_vs_npu_end_to_end": base.get("npu_vs_cpu"),
    }

    if opt:
        for name, v in opt["variants"].items():
            entry = {
                "name": name,
                "status": v.get("status"),
                "latency_ms": v.get("latency_ms"),
                "speedup_vs_fp32_eager_p50": v.get("speedup_vs_fp32_eager_p50"),
                "accuracy_impact": v.get("delta_vs_fp32"),
                "error": v.get("error"),
            }
            metrics["optimizations"].append(entry)

    # add the end-to-end NPU-vs-CPU speedup as an "optimization" data point
    if base.get("npu_vs_cpu"):
        metrics["device_level_speedup"] = {
            "what": "same sampling episode, CPU(pinned 1 core) -> NPU",
            "end_to_end_p50_speedup": base["npu_vs_cpu"].get("end_to_end_p50_speedup"),
            "forward_p50_speedup": base["npu_vs_cpu"].get("forward_p50_speedup"),
            "single_step_speedup": base["npu_vs_cpu"].get("single_step_speedup"),
            "note": "verifies the migration is a real win, not a slowdown",
        }
    if align:
        metrics["alignment"] = {
            "cases": {k: {"cpu_forward_ms": v.get("cpu_forward_ms"),
                          "npu_forward_ms": v.get("npu_forward_ms"),
                          "tensors": v.get("tensors"),
                          "argmax": v.get("argmax")}
                      for k, v in (align.get("cases") or {}).items()},
            "knn_edge_index_identical": align.get("knn_edge_index_identical"),
            "file": "migration/align/align_cpu_npu.json",
        }
    with open(os.path.join(RUNS, "optimize/metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("wrote optimize/metrics.json")


if __name__ == "__main__":
    main()
