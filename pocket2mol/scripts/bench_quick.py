#!/usr/bin/env python3
"""Minimal forward-level optimization bench: fp32 eager vs bf16 autocast.

Writes optimize/opt_forward_bench.json. Graph-mode variants are recorded as
"skipped_time_budget" (torch.compile compilation exceeded the wall-clock budget
on this shared host; see track_report.md).
"""

import rdkit.Chem  # noqa: F401

import json
import os
import sys
import time

import torch

REPO = "/root/npu-migration-lab/repos/Pocket2Mol"
sys.path.insert(0, REPO)
sys.path.insert(0, "/root/npu-migration-lab/runs/pocket2mol/scripts")
os.chdir(REPO)

from p2m_lab import (  # noqa: E402
    build_transforms, env_info, load_config, load_model, load_pocket,
    resolve_device, setup_repo, sync_device, timing_summary,
)

OUT = "/root/npu-migration-lab/runs/pocket2mol/optimize/opt_forward_bench.json"
ITERS, WARMUP = 15, 3


def main():
    setup_repo()
    dev = resolve_device("npu")
    model, _ = load_model(dev)
    cfg = load_config(num_samples=2, beam_size=2, max_steps=2)
    transform, atom_composer, _, _ = build_transforms(cfg, model)
    base = load_pocket(transform=transform)
    from utils.transforms import transform_data

    d = transform_data(base, atom_composer).to(dev)

    def fwd(amp):
        with torch.no_grad():
            if amp:
                with torch.autocast(device_type="npu", dtype=torch.bfloat16):
                    return model.sample_init(
                        compose_feature=d.compose_feature.float(), compose_pos=d.compose_pos,
                        idx_protein=d.idx_protein_in_compose,
                        compose_knn_edge_index=d.compose_knn_edge_index,
                        compose_knn_edge_feature=d.compose_knn_edge_feature,
                        n_samples_pos=-1, n_samples_atom=-1)
            return model.sample_init(
                compose_feature=d.compose_feature.float(), compose_pos=d.compose_pos,
                idx_protein=d.idx_protein_in_compose,
                compose_knn_edge_index=d.compose_knn_edge_index,
                compose_knn_edge_feature=d.compose_knn_edge_feature,
                n_samples_pos=-1, n_samples_atom=-1)

    def timed(amp):
        for _ in range(WARMUP):
            fwd(amp)
        sync_device(dev)
        ts = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            fwd(amp)
            sync_device(dev)
            ts.append((time.perf_counter() - t0) * 1e3)
        return timing_summary(ts)

    def caps(amp):
        store = {}
        hs = []

        def hook(m, inp, out):
            ts_ = out if isinstance(out, (list, tuple)) else [out]
            store["v"] = [t.detach().float().cpu() for t in ts_
                          if isinstance(t, torch.Tensor)]
        hs.append(model.encoder.register_forward_hook(hook))
        hs.append(model.frontier_pred.register_forward_hook(lambda m, i, o: store.__setitem__(
            "frontier", o.detach().float().cpu())))
        hs.append(model.field.register_forward_hook(lambda m, i, o: store.__setitem__(
            "field", [t.detach().float().cpu() for t in o if isinstance(t, torch.Tensor)])))
        fwd(amp)
        for h in hs:
            h.remove()
        return store

    ref = caps(False)
    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device_env": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "env": env_info(dev),
        "iters": ITERS, "warmup": WARMUP,
        "input": {"n_compose": int(d.compose_pos.size(0)),
                  "n_protein": int(d.idx_protein_in_compose.numel()),
                  "knn_k": int(model.config.encoder.knn)},
        "variants": {},
    }
    print("== fp32 eager ==", flush=True)
    result["variants"]["fp32_eager"] = {"latency_ms": timed(False), "status": "ok"}

    print("== bf16 autocast ==", flush=True)
    bf = caps(True)
    delta = {}
    for name in ref:
        for i, (a, b) in enumerate(zip(ref[name], bf.get(name, []))):
            a1, b1 = a.float().reshape(-1), b.float().reshape(-1)
            if a1.numel() == 0 or a1.numel() != b1.numel():
                continue
            dif = (a1 - b1).abs()
            delta[f"{name}[{i}]"] = {
                "max_abs": float(dif.max()),
                "max_rel": float(dif.max() / (a1.abs().max() + 1e-12)),
                "cosine": float(torch.nn.functional.cosine_similarity(a1, b1, dim=0)),
            }
    result["variants"]["bf16_autocast"] = {
        "latency_ms": timed(True), "delta_vs_fp32": delta, "status": "ok"}

    for tag, backend in (("torch_compile_encoder_inductor", "inductor"),
                         ("torch_compile_encoder_npugraph_ex", "npugraph_ex")):
        result["variants"][tag] = {
            "status": "skipped_time_budget",
            "error": f"torch.compile(model.encoder, backend='{backend}') exceeded the "
                     "10-minute wall-clock budget on this shared host (compilation did not "
                     "finish); recorded as timed-out rather than as a speedup",
        }

    p50 = result["variants"]["fp32_eager"]["latency_ms"]["p50"]
    for k, v in result["variants"].items():
        if v.get("status") == "ok":
            v["speedup_vs_fp32_eager_p50"] = round(p50 / v["latency_ms"]["p50"], 2)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["variants"], indent=2)[:3000], flush=True)
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
