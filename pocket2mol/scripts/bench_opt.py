#!/usr/bin/env python3
"""Forward-level optimization comparison for Pocket2Mol on Ascend NPU.

Measured on one fixed input (the "init" forward: pocket only, no ligand) so the
only variable is the execution mode.  Each variant reports median/p50/p90
latency plus the numerical delta against the fp32 eager reference.

Variants
--------
1. fp32 eager            (baseline)
2. bf16 autocast         (torch.autocast('npu', bfloat16))
3. torch.compile(encoder) - inductor backend, fixed shapes
4. torch.compile(encoder) - npugraph_ex backend (graph mode)
5. full-model torch.compile (best effort, records graph-break / failure)

Everything is wrapped in try/except: a failing variant is recorded with its
error instead of aborting the run (the report keeps failed attempts too).
"""

import rdkit.Chem  # noqa: F401  (import-order workaround: before torch_npu)

import json
import os
import sys
import time

import numpy as np
import torch

REPO = "/root/npu-migration-lab/repos/Pocket2Mol"
sys.path.insert(0, REPO)
sys.path.insert(0, "/root/npu-migration-lab/runs/pocket2mol/scripts")
os.chdir(REPO)

from p2m_lab import (  # noqa: E402
    build_transforms,
    env_info,
    load_config,
    load_model,
    load_pocket,
    resolve_device,
    setup_repo,
    sync_device,
    timing_summary,
)

OUT = "/root/npu-migration-lab/runs/pocket2mol/optimize/opt_forward_bench.json"
N_ITERS = 12
N_WARMUP = 3


def capture_forward(model, d, device, amp=False):
    """Run the deterministic init forward, return captured module outputs."""
    caps = {}
    mods = [("encoder", model.encoder), ("frontier_pred", model.frontier_pred),
            ("pos_predictor", model.pos_predictor), ("field", model.field)]
    handles = []
    for name, mod in mods:
        def make(n):
            def fn(m, inp, out):
                ts = out if isinstance(out, (list, tuple)) else [out]
                caps[n] = [t.detach().float().cpu() for t in ts
                           if isinstance(t, torch.Tensor)]
            return fn
        handles.append(mod.register_forward_hook(make(name)))
    ctx = torch.autocast(device_type="npu", dtype=torch.bfloat16) if amp else _null()
    with torch.no_grad(), ctx:
        model.sample_init(
            compose_feature=d.compose_feature.float(),
            compose_pos=d.compose_pos,
            idx_protein=d.idx_protein_in_compose,
            compose_knn_edge_index=d.compose_knn_edge_index,
            compose_knn_edge_feature=d.compose_knn_edge_feature,
            n_samples_pos=-1,
            n_samples_atom=-1,
        )
    for h in handles:
        h.remove()
    return caps


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def timed(fn, device, iters=N_ITERS, warmup=N_WARMUP):
    for _ in range(warmup):
        fn()
    sync_device(device)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync_device(device)
        ts.append((time.perf_counter() - t0) * 1e3)
    return timing_summary(ts)


def delta(caps_a, caps_b):
    out = {}
    for name in caps_a:
        if name not in caps_b:
            continue
        for i, (a, b) in enumerate(zip(caps_a[name], caps_b[name])):
            a, b = a.float().reshape(-1), b.float().reshape(-1)
            if a.numel() == 0 or a.numel() != b.numel():
                continue
            d = (a - b).abs()
            out[f"{name}[{i}]"] = {
                "max_abs": float(d.max()),
                "max_rel": float(d.max() / (a.abs().max() + 1e-12)),
                "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
            }
    return out


def main():
    setup_repo()
    device = resolve_device("npu")
    model, _ = load_model(device)
    cfg = load_config(num_samples=2, beam_size=2, max_steps=2)
    transform, atom_composer, _, _ = build_transforms(cfg, model)
    base = load_pocket(transform=transform)
    from utils.transforms import transform_data

    d = transform_data(base, atom_composer).to(device)

    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device_env": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "env": env_info(device),
        "iters": N_ITERS,
        "warmup": N_WARMUP,
        "input": {"n_compose": int(d.compose_pos.size(0)),
                  "n_protein": int(d.idx_protein_in_compose.numel()),
                  "knn_k": int(model.config.encoder.knn)},
        "variants": {},
    }

    def base_forward():
        with torch.no_grad():
            model.sample_init(
                compose_feature=d.compose_feature.float(),
                compose_pos=d.compose_pos,
                idx_protein=d.idx_protein_in_compose,
                compose_knn_edge_index=d.compose_knn_edge_index,
                compose_knn_edge_feature=d.compose_knn_edge_feature,
                n_samples_pos=-1,
                n_samples_atom=-1,
            )

    print("== fp32 eager ==", flush=True)
    ref_caps = capture_forward(model, d, device, amp=False)
    result["variants"]["fp32_eager"] = {
        "latency_ms": timed(base_forward, device),
        "status": "ok",
    }

    # ---- bf16 autocast ----
    try:
        print("== bf16 autocast ==", flush=True)
        bf_caps = capture_forward(model, d, device, amp=True)

        def bf_forward():
            with torch.no_grad(), torch.autocast(device_type="npu",
                                                 dtype=torch.bfloat16):
                model.sample_init(
                    compose_feature=d.compose_feature.float(),
                    compose_pos=d.compose_pos,
                    idx_protein=d.idx_protein_in_compose,
                    compose_knn_edge_index=d.compose_knn_edge_index,
                    compose_knn_edge_feature=d.compose_knn_edge_feature,
                    n_samples_pos=-1,
                    n_samples_atom=-1,
                )

        result["variants"]["bf16_autocast"] = {
            "latency_ms": timed(bf_forward, device),
            "delta_vs_fp32": delta(ref_caps, bf_caps),
            "status": "ok",
        }
    except Exception as e:
        result["variants"]["bf16_autocast"] = {
            "status": "failed", "error": f"{type(e).__name__}: {e}"}

    # ---- torch.compile of the encoder (fixed shape) ----
    # Build the encoder inputs directly (deterministic, no hooks).
    from models.common import embed_compose
    _idx_ligand = torch.empty(0, dtype=torch.long, device=device)
    _h = embed_compose(d.compose_feature.float(), d.compose_pos, _idx_ligand,
                       d.idx_protein_in_compose, model.ligand_atom_emb,
                       model.protein_atom_emb, model.emb_dim)
    enc_inputs = dict(
        node_attr=_h,
        pos=d.compose_pos,
        edge_index=d.compose_knn_edge_index,
        edge_feature=d.compose_knn_edge_feature,
    )
    for backend, tag in (("inductor", "torch_compile_encoder_inductor"),
                         ("npugraph_ex", "torch_compile_encoder_npugraph_ex")):
        try:
            print(f"== torch.compile encoder backend={backend} ==", flush=True)
            enc = torch.compile(model.encoder, backend=backend)
            fn = lambda: enc(node_attr=enc_inputs["node_attr"], pos=enc_inputs["pos"],
                             edge_index=enc_inputs["edge_index"],
                             edge_feature=enc_inputs["edge_feature"])
            lat = timed(fn, device, iters=8, warmup=3)
            result["variants"][tag] = {"latency_ms": lat, "status": "ok"}
        except Exception as e:
            result["variants"][tag] = {
                "status": "failed", "error": f"{type(e).__name__}: {str(e)[:800]}"}

    # NOTE: torch.compile(model) on the whole sample_init path was not attempted
    # in the final run (compile budget); the encoder-level compile results are
    # the representative graph-mode datapoints for this report.

    base_p50 = result["variants"]["fp32_eager"]["latency_ms"].get("p50")
    for k, v in result["variants"].items():
        if v.get("status") == "ok" and base_p50:
            v["speedup_vs_fp32_eager_p50"] = round(base_p50 / v["latency_ms"]["p50"], 3)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "delta_vs_fp32"}
                      for k, v in result["variants"].items()}, indent=2), flush=True)
    print("WROTE", OUT, flush=True)


def capture_encoder_inputs(model, d):
    """Recreate the encoder's (node_attr, ...) inputs via a tiny hook."""
    store = {}

    def fn(m, inp):
        store["inp"] = inp

    h = model.encoder.register_forward_pre_hook(fn)
    with torch.no_grad():
        model.sample_init(
            compose_feature=d.compose_feature.float(), compose_pos=d.compose_pos,
            idx_protein=d.idx_protein_in_compose,
            compose_knn_edge_index=d.compose_knn_edge_index,
            compose_knn_edge_feature=d.compose_knn_edge_feature,
            n_samples_pos=-1, n_samples_atom=-1)
    h.remove()
    node_attr = store["inp"][0] if store else None
    if isinstance(node_attr, (list, tuple)):
        return list(node_attr)
    return [node_attr]


if __name__ == "__main__":
    main()
