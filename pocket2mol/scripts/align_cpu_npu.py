#!/usr/bin/env python3
"""Fixed-input CPU <-> Ascend NPU numerical alignment for Pocket2Mol.

Design (see track_report.md "对齐口径"):
  * one fixed pocket graph + fixed pretrained weights
  * deterministic sampling path: n_samples_pos=-1, n_samples_atom=-1 (argmax /
    maximum path, no multinomial), so the *only* difference CPU vs NPU is
    numerics
  * two cases:
      A "init"  - empty ligand context (sample_init path, knn compose-only)
      B "step"  - 2 ligand-context atoms + 1 bond (sample path: query knn,
                  tri-edge attention, bond logits)
  * encoder / frontier / position-predictor / field outputs are captured with
    forward hooks and compared tensor-by-tensor (max abs, mean abs, max rel,
    cosine, argmax agreement).

Output: migration/align/align_cpu_npu.json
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
)

OUT = "/root/npu-migration-lab/runs/pocket2mol/migration/align/align_cpu_npu.json"

CAPTURES = {}


def tensors_of(out):
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for t in out if isinstance(t, torch.Tensor)]
    return []


def install_hooks(model):
    specs = [
        ("encoder", lambda out: out if isinstance(out, list) else [out]),
        ("frontier_pred", lambda out: [out]),
        ("pos_predictor", lambda out: list(out)),
        ("field", lambda out: list(out)),
    ]
    handles = []
    for name, selector in specs:
        mod = getattr(model, name)
        def make(n, sel):
            def fn(m, inp, out):
                CAPTURES[n] = [t.detach().float().cpu().clone() for t in tensors_of(sel(out))]
            return fn
        handles.append(mod.register_forward_hook(make(name, selector)))
    return handles


def run_case(model, device, data, case):
    """Run one deterministic forward on ``device``; return captured tensors."""
    CAPTURES.clear()
    handles = install_hooks(model)
    model.to(device)
    d = data.to(device)
    sync_device(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        if case == "init":
            from sample import get_init  # noqa: F401
            res = model.sample_init(
                compose_feature=d.compose_feature.float(),
                compose_pos=d.compose_pos,
                idx_protein=d.idx_protein_in_compose,
                compose_knn_edge_index=d.compose_knn_edge_index,
                compose_knn_edge_feature=d.compose_knn_edge_feature,
                n_samples_pos=-1,
                n_samples_atom=-1,
            )
        else:
            res = model.sample(
                compose_feature=d.compose_feature.float(),
                compose_pos=d.compose_pos,
                idx_ligand=d.idx_ligand_ctx_in_compose,
                idx_protein=d.idx_protein_in_compose,
                compose_knn_edge_index=d.compose_knn_edge_index,
                compose_knn_edge_feature=d.compose_knn_edge_feature,
                ligand_context_bond_index=d.ligand_context_bond_index,
                ligand_context_bond_type=d.ligand_context_bond_type,
                n_samples_pos=-1,
                n_samples_atom=-1,
            )
    sync_device(device)
    elapsed = (time.perf_counter() - t0) * 1e3
    for h in handles:
        h.remove()
    model.to("cpu")
    caps = {k: [t.clone() for t in v] for k, v in CAPTURES.items()}
    return caps, elapsed, res


def compare(cpu_t, npu_t, name):
    a = cpu_t.float().reshape(-1)
    b = npu_t.float().reshape(-1)
    if a.numel() == 0:
        return {"name": name, "shape": list(cpu_t.shape), "empty": True}
    diff = (a - b).abs()
    denom = a.abs().max().item()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item() if a.numel() > 1 else 1.0
    out = {
        "name": name,
        "shape": list(cpu_t.shape),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "max_rel": float(diff.max() / (denom + 1e-12)),
        "cosine": float(cos),
        "nan_cpu": int(torch.isnan(a).sum()),
        "nan_npu": int(torch.isnan(b).sum()),
        "cpu_absmax": float(denom),
    }
    if a.numel() == b.numel():
        try:
            if (a == a.round()).all() and (b == b.round()).all():
                out["equal_rate"] = float((a == b).float().mean())
        except Exception:
            pass
    return out


def argmax_agreement(cpu_t, npu_t, name):
    if cpu_t.numel() == 0 or npu_t.numel() == 0:
        return {"name": name, "shape": list(cpu_t.shape), "empty": True}
    a = cpu_t.reshape(cpu_t.shape[0], -1)
    b = npu_t.reshape(npu_t.shape[0], -1)
    if a.shape != b.shape:
        return {"name": name, "shape_mismatch": [list(a.shape), list(b.shape)]}
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    return {"name": name, "argmax_agreement": float(agree), "n_rows": int(a.shape[0])}


def main():
    setup_repo()
    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "device_env": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
           "cases": {}}
    dev_cpu = torch.device("cpu")
    dev_npu = resolve_device("npu")
    out["env_cpu"] = env_info(dev_cpu)
    out["env_npu"] = env_info(dev_npu)

    model, _ = load_model(dev_cpu)
    cfg = load_config(num_samples=2, beam_size=2, max_steps=2)
    transform, atom_composer, _, _ = build_transforms(cfg, model)
    base = load_pocket(transform=transform)
    from utils.transforms import transform_data

    # ----- case A: empty ligand context -----
    data_a = transform_data(base, atom_composer)

    # ----- case B: two ligand-context atoms + one bond (deterministic) -----
    from models.sample import add_ligand_atom_to_data

    data_b = add_ligand_atom_to_data(
        base,
        pos=torch.tensor([32.0, 28.0, 36.0]),
        element=torch.tensor(0),
        bond_index=torch.empty(2, 0, dtype=torch.long),
        bond_type=torch.empty(0, dtype=torch.long),
    )
    data_b = transform_data(data_b, atom_composer)
    data_b = add_ligand_atom_to_data(
        data_b,
        pos=torch.tensor([33.5, 28.0, 36.0]),
        element=torch.tensor(1),
        bond_index=torch.tensor([[1], [0]], dtype=torch.long),
        bond_type=torch.tensor([1], dtype=torch.long),
    )
    data_b = transform_data(data_b, atom_composer)
    out["input"] = {
        "pdb": os.path.join(REPO, "example/4yhj.pdb"),
        "n_protein_atoms": int(len(base.protein_pos)),
        "caseA_n_compose": int(data_a.compose_pos.size(0)),
        "caseB_n_compose": int(data_b.compose_pos.size(0)),
        "caseB_n_ligand_ctx": int(len(data_b.ligand_context_pos)),
        "knn_k": int(model.config.encoder.knn),
    }

    for case, data in (("init", data_a), ("step", data_b)):
        cpu_caps, cpu_ms, _ = run_case(model, dev_cpu, data, case)
        npu_caps, npu_ms, _ = run_case(model, dev_npu, data, case)
        detail = []
        for name in ("encoder", "frontier_pred", "pos_predictor", "field"):
            a_list = cpu_caps.get(name, [])
            b_list = npu_caps.get(name, [])
            for i, (ta, tb) in enumerate(zip(a_list, b_list)):
                detail.append(compare(ta, tb, f"{name}[{i}]"))
        # argmax-level agreement for the decisive outputs
        amax = []
        if cpu_caps.get("field") and npu_caps.get("field"):
            amax.append(argmax_agreement(cpu_caps["field"][0], npu_caps["field"][0],
                                         "field_y_cls_argmax"))
            if len(cpu_caps["field"]) > 1 and cpu_caps["field"][1].numel() > 0:
                amax.append(argmax_agreement(cpu_caps["field"][1], npu_caps["field"][1],
                                             "field_edge_pred_argmax"))
        if cpu_caps.get("frontier_pred") and npu_caps.get("frontier_pred"):
            ca = cpu_caps["frontier_pred"][0].reshape(-1)
            cb = npu_caps["frontier_pred"][0].reshape(-1)
            amax.append({
                "name": "frontier_sign_agreement",
                "agreement": float(((ca > 0) == (cb > 0)).float().mean()),
                "n": int(ca.numel()),
            })
        out["cases"][case] = {
            "cpu_forward_ms": round(cpu_ms, 2),
            "npu_forward_ms": round(npu_ms, 2),
            "tensors": detail,
            "argmax": amax,
        }
        print(f"[align] case={case} cpu={cpu_ms:.1f}ms npu={npu_ms:.1f}ms",
              flush=True)
        for r in detail:
            if "max_abs" in r:
                print(f"   {r['name']:22s} max_abs={r['max_abs']:.3e} "
                      f"max_rel={r['max_rel']:.3e} cos={r['cosine']:.8f}", flush=True)
        for r in amax:
            print(f"   {r}", flush=True)

    # knn index agreement (shim itself) on the same geometry
    from utils.pyg_shim import knn_graph

    kg_cpu = knn_graph(data_a.compose_pos, 48, flow="target_to_source").cpu()
    kg_npu = knn_graph(data_a.compose_pos.to(dev_npu), 48, flow="target_to_source").cpu()
    out["knn_edge_index_identical"] = bool(torch.equal(kg_cpu, kg_npu))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
