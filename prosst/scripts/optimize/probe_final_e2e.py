#!/usr/bin/env python3
"""Final end-to-end measurement for the ProSST quantizer question.

Variants (all include quantize + tokenize + forward + sync):
  A e2e_cpu_upstream     upstream quantizer (75x redundant) + CPU fp32 forward
  B e2e_npu_quantcpu     upstream quantizer (unchanged) + NPU fp32 forward
  C e2e_npu_fixed        fixed single-pass quantizer + GVP/KMeans NPU + NPU fp32 forward
  D e2e_npu_fixed_graph  fixed quantizer + GVP/KMeans NPU + npugraph_ex bf16 forward
Writes /root/npu-migration-lab/verify/final_e2e.json
"""
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

torch.set_num_threads(1)
REPO = "/root/npu-migration-lab/repos/ProSST"
PDB = os.path.join(REPO, "example_data/p1.pdb")
CKPT = "/root/npu-migration-lab/ckpt/prosst2048"
RUN = "/root/npu-migration-lab/runs/prosst"
OUT = "/root/npu-migration-lab/verify/final_e2e.json"
sys.path.insert(0, REPO)


def log(m):
    print(f"[e2e] {m}", flush=True)


def pcts(ts):
    ts = sorted(ts)
    return {"n": len(ts), "p50_ms": round(ts[len(ts) // 2], 2),
            "p90_ms": round(ts[min(len(ts) - 1, int(round(0.9 * (len(ts) - 1))))], 2),
            "min_ms": round(ts[0], 2), "max_ms": round(ts[-1], 2),
            "all_ms": [round(x, 1) for x in ts]}


def main():
    res = {"device": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), "torch": torch.__version__}
    import torch_npu  # noqa: F401
    dev = torch.device("npu:0")
    res["npu_name"] = torch.npu.get_device_name(0)
    a = torch.randn(256, 256).npu()
    float((a @ a).sum())
    torch.npu.synchronize()
    res["canary"] = True

    _orig_load = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("map_location", "cpu")
        kwargs["weights_only"] = False
        return _orig_load(*args, **kwargs)

    torch.load = _load

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from prosst.structure.quantizer import (
        PdbQuantizer, generate_graph, generate_pos_subgraph, convert_graph, extract_seq_from_pdb,
    )
    from torch_geometric.data import Batch
    import joblib

    tok = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(CKPT, trust_remote_code=True).eval()
    res["model_params"] = sum(p.numel() for p in model.parameters())
    q = PdbQuantizer(structure_vocab_size=2048)
    km = joblib.load(q.cluster_models[0])
    centers_npu = torch.tensor(np.asarray(km.cluster_centers_), dtype=torch.float32, device=dev)

    data = np.load(f"{RUN}/inputs.npz")
    masked_pos = data["masked_pos"].tolist()
    seq = extract_seq_from_pdb(PDB)
    tk = tok([seq], return_tensors="pt")
    am = tk["attention_mask"]

    # scatter shims for the GVP module (torch_scatter build here is CPU-only)
    import prosst.structure.quantizer as PQ
    import prosst.structure.encoder.gvp as EG
    import prosst.structure.encoder.layer as EL

    def scatter_mean_shim(src, index, dim=0, dim_size=None, out=None):
        dim_size = int(index.max()) + 1 if dim_size is None else dim_size
        o = torch.zeros([dim_size] + list(src.shape[1:]), dtype=src.dtype, device=src.device)
        o.index_add_(0, index, src)
        cnt = torch.zeros(dim_size, dtype=src.dtype, device=src.device)
        cnt.index_add_(0, index, torch.ones(index.shape[0], dtype=src.dtype, device=src.device))
        return o / cnt.clamp(min=1).view([dim_size] + [1] * (src.dim() - 1))

    def scatter_add_shim(src, index, dim=0, dim_size=None, out=None):
        dim_size = int(index.max()) + 1 if dim_size is None else dim_size
        o = torch.zeros([dim_size] + list(src.shape[1:]), dtype=src.dtype, device=src.device)
        o.index_add_(0, index, src)
        return o

    def scatter_max_shim(src, index, dim=0, dim_size=None, out=None):
        dim_size = int(index.max()) + 1 if dim_size is None else dim_size
        o = torch.full([dim_size] + list(src.shape[1:]), float("-inf"), dtype=src.dtype, device=src.device)
        o.index_reduce_(0, index, src, "amax", include_self=True)
        return o, torch.zeros([dim_size] + list(src.shape[1:]), dtype=torch.long, device=src.device)

    for mod in (PQ, EG, EL):
        for name, fn in (("scatter_mean", scatter_mean_shim), ("scatter_add", scatter_add_shim),
                         ("scatter_max", scatter_max_shim)):
            if hasattr(mod, name):
                setattr(mod, name, fn)

    # ---------- upstream CPU reference labels (GVP model still on CPU here) ----------
    ref_ss = q(PDB, return_residue_seq=False)

    def tokens_from_ss(ss):
        i_d = tk["input_ids"].clone()
        i_d[0, masked_pos] = 24
        s_d = torch.tensor([[1, *[int(x) + 3 for x in ss], 2]], dtype=torch.long)
        return i_d, s_d

    def run_e2e(fn_quant, m, dev_mode, n_warm=1, reps=3):
        for _ in range(n_warm):
            fn_quant()
        if dev_mode == "npu":
            torch.npu.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            ss = fn_quant()
            i_d, s_d = tokens_from_ss(ss)
            with torch.no_grad():
                if dev_mode == "cpu":
                    out = model(i_d, attention_mask=am, ss_input_ids=s_d)
                else:
                    out = m(i_d.to(dev), attention_mask=am.to(dev), ss_input_ids=s_d.to(dev))
                _ = out.logits.float().cpu().numpy()
            if dev_mode == "npu":
                torch.npu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return pcts(ts)

    sets = []

    # A: CPU upstream (quantizer model still on CPU)
    rec = {"id": "e2e_cpu_upstream", "config": "upstream quantizer CPU + tokenize + CPU fp32 forward"}
    try:
        rec["latency"] = run_e2e(lambda: q(PDB, return_residue_seq=False), None, "cpu", n_warm=1, reps=2)
        rec["status"] = "ok"
    except Exception as e:
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
    sets.append(rec)
    log(f"A {rec.get('status')} {rec.get('latency', {}).get('p50_ms')} ms")

    # B: upstream quantizer CPU + NPU forward
    model_npu = model.to(dev)
    rec = {"id": "e2e_npu_quantcpu", "config": "upstream quantizer CPU (75x redundant) + NPU fp32 forward"}
    try:
        rec["latency"] = run_e2e(lambda: q(PDB, return_residue_seq=False), model_npu, "npu", n_warm=1, reps=3)
        rec["status"] = "ok"
    except Exception as e:
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
    sets.append(rec)
    log(f"B {rec.get('status')} {rec.get('latency', {}).get('p50_ms')} ms")

    # ---------- move GVP encoder to NPU, fixed single-pass quantizer ----------
    model_gvp_npu = q.model.to(dev).eval()

    def quant_fixed_npu():
        g = generate_graph(PDB, q.max_distance)
        sub = generate_pos_subgraph(g, q.subgraph_depth, q.subgraph_interval, q.max_distance, pure_subgraph=True)
        graphs = [convert_graph(sub[i]) for i in sorted(sub)]
        b = Batch.from_data_list(graphs).to(dev)
        with torch.no_grad():
            h_V = (b.node_s, b.node_v)
            h_E = (b.edge_s, b.edge_v)
            ne = model_gvp_npu.get_embedding(h_V, b.edge_index, h_E)
            eb = scatter_mean_shim(ne, b.batch, dim=0)
            en = torch.nn.functional.normalize(eb, p=2, dim=1)
            c2 = (centers_npu * centers_npu).sum(dim=1).unsqueeze(0)
            d2 = (en * en).sum(dim=1, keepdim=True) - 2 * en @ centers_npu.t() + c2
            return torch.argmin(d2, dim=1).cpu().tolist()

    ss_fixed = quant_fixed_npu()
    res["quantizer_labels_equal"] = {
        "upstream_vs_fixed_npu": ref_ss == ss_fixed,
        "n": len(ref_ss),
        "mismatch": int(sum(a != b for a, b in zip(ref_ss, ss_fixed))),
    }

    # C: fixed quantizer NPU + NPU fp32 forward
    rec = {"id": "e2e_npu_fixed", "config": "fixed single-pass quantizer (GVP+KMeans NPU) + NPU fp32 forward"}
    try:
        rec["latency"] = run_e2e(quant_fixed_npu, model_npu, "npu", n_warm=1, reps=5)
        rec["status"] = "ok"
    except Exception as e:
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
    sets.append(rec)
    log(f"C {rec.get('status')} {rec.get('latency', {}).get('p50_ms')} ms")

    # D: fixed quantizer NPU + npugraph_ex bf16 forward
    rec = {"id": "e2e_npu_fixed_graph", "config": "fixed single-pass quantizer NPU + npugraph_ex bf16 forward"}
    try:
        m_bf = model.to(torch.bfloat16)
        m_graph = torch.compile(m_bf, backend="npugraph_ex", dynamic=False)
        rec["latency"] = run_e2e(quant_fixed_npu, m_graph, "npu", n_warm=2, reps=3)
        rec["status"] = "ok"
        model.to(torch.float32)
    except Exception as e:
        rec.update(status="failed", error=f"{type(e).__name__}: {str(e)[:800]}", tb=traceback.format_exc()[-1500:])
        try:
            model.to(torch.float32)
        except Exception:
            pass
    sets.append(rec)
    log(f"D {rec.get('status')} {rec.get('latency', {}).get('p50_ms')} ms")

    cpu_up = next((s for s in sets if s["id"] == "e2e_cpu_upstream" and s.get("status") == "ok"), None)
    base = cpu_up["latency"]["p50_ms"] if cpu_up else None
    for s in sets:
        if s.get("status") == "ok" and base:
            s["speedup_vs_cpu_upstream_e2e"] = round(base / s["latency"]["p50_ms"], 2)
    res["sets"] = sets
    res["cpu_baseline_reference_ms"] = base
    res["track_previous"] = {"cpu_e2e_p50": 5072.2, "best_track_e2e_p50": 3328.1}
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    log("wrote " + OUT)
    for s in sets:
        log(json.dumps({k: s.get(k) for k in ("id", "status", "latency", "speedup_vs_cpu_upstream_e2e")}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        json.dump({"error": err[-3000:]}, open(OUT, "w"), indent=1)
        sys.exit(1)
