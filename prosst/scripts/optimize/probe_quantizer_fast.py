#!/usr/bin/env python3
"""Quantizer fast path: vectorized subgraph build + direct tensor batching (+ optional GVP graph mode).

Optimizations over probe_final_e2e.py variant C:
  1. edge hashing (key = u*L+v, sort+searchsorted) replaces upstream's O(E x E_sub) numpy
     all-pairs comparison in generate_pos_subgraph;
  2. build one concatenated tensor batch directly (offset edge_index + batch vector)
     instead of 75 torch_geometric Data objects + Batch.from_data_list;
  3. optional: GVP encoder under npugraph_ex / bf16 (validated against reference labels).
Everything is validated by comparing the produced structure tokens with the upstream
CPU implementation (75/75 required).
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
OUT = "/root/npu-migration-lab/verify/quantizer_fast.json"
sys.path.insert(0, REPO)


def log(m):
    print(f"[fast] {m}", flush=True)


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
    a = torch.randn(256, 256).npu(); float((a @ a).sum()); torch.npu.synchronize()
    res["canary"] = True
    res["npu_name"] = torch.npu.get_device_name(0)

    _orig_load = torch.load
    def _load(*args, **kwargs):
        kwargs.setdefault("map_location", "cpu"); kwargs["weights_only"] = False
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
    q = PdbQuantizer(structure_vocab_size=2048)
    km = joblib.load(q.cluster_models[0])
    centers_npu = torch.tensor(np.asarray(km.cluster_centers_), dtype=torch.float32, device=dev)

    data = np.load(f"{RUN}/inputs.npz")
    masked_pos = data["masked_pos"].tolist()
    seq = extract_seq_from_pdb(PDB)
    tk = tok([seq], return_tensors="pt")
    am = tk["attention_mask"]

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

    ref_ss = q(PDB, return_residue_seq=False)          # upstream labels (reference)
    res["reference_labels_n"] = len(ref_ss)

    g = generate_graph(PDB, q.max_distance)
    L = int(g.node_s.shape[0])

    # ---------------- vectorized subgraph assembly ----------------
    def build_fast_tensors():
        dist = np.asarray(g.distances)
        ei = g.edge_index.numpy()
        node_s_np = g.node_s.numpy()
        node_v_np = g.node_v.numpy()
        edge_s_np = g.edge_s.numpy()
        edge_v_np = g.edge_v.numpy()

        k = 50
        order = np.argsort(dist, axis=1)[:, :k]
        in_range = dist[np.arange(L)[:, None], order] < q.max_distance
        nearest = np.where(in_range, order, -1)

        keys = ei[0].astype(np.int64) * L + ei[1]
        sorter = np.argsort(keys)
        keys_sorted = keys[sorter]

        node_s_parts, node_v_parts, edge_s_parts, edge_v_parts = [], [], [], []
        eu, ev, batch = [], [], []
        n_off, e_off = 0, 0
        for anchor in range(L):
            knn = nearest[anchor][nearest[anchor] != -1]
            if len(knn) > 30:
                knn = knn[:40]
            knn = np.sort(knn)
            sub = dist[knn][:, knn]
            su, sv = np.nonzero(sub < q.max_distance)
            m = su != sv
            su, sv = su[m], sv[m]
            key = knn[su].astype(np.int64) * L + knn[sv]
            pos = np.clip(np.searchsorted(keys_sorted, key), 0, max(len(keys_sorted) - 1, 0))
            valid = keys_sorted[pos] == key
            idx = sorter[pos[valid]]
            node_s_parts.append(node_s_np[knn])
            node_v_parts.append(node_v_np[knn])
            edge_s_parts.append(edge_s_np[idx])
            edge_v_parts.append(edge_v_np[idx])
            eu.append(n_off + su[valid])
            ev.append(n_off + sv[valid])
            batch.append(np.full(len(knn), anchor, dtype=np.int64))
            n_off += len(knn)

        tensors = {
            "node_s": torch.from_numpy(np.concatenate(node_s_parts).astype(np.float32)),
            "node_v": torch.from_numpy(np.concatenate(node_v_parts).astype(np.float32)),
            "edge_index": torch.from_numpy(np.stack([np.concatenate(eu), np.concatenate(ev)]).astype(np.int64)),
            "edge_s": torch.from_numpy(np.concatenate(edge_s_parts).astype(np.float32)),
            "edge_v": torch.from_numpy(np.concatenate(edge_v_parts).astype(np.float32)),
            "batch": torch.from_numpy(np.concatenate(batch).astype(np.int64)),
        }
        return tensors

    t = []
    for _ in range(3):
        t0 = time.perf_counter(); build_fast_tensors(); t.append((time.perf_counter() - t0) * 1e3)
    res["fast_build_tensors_cpu"] = pcts(t)

    # reference subgraph path (PyG) for comparison
    t = []
    for _ in range(3):
        t0 = time.perf_counter()
        sub = generate_pos_subgraph(g, q.subgraph_depth, q.subgraph_interval, q.max_distance, pure_subgraph=True)
        graphs = [convert_graph(sub[i]) for i in sorted(sub)]
        b = Batch.from_data_list(graphs)
        t.append((time.perf_counter() - t0) * 1e3)
    res["pyg_subgraph_build_cpu"] = pcts(t)
    ref_tensors = {"node_s": b.node_s, "node_v": b.node_v, "edge_index": b.edge_index,
                   "edge_s": b.edge_s, "edge_v": b.edge_v, "batch": b.batch}

    # ---------------- GVP + KMeans on NPU ----------------
    model_npu = q.model.to(dev).eval()

    def run_gvp(inp, dtype=torch.float32):
        node_s = inp["node_s"].to(dev)
        node_v = inp["node_v"].to(dev)
        edge_index = inp["edge_index"].to(dev)
        edge_s = inp["edge_s"].to(dev)
        edge_v = inp["edge_v"].to(dev)
        batch = inp["batch"].to(dev)
        if dtype != torch.float32:
            node_s, node_v = node_s.to(dtype), node_v.to(dtype)
            edge_s, edge_v = edge_s.to(dtype), edge_v.to(dtype)
        with torch.no_grad():
            out = model_npu.get_embedding((node_s, node_v), edge_index, (edge_s, edge_v))
            emb = scatter_mean_shim(out, batch, dim=0)
            emb = torch.nn.functional.normalize(emb.float(), p=2, dim=1)
            c2 = (centers_npu * centers_npu).sum(dim=1).unsqueeze(0)
            d2 = (emb * emb).sum(dim=1, keepdim=True) - 2 * emb @ centers_npu.t() + c2
            return torch.argmin(d2, dim=1).cpu().tolist()

    fast = build_fast_tensors()
    labels_fast = run_gvp(fast)
    res["labels_equal_fast_vs_upstream"] = labels_fast == ref_ss
    res["labels_mismatch_fast_vs_upstream"] = int(sum(a != b for a, b in zip(labels_fast, ref_ss)))

    labels_pyg = run_gvp(ref_tensors)
    res["labels_equal_pyg_vs_upstream"] = labels_pyg == ref_ss

    # bench: full quantizer (build + gvp + kmeans) on NPU
    def quant_fast():
        inp = build_fast_tensors()
        return run_gvp(inp)

    ts = []
    for i in range(6):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        quant_fast()
        torch.npu.synchronize()
        if i >= 1:
            ts.append((time.perf_counter() - t0) * 1e3)
    res["quant_fast_fp32"] = pcts(ts)

    # ---- variants: bf16, npugraph_ex ----
    variants = {}

    # bf16
    try:
        labels_bf16 = run_gvp(fast, dtype=torch.bfloat16)
        variants["bf16"] = {
            "labels_equal_ref": labels_bf16 == ref_ss,
            "mismatch": int(sum(a != b for a, b in zip(labels_bf16, ref_ss))),
        }
        ts = []
        for i in range(6):
            torch.npu.synchronize()
            t0 = time.perf_counter(); run_gvp(fast, dtype=torch.bfloat16); torch.npu.synchronize()
            if i >= 1:
                ts.append((time.perf_counter() - t0) * 1e3)
        variants["bf16"]["latency_ms"] = pcts(ts)
    except Exception as e:
        variants["bf16"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}

    # npugraph_ex on fp32
    try:
        def gvp_only(inp):
            node_s = inp["node_s"].to(dev)
            node_v = inp["node_v"].to(dev)
            edge_index = inp["edge_index"].to(dev)
            edge_s = inp["edge_s"].to(dev)
            edge_v = inp["edge_v"].to(dev)
            with torch.no_grad():
                return model_npu.get_embedding((node_s, node_v), edge_index, (edge_s, edge_v))

        gvp_compiled = torch.compile(gvp_only, backend="npugraph_ex", dynamic=False)
        labels_graph = None
        ts = []
        for i in range(8):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            out = gvp_compiled(fast)
            emb = scatter_mean_shim(out, fast["batch"].to(dev), dim=0)
            emb = torch.nn.functional.normalize(emb.float(), p=2, dim=1)
            c2 = (centers_npu * centers_npu).sum(dim=1).unsqueeze(0)
            d2 = (emb * emb).sum(dim=1, keepdim=True) - 2 * emb @ centers_npu.t() + c2
            labels_graph = torch.argmin(d2, dim=1).cpu().tolist()
            torch.npu.synchronize()
            if i >= 3:  # skip capture/warmup iterations
                ts.append((time.perf_counter() - t0) * 1e3)
        variants["npugraph_ex_fp32"] = {
            "labels_equal_ref": labels_graph == ref_ss,
            "mismatch": int(sum(a != b for a, b in zip(labels_graph, ref_ss))),
            "gvp_graph_latency_ms": pcts(ts),
        }
    except Exception as e:
        variants["npugraph_ex_fp32"] = {"error": f"{type(e).__name__}: {str(e)[:400]}",
                                        "tb": traceback.format_exc()[-1200:]}
    res["variants"] = variants

    # ---- e2e: fast quantizer + tokenize + ProSST fp32 forward ----
    def tokens_from_ss(ss):
        i_d = tk["input_ids"].clone(); i_d[0, masked_pos] = 24
        s_d = torch.tensor([[1, *[int(x) + 3 for x in ss], 2]], dtype=torch.long)
        return i_d, s_d

    model_fwd = model.to(dev)
    for _ in range(2):
        ss = quant_fast(); i_d, s_d = tokens_from_ss(ss)
        with torch.no_grad():
            model_fwd(i_d.to(dev), attention_mask=am.to(dev), ss_input_ids=s_d.to(dev))
        torch.npu.synchronize()
    ts = []
    for _ in range(5):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        ss = quant_fast()
        i_d, s_d = tokens_from_ss(ss)
        with torch.no_grad():
            out = model_fwd(i_d.to(dev), attention_mask=am.to(dev), ss_input_ids=s_d.to(dev))
            _ = out.logits.float().cpu().numpy()
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    res["e2e_fast_fp32"] = pcts(ts)
    res["baseline_refs"] = {"cpu_upstream_e2e_ms": 4431.3, "track_cpu_e2e_ms": 5072.2,
                            "prev_best_e2e_ms": 95.71}
    base = 4431.3
    res["speedup_vs_cpu_upstream"] = round(base / res["e2e_fast_fp32"]["p50_ms"], 2)
    res["speedup_vs_prev_best"] = round(95.71 / res["e2e_fast_fp32"]["p50_ms"], 2)

    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    log("wrote " + OUT)
    log(json.dumps({k: v for k, v in res.items() if k not in ("variants",)}, ensure_ascii=False)[:2000])
    log(json.dumps(res.get("variants", {}), ensure_ascii=False)[:1500])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        json.dump({"error": err[-3000:]}, open(OUT, "w"), indent=1)
        sys.exit(1)
