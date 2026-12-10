#!/usr/bin/env python3
"""Round 2 of quantizer optimization: npugraph_ex on GVP (properly device-resident inputs)
and end-to-end with the ProSST forward, on top of the vectorized single-pass quantizer.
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
OUT = "/root/npu-migration-lab/verify/quantizer_fast_graph.json"
sys.path.insert(0, REPO)


def log(m):
    print(f"[graph] {m}", flush=True)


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

    _orig_load = torch.load
    def _load(*args, **kwargs):
        kwargs.setdefault("map_location", "cpu"); kwargs["weights_only"] = False
        return _orig_load(*args, **kwargs)
    torch.load = _load

    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from prosst.structure.quantizer import PdbQuantizer, generate_graph, extract_seq_from_pdb
    import joblib

    tok = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(CKPT, trust_remote_code=True).eval()
    q = PdbQuantizer(structure_vocab_size=2048)
    km = joblib.load(q.cluster_models[0])
    centers = torch.tensor(np.asarray(km.cluster_centers_), dtype=torch.float32, device=dev)
    data = np.load(f"{RUN}/inputs.npz"); masked_pos = data["masked_pos"].tolist()
    seq = extract_seq_from_pdb(PDB); tk = tok([seq], return_tensors="pt"); am = tk["attention_mask"]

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

    ref_ss = q(PDB, return_residue_seq=False)
    g = generate_graph(PDB, q.max_distance)
    L = int(g.node_s.shape[0])

    def build_fast():
        dist = np.asarray(g.distances)
        ei = g.edge_index.numpy()
        ns_np, nv_np = g.node_s.numpy(), g.node_v.numpy()
        es_np, ev_np = g.edge_s.numpy(), g.edge_v.numpy()
        order = np.argsort(dist, axis=1)[:, :50]
        in_range = dist[np.arange(L)[:, None], order] < q.max_distance
        nearest = np.where(in_range, order, -1)
        keys = ei[0].astype(np.int64) * L + ei[1]
        sorter = np.argsort(keys); keys_sorted = keys[sorter]
        nsp, nvp, esp, evp, eu, evv, batch = [], [], [], [], [], [], []
        n_off = 0
        for anchor in range(L):
            knn = nearest[anchor][nearest[anchor] != -1]
            if len(knn) > 30:
                knn = knn[:40]
            knn = np.sort(knn)
            su, sv = np.nonzero(dist[knn][:, knn] < q.max_distance)
            m = su != sv; su, sv = su[m], sv[m]
            key = knn[su].astype(np.int64) * L + knn[sv]
            pos = np.clip(np.searchsorted(keys_sorted, key), 0, max(len(keys_sorted) - 1, 0))
            valid = keys_sorted[pos] == key
            idx = sorter[pos[valid]]
            nsp.append(ns_np[knn]); nvp.append(nv_np[knn])
            esp.append(es_np[idx]); evp.append(ev_np[idx])
            eu.append(n_off + su[valid]); evv.append(n_off + sv[valid])
            batch.append(np.full(len(knn), anchor, dtype=np.int64))
            n_off += len(knn)
        return {
            "node_s": torch.from_numpy(np.concatenate(nsp).astype(np.float32)),
            "node_v": torch.from_numpy(np.concatenate(nvp).astype(np.float32)),
            "edge_index": torch.from_numpy(np.stack([np.concatenate(eu), np.concatenate(evv)]).astype(np.int64)),
            "edge_s": torch.from_numpy(np.concatenate(esp).astype(np.float32)),
            "edge_v": torch.from_numpy(np.concatenate(evp).astype(np.float32)),
            "batch": torch.from_numpy(np.concatenate(batch).astype(np.int64)),
        }

    cpu_inp = build_fast()
    dev_inp = {k: v.to(dev) for k, v in cpu_inp.items()}
    model_npu = q.model.to(dev).eval()

    def labels_from_node_emb(out, batch):
        emb = scatter_mean_shim(out, batch, dim=0)
        emb = torch.nn.functional.normalize(emb.float(), p=2, dim=1)
        c2 = (centers * centers).sum(dim=1).unsqueeze(0)
        d2 = (emb * emb).sum(dim=1, keepdim=True) - 2 * emb @ centers.t() + c2
        return torch.argmin(d2, dim=1).cpu().tolist()

    def gvp_dev(ns, nv, ei, es, ev):
        with torch.no_grad():
            return model_npu.get_embedding((ns, nv), ei, (es, ev))

    # eager device-resident GVP
    with torch.no_grad():
        labels_eager = labels_from_node_emb(gvp_dev(dev_inp["node_s"], dev_inp["node_v"], dev_inp["edge_index"],
                                                    dev_inp["edge_s"], dev_inp["edge_v"]), dev_inp["batch"])
    res["labels_equal_eager"] = labels_eager == ref_ss

    def bench(fn, reps=10, warmup=3):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            torch.npu.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return pcts(ts)

    res["gvp_eager_dev"] = bench(lambda: gvp_dev(dev_inp["node_s"], dev_inp["node_v"], dev_inp["edge_index"],
                                                 dev_inp["edge_s"], dev_inp["edge_v"]), reps=10)

    # npugraph_ex: all inputs already on device, no H2D inside the captured region
    try:
        compiled = torch.compile(gvp_dev, backend="npugraph_ex", dynamic=False)
        out = compiled(dev_inp["node_s"], dev_inp["node_v"], dev_inp["edge_index"],
                       dev_inp["edge_s"], dev_inp["edge_v"])
        torch.npu.synchronize()
        labels_graph = labels_from_node_emb(out, dev_inp["batch"])
        res["labels_equal_graph"] = labels_graph == ref_ss
        res["gvp_graph"] = bench(lambda: compiled(dev_inp["node_s"], dev_inp["node_v"], dev_inp["edge_index"],
                                                  dev_inp["edge_s"], dev_inp["edge_v"]), reps=10, warmup=4)
    except Exception as e:
        res["gvp_graph"] = {"error": f"{type(e).__name__}: {str(e)[:600]}",
                            "tb": traceback.format_exc()[-1500:]}

    # ---------------- e2e ----------------
    def tokens(ss):
        i_d = tk["input_ids"].clone(); i_d[0, masked_pos] = 24
        s_d = torch.tensor([[1, *[int(x) + 3 for x in ss], 2]], dtype=torch.long)
        return i_d, s_d

    fwd = model.to(dev)

    def e2e(quant_fn):
        ss = quant_fn()
        i_d, s_d = tokens(ss)
        with torch.no_grad():
            out = fwd(i_d.to(dev), attention_mask=am.to(dev), ss_input_ids=s_d.to(dev))
            _ = out.logits.float().cpu().numpy()
        return out

    def quant_eager():
        inp = build_fast()
        d = {k: v.to(dev) for k, v in inp.items()}
        out = gvp_dev(d["node_s"], d["node_v"], d["edge_index"], d["edge_s"], d["edge_v"])
        return labels_from_node_emb(out, d["batch"])

    def quant_graph():
        inp = build_fast()
        d = {k: v.to(dev) for k, v in inp.items()}
        out = compiled(d["node_s"], d["node_v"], d["edge_index"], d["edge_s"], d["edge_v"])
        return labels_from_node_emb(out, d["batch"])

    def e2e_bench(quant_fn, reps=5):
        for _ in range(1):
            e2e(quant_fn)
        torch.npu.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            e2e(quant_fn)
            torch.npu.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return pcts(ts)

    res["e2e_fast_eager"] = e2e_bench(quant_eager)
    if "error" not in res.get("gvp_graph", {}):
        res["e2e_fast_graph"] = e2e_bench(quant_graph)

    # ProSST forward graph mode on top of graph quantizer
    try:
        m_bf = model.to(torch.bfloat16)
        m_graph = torch.compile(m_bf, backend="npugraph_ex", dynamic=False)
        i_d, s_d = tokens(ref_ss)
        i_d, s_d = i_d.to(dev), s_d.to(dev)
        for _ in range(4):
            with torch.no_grad():
                m_graph(i_d, attention_mask=am.to(dev), ss_input_ids=s_d)
            torch.npu.synchronize()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            with torch.no_grad():
                out = m_graph(i_d, attention_mask=am.to(dev), ss_input_ids=s_d)
                _ = out.logits.float().cpu().numpy()
            torch.npu.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        res["fwd_graph_bf16"] = pcts(ts)
        model.to(torch.float32)

        def e2e_graphgraph():
            inp = build_fast()
            d = {k: v.to(dev) for k, v in inp.items()}
            o = compiled(d["node_s"], d["node_v"], d["edge_index"], d["edge_s"], d["edge_v"])
            ss = labels_from_node_emb(o, d["batch"])
            i2, s2 = tokens(ss)
            with torch.no_grad():
                out = m_graph(i2.to(dev), attention_mask=am.to(dev), ss_input_ids=s2.to(dev))
                _ = out.logits.float().cpu().numpy()
            return out

        for _ in range(2):
            e2e_graphgraph()
        torch.npu.synchronize()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); e2e_graphgraph(); torch.npu.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        res["e2e_quant_graph_fwd_graph"] = pcts(ts)
    except Exception as e:
        res["fwd_graph_bf16"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        try:
            model.to(torch.float32)
        except Exception:
            pass

    res["refs"] = {"cpu_upstream_e2e_ms": 4431.3, "track_cpu_e2e_ms": 5072.2,
                   "prev_round_e2e_ms": 51.03}
    best = min((v["p50_ms"] for k, v in res.items() if k.startswith("e2e_") and isinstance(v, dict) and "p50_ms" in v), default=None)
    if best:
        res["best_e2e_ms"] = best
        res["speedup_vs_cpu_upstream"] = round(4431.3 / best, 1)
        res["speedup_vs_track_cpu"] = round(5072.2 / best, 1)

    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    log("wrote " + OUT)
    for k, v in res.items():
        if isinstance(v, dict) and "p50_ms" in v:
            log(f"{k}: p50={v['p50_ms']} ms p90={v['p90_ms']}")
    log(json.dumps({k: v for k, v in res.items() if k in ("labels_equal_graph", "labels_equal_eager", "best_e2e_ms", "speedup_vs_cpu_upstream", "speedup_vs_track_cpu")}, ensure_ascii=False))
    for k in ("gvp_graph", "fwd_graph_bf16"):
        if isinstance(res.get(k), dict) and "error" in res[k]:
            log(f"{k} ERROR: {res[k]['error'][:300]}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        json.dump({"error": err[-3000:]}, open(OUT, "w"), indent=1)
        sys.exit(1)
