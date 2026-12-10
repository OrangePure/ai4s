#!/usr/bin/env python3
"""Round 3: e2e with ProSST forward under npugraph_ex (fp32 / bf16), quantizer fast path.

Key question: the earlier e2e_quant_graph_fwd_graph was slower than expected because the
compiled forward receives *new* input tensors every call; measure that realistically and
compare against eager forward, with outlier reporting.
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
OUT = "/root/npu-migration-lab/verify/e2e_graph_fwd.json"
sys.path.insert(0, REPO)


def log(m):
    print(f"[e2e3] {m}", flush=True)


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
        nearest = np.where(dist[np.arange(L)[:, None], order] < q.max_distance, order, -1)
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

    model_npu = q.model.to(dev).eval()
    fwd_eager = model.to(dev)

    def quant_eager():
        inp = build_fast()
        d = {k: v.to(dev) for k, v in inp.items()}
        with torch.no_grad():
            out = model_npu.get_embedding((d["node_s"], d["node_v"]), d["edge_index"],
                                          (d["edge_s"], d["edge_v"]))
            emb = scatter_mean_shim(out, d["batch"], dim=0)
            emb = torch.nn.functional.normalize(emb.float(), p=2, dim=1)
            c2 = (centers * centers).sum(dim=1).unsqueeze(0)
            d2 = (emb * emb).sum(dim=1, keepdim=True) - 2 * emb @ centers.t() + c2
            return torch.argmin(d2, dim=1).cpu().tolist()

    ss_ref = quant_eager()
    res["quant_labels_equal_ref"] = ss_ref == ref_ss

    def tokens(ss):
        i_d = tk["input_ids"].clone(); i_d[0, masked_pos] = 24
        s_d = torch.tensor([[1, *[int(x) + 3 for x in ss], 2]], dtype=torch.long)
        return i_d, s_d

    def bench(quant_fn, fwd, label, reps=7):
        for _ in range(2):
            ss = quant_fn(); i_d, s_d = tokens(ss)
            with torch.no_grad():
                fwd(i_d.to(dev), am.to(dev), s_d.to(dev))
            torch.npu.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            ss = quant_fn(); i_d, s_d = tokens(ss)
            with torch.no_grad():
                out = fwd(i_d.to(dev), am.to(dev), s_d.to(dev))
                _ = out.logits.float().cpu().numpy()
            torch.npu.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return pcts(ts)

    fwd_eager_fn = lambda i, m, s: fwd_eager(i, attention_mask=m, ss_input_ids=s)
    res["e2e_quant_eager_fwd_eager"] = bench(quant_eager, fwd_eager_fn, "eager/eager")

    # fp32 graph forward
    try:
        fwd_graph_fp32 = torch.compile(fwd_eager, backend="npugraph_ex", dynamic=False)
        # warmup / capture
        for _ in range(3):
            ss = ss_ref; i_d, s_d = tokens(ss)
            with torch.no_grad():
                fwd_graph_fp32(i_d.to(dev), am.to(dev), s_d.to(dev))
            torch.npu.synchronize()
        res["e2e_quant_eager_fwd_graph_fp32"] = bench(
            quant_eager, lambda i, m, s: fwd_graph_fp32(i, attention_mask=m, ss_input_ids=s), "eager/graph-fp32")
    except Exception as e:
        res["e2e_quant_eager_fwd_graph_fp32"] = {"error": f"{type(e).__name__}: {str(e)[:500]}",
                                                 "tb": traceback.format_exc()[-1200:]}

    # bf16 graph forward
    try:
        fwd_bf16 = model.to(torch.bfloat16)
        fwd_graph_bf16 = torch.compile(fwd_bf16, backend="npugraph_ex", dynamic=False)
        for _ in range(3):
            i_d, s_d = tokens(ss_ref)
            with torch.no_grad():
                fwd_graph_bf16(i_d.to(dev), am.to(dev), s_d.to(dev))
            torch.npu.synchronize()
        res["e2e_quant_eager_fwd_graph_bf16"] = bench(
            quant_eager, lambda i, m, s: fwd_graph_bf16(i, attention_mask=m, ss_input_ids=s), "eager/graph-bf16")
        model.to(torch.float32)
    except Exception as e:
        res["e2e_quant_eager_fwd_graph_bf16"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        try:
            model.to(torch.float32)
        except Exception:
            pass

    res["refs"] = {"cpu_upstream_e2e_ms": 4431.3, "track_cpu_e2e_ms": 5072.2, "round2_e2e_ms": 48.77}
    best = min((v["p50_ms"] for v in res.values() if isinstance(v, dict) and "p50_ms" in v), default=None)
    res["best_e2e_ms"] = best
    if best:
        res["speedup_vs_cpu_upstream"] = round(4431.3 / best, 1)
        res["speedup_vs_track_cpu"] = round(5072.2 / best, 1)

    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    log("wrote " + OUT)
    for k, v in res.items():
        if isinstance(v, dict) and "p50_ms" in v:
            log(f"{k}: p50={v['p50_ms']} p90={v['p90_ms']} max={v['max_ms']}")
    log(json.dumps({k: res[k] for k in ("quant_labels_equal_ref", "best_e2e_ms", "speedup_vs_cpu_upstream", "speedup_vs_track_cpu")}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        json.dump({"error": err[-3000:]}, open(OUT, "w"), indent=1)
        sys.exit(1)
