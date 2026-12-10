#!/usr/bin/env python3
"""Lead probe: can the ProSST structure quantizer be moved to NPU?
Component profile + NPU prototype of GVP encoder and KMeans prediction,
plus the algorithmic single-pass subgraph fix. Writes /root/npu-migration-lab/verify/quantizer_npu_probe.json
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
sys.path.insert(0, REPO)
PDB = os.path.join(REPO, "example_data/p1.pdb")
OUT = "/root/npu-migration-lab/verify/quantizer_npu_probe.json"
DEV_STR = "npu:0"


def log(msg):
    print(f"[probe] {msg}", flush=True)


def sync(dev):
    if dev.type == "npu":
        torch.npu.synchronize()


def timed(fn, dev, warmup=1, reps=5):
    for _ in range(warmup):
        fn()
    sync(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"n": len(ts), "p50_ms": round(ts[len(ts) // 2], 3), "min_ms": round(ts[0], 3),
            "max_ms": round(ts[-1], 3), "all_ms": [round(x, 2) for x in ts]}


def main():
    res = {"device": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), "torch": torch.__version__}
    source = "/usr/local/Ascend/ascend-toolkit/set_env.sh"
    res["cann_env_sourced"] = bool(os.environ.get("ASCEND_HOME_PATH"))
    try:
        import torch_npu  # noqa: F401
    except Exception as e:
        res["error"] = f"torch_npu import failed: {e}"
        json.dump(res, open(OUT, "w"), indent=1)
        return

    cpu = torch.device("cpu")
    npu = torch.device(DEV_STR)
    res["npu_available"] = torch.npu.is_available()
    res["npu_name"] = torch.npu.get_device_name(0)

    # canary
    try:
        a = torch.randn(256, 256).npu(); s = float((a @ a).sum()); torch.npu.synchronize()
        res["canary"] = {"ok": True, "sum": round(s, 2)}
    except Exception as e:
        res["canary"] = {"ok": False, "error": str(e)[:300]}
        json.dump(res, open(OUT, "w"), indent=1)
        return

    # torch 2.10 defaults weights_only=True; the ProSST AE.pt checkpoint is a CUDA pickle
    _orig_load = torch.load
    def _load(*a, **k):
        k.setdefault("map_location", "cpu")
        k["weights_only"] = False
        return _orig_load(*a, **k)
    torch.load = _load

    from prosst.structure.quantizer import (
        PdbQuantizer, generate_graph, generate_pos_subgraph, convert_graph,
        predict_sturcture, extract_seq_from_pdb,
    )
    from torch_geometric.data import Batch

    # ---------------- 1. quantizer load + per-component CPU profile -------------
    t0 = time.perf_counter()
    q = PdbQuantizer(structure_vocab_size=2048)
    res["quantizer_load_s"] = round(time.perf_counter() - t0, 4)
    res["model_params"] = sum(p.numel() for p in q.model.parameters())
    res["kmeans_type"] = type(q.cluster_models).__name__
    import joblib
    km = joblib.load(q.cluster_models[0])
    res["kmeans_class"] = type(km).__name__
    res["kmeans_centers"] = [int(x) for x in np.asarray(km.cluster_centers_).shape]
    res["kmeans_inertia_present"] = hasattr(km, "cluster_centers_")

    t = timed(lambda: generate_graph(PDB, q.max_distance), cpu, warmup=1, reps=5)
    res["cpu_generate_graph"] = t

    # the upstream quantizer calls generate_pos_subgraph once PER anchor from
    # process_pdb_file(), but the function itself always builds ALL anchors.
    g = generate_graph(PDB, q.max_distance)
    sub = generate_pos_subgraph(g, q.subgraph_depth, q.subgraph_interval, q.max_distance, pure_subgraph=True)
    res["n_anchors_built_per_call"] = len(sub)
    res["n_residues"] = len(g.aa_seq)
    t = timed(lambda: generate_pos_subgraph(g, q.subgraph_depth, q.subgraph_interval, q.max_distance, pure_subgraph=True), cpu, warmup=1, reps=3)
    res["cpu_subgraph_all_anchors_one_call"] = t
    res["redundancy"] = {
        "outer_calls_in_process_pdb_file": len(g.aa_seq),
        "anchors_rebuilt_per_call": len(sub),
        "total_subgraphs_built": len(g.aa_seq) * len(sub),
        "needed": len(g.aa_seq),
        "factor": len(g.aa_seq),
    }

    # ---------------- 2. CPU reference: GVP + sklearn KMeans -------------------
    graphs = [convert_graph(sub[i]) for i in sorted(sub)]
    batch = Batch.from_data_list(graphs)

    def gvp_cpu():
        with torch.no_grad():
            h_V = (batch.node_s, batch.node_v)
            h_E = (batch.edge_s, batch.edge_v)
            return q.model.get_embedding(h_V, batch.edge_index, h_E)

    t = timed(gvp_cpu, cpu, warmup=1, reps=5)
    res["cpu_gvp_forward"] = t
    with torch.no_grad():
        node_emb = gvp_cpu()
    from torch_scatter import scatter_mean
    emb_cpu = scatter_mean(node_emb, batch.batch, dim=0)
    emb_norm_cpu = torch.nn.functional.normalize(emb_cpu, p=2, dim=1)
    emb_np = emb_norm_cpu.numpy().astype(np.float64)   # sklearn centers are float64
    res["embedding_dtype"] = str(emb_norm_cpu.dtype)
    res["centers_dtype"] = str(np.asarray(km.cluster_centers_).dtype)
    t = timed(lambda: km.predict(emb_np), cpu, warmup=1, reps=5)
    res["cpu_kmeans_predict_sklearn"] = t
    labels_ref = km.predict(emb_np).tolist()

    # ---------------- 3. single-pass fix + NPU GVP + NPU KMeans ---------------
    # 3a. scatter shims for the GVP module (torch_scatter is CPU-only build)
    import prosst.structure.quantizer as PQ
    import prosst.structure.encoder.gvp as EG
    import prosst.structure.encoder.layer as EL

    def scatter_mean_shim(src, index, dim=0, dim_size=None, out=None):
        if dim_size is None:
            dim_size = int(index.max()) + 1
        o = torch.zeros([dim_size] + list(src.shape[1:]), dtype=src.dtype, device=src.device)
        o.index_add_(0, index, src)
        cnt = torch.zeros(dim_size, dtype=src.dtype, device=src.device)
        cnt.index_add_(0, index, torch.ones(index.shape[0], dtype=src.dtype, device=src.device))
        return o / cnt.clamp(min=1).view([dim_size] + [1] * (src.dim() - 1))

    def scatter_add_shim(src, index, dim=0, dim_size=None, out=None):
        if dim_size is None:
            dim_size = int(index.max()) + 1
        o = torch.zeros([dim_size] + list(src.shape[1:]), dtype=src.dtype, device=src.device)
        o.index_add_(0, index, src)
        return o

    def scatter_max_shim(src, index, dim=0, dim_size=None, out=None):
        if dim_size is None:
            dim_size = int(index.max()) + 1
        o = torch.full([dim_size] + list(src.shape[1:]), float("-inf"), dtype=src.dtype, device=src.device)
        o.index_reduce_(0, index, src, "amax", include_self=True)
        return o, torch.zeros([dim_size] + list(src.shape[1:]), dtype=torch.long, device=src.device)

    for mod in (PQ, EG, EL):
        for name, fn in (("scatter_mean", scatter_mean_shim), ("scatter_add", scatter_add_shim),
                         ("scatter_max", scatter_max_shim)):
            if hasattr(mod, name):
                setattr(mod, name, fn)

    model_npu = q.model.to(npu).eval()
    batch_npu = batch.to(npu)
    centers_npu = torch.tensor(np.asarray(km.cluster_centers_), dtype=torch.float32, device=npu)

    def gvp_npu():
        with torch.no_grad():
            h_V = (batch_npu.node_s, batch_npu.node_v)
            h_E = (batch_npu.edge_s, batch_npu.edge_v)
            return model_npu.get_embedding(h_V, batch_npu.edge_index, h_E)

    t = timed(gvp_npu, npu, warmup=2, reps=10)
    res["npu_gvp_forward_fp32"] = t
    with torch.no_grad():
        node_emb_npu = gvp_npu()
        emb_npu = scatter_mean_shim(node_emb_npu, batch_npu.batch, dim=0)
        emb_norm_npu = torch.nn.functional.normalize(emb_npu, p=2, dim=1)
    res["gvp_parity_vs_cpu"] = {
        "max_abs": float((emb_npu.cpu() - emb_cpu).abs().max()),
        "cos": float(torch.nn.functional.cosine_similarity(emb_npu.cpu().flatten(), emb_cpu.flatten(), dim=0)),
    }

    def kmeans_npu():
        # squared L2 distance via matmul (portable on NPU), argmin == sklearn predict
        with torch.no_grad():
            c2 = (centers_npu * centers_npu).sum(dim=1).unsqueeze(0)
            d2 = (emb_norm_npu * emb_norm_npu).sum(dim=1, keepdim=True) - 2 * emb_norm_npu @ centers_npu.t() + c2
            return torch.argmin(d2, dim=1)

    t = timed(kmeans_npu, npu, warmup=2, reps=10)
    res["npu_kmeans_cdist_argmin"] = t
    labels_npu = kmeans_npu().cpu().tolist()
    res["kmeans_label_agreement"] = {
        "equal": labels_npu == labels_ref,
        "n": len(labels_ref),
        "mismatch": int(sum(a != b for a, b in zip(labels_npu, labels_ref))),
    }

    # 3b. single-pass quantizer e2e on NPU (parse+graph CPU, subgraph CPU single pass, GVP+kmeans NPU)
    def quant_npu_fixed():
        g2 = generate_graph(PDB, q.max_distance)
        sub2 = generate_pos_subgraph(g2, q.subgraph_depth, q.subgraph_interval, q.max_distance, pure_subgraph=True)
        graphs2 = [convert_graph(sub2[i]) for i in sorted(sub2)]
        b2 = Batch.from_data_list(graphs2).to(npu)
        with torch.no_grad():
            h_V = (b2.node_s, b2.node_v)
            h_E = (b2.edge_s, b2.edge_v)
            ne = model_npu.get_embedding(h_V, b2.edge_index, h_E)
            eb = scatter_mean_shim(ne, b2.batch, dim=0)
            en = torch.nn.functional.normalize(eb, p=2, dim=1)
            c2 = (centers_npu * centers_npu).sum(dim=1).unsqueeze(0)
            d2 = (en * en).sum(dim=1, keepdim=True) - 2 * en @ centers_npu.t() + c2
            labels = torch.argmin(d2, dim=1).cpu().tolist()
        return labels

    t = timed(quant_npu_fixed, npu, warmup=1, reps=5)
    res["npu_quantizer_fixed_single_pass"] = t
    res["npu_quantizer_fixed_single_pass_labels_equal"] = quant_npu_fixed() == labels_ref

    # 3c. same fixed pipeline but GVP on CPU (isolate NPU contribution)
    # (the model object currently lives on NPU for section 3; move it back for this CPU run)
    def quant_cpu_fixed():
        q.model = q.model.to(cpu)
        try:
            g2 = generate_graph(PDB, q.max_distance)
            sub2 = generate_pos_subgraph(g2, q.subgraph_depth, q.subgraph_interval, q.max_distance, pure_subgraph=True)
            graphs2 = [convert_graph(sub2[i]) for i in sorted(sub2)]
            b2 = Batch.from_data_list(graphs2)
            with torch.no_grad():
                h_V = (b2.node_s, b2.node_v)
                h_E = (b2.edge_s, b2.edge_v)
                ne = q.model.get_embedding(h_V, b2.edge_index, h_E)
            eb = scatter_mean(ne, b2.batch, dim=0)
            en = torch.nn.functional.normalize(eb, p=2, dim=1)
            return km.predict(en.numpy().astype(np.float64)).tolist()
        finally:
            q.model = q.model.to(npu)

    t = timed(quant_cpu_fixed, cpu, warmup=1, reps=3)
    res["cpu_quantizer_fixed_single_pass"] = t

    # ---------------- 4. original upstream path for comparison ----------------
    q.model = q.model.to(cpu)
    q.device = "cpu"
    t0 = time.perf_counter()
    labels_original = q(PDB, return_residue_seq=False)
    res["cpu_quantizer_upstream_e2e_s"] = round(time.perf_counter() - t0, 3)
    res["upstream_labels_equal_to_fixed"] = labels_original == labels_ref

    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    log("wrote " + OUT)
    log(json.dumps({k: v for k, v in res.items() if k not in ("kmeans_centers",)}, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        json.dump({"error": err[-3000:]}, open(OUT, "w"), indent=1)
        sys.exit(1)
