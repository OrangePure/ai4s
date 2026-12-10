#!/usr/bin/env python3
"""
ProSST-2048 Phase 3: NPU inference optimization sets.

Each set is measured against the frozen CPU baseline (baseline.json):
  speedup = cpu_p50 / set_p50  (same input tensors from inputs.npz)

Sets
  forward-only (batch=1, L=77):
    npu_fp32, npu_bf16, npu_fp16                device move + dtype
    npu_bf16_bs4 / npu_bf16_bs8                batch inference (same PDB x N)
    npu_bf16_graph / npu_fp16_graph            torch.compile graph mode (npugraph_ex)
    npu_bf16_bs4_graph                         batch + graph
  end-to-end (quantizer + tokenize + forward):
    e2e_npu_bf16          quantizer stays on CPU, forward on NPU
    e2e_npu_bf16_qnpu     structure-quantizer GVP encoder moved to NPU
                          (torch_scatter/PyG aggregation replaced by device-agnostic
                           index_add_ shims; KMeans predict + numpy graph build stay CPU)

Writes <out>/optimize/metrics.json (+ per-set json, npu logits for precision checks).
Run: python npu_optimize.py <out_dir>
"""
import os, sys, json, time, traceback
import numpy as np
import statistics as stats

import torch

torch.set_num_threads(1)          # shared host: multi-thread is pathologically slow (see baseline)
RUN = sys.argv[1] if len(sys.argv) > 1 else "/root/npu-migration-lab/runs/prosst"
OPT = f"{RUN}/optimize"
os.makedirs(OPT, exist_ok=True)
LAB = "/root/npu-migration-lab"
CKPT = f"{LAB}/ckpt/prosst2048"
PDB = f"{LAB}/repos/ProSST/example_data/p1.pdb"
DEV = "npu:0"
log = lambda *a: print(*a, flush=True)
try:
    import faulthandler
    faulthandler.enable(); faulthandler.dump_traceback_later(120, repeat=True)
except Exception:
    pass


def pcts(ts_ms):
    s = sorted(ts_ms); n = len(s)
    return {"n": n, "p50_ms": round(stats.median(s), 3),
            "p90_ms": round(s[min(n - 1, int(round(0.9 * (n - 1))))], 3),
            "min_ms": round(s[0], 3), "max_ms": round(s[-1], 3), "mean_ms": round(stats.fmean(s), 3),
            "all_ms": [round(x, 3) for x in ts_ms]}


def precision(cpu_lg, npu_lg, masked_pos, wt_ids, vocab, input_ids):
    d = np.abs(npu_lg.astype(np.float64) - cpu_lg.astype(np.float64))
    denom = np.maximum(np.abs(cpu_lg.astype(np.float64)), 1e-6)
    am_c, am_n = cpu_lg.argmax(-1), npu_lg.argmax(-1)
    id2aa = {v: k for k, v in vocab.items()}
    hits = 0
    for j, pos in enumerate(masked_pos.tolist()):
        hits += int(npu_lg[0, pos].argmax()) == int(wt_ids[j])
    from scipy.stats import spearmanr
    L = cpu_lg.shape[1]
    def logp(x):
        y = x[:, 1:-1, :].astype(np.float64)
        y = y - y.max(-1, keepdims=True); return y - np.log(np.exp(y).sum(-1, keepdims=True))
    lp_c, lp_n = logp(cpu_lg), logp(npu_lg)
    zs_c, zs_n = [], []
    for pos in np.linspace(2, L - 3, 5).astype(int).tolist():
        wt_id = vocab[id2aa[int(input_ids[0, pos])]]
        for aa, aid in vocab.items():
            if aa in ("<pad>", "<cls>", "<eos>", "<unk>", "<mask>"):
                continue
            zs_c.append(float(lp_c[0, pos - 1, aid] - lp_c[0, pos - 1, wt_id]))
            zs_n.append(float(lp_n[0, pos - 1, aid] - lp_n[0, pos - 1, wt_id]))
    return {
        "max_abs_diff": round(float(d.max()), 6),
        "mean_abs_diff": round(float(d.mean()), 8),
        "max_rel_diff": round(float((d / denom).max()), 6),
        "argmax_agreement_all_positions": round(float((am_c == am_n).mean()), 6),
        "argmax_agree_count": int((am_c == am_n).sum()),
        "masked_top1_recovery": round(hits / len(masked_pos), 4),
        "masked_top1_recovery_cpu": None,  # filled by caller
        "zeroshot_delta_spearman": round(float(spearmanr(zs_c, zs_n).correlation), 6),
        "zeroshot_delta_max_abs_diff": round(float(np.max(np.abs(np.array(zs_c) - np.array(zs_n)))), 6),
    }


def main():
    t0 = time.time()
    import torch_npu
    log(f"torch={torch.__version__} torch_npu={torch_npu.__version__} dev={torch.npu.get_device_name(0)}")

    # canary gate (shared device is flaky: plog 507034/507035 vector-core timeouts)
    log("canary: matmul + embedding + sync x3")
    for i in range(3):
        a = torch.randn(256, 256).npu(); s = (a @ a).sum().item()
        e = torch.nn.Embedding(2051, 768).to("npu:0"); y = e(torch.randint(0, 2051, (1, 77)).npu()).sum().item()
        log(f"  canary round{i}: matmul={s:.2f} emb={y:.2f}")
    json.dump({"ok": True, "device_visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES")},
              open(f"{OPT}/canary.json", "w"))

    baseline = json.load(open(f"{RUN}/baseline.json"))
    cpu_e2e_p50 = baseline["timing"]["e2e"]["p50_ms"]
    cpu_fwd_p50 = baseline["timing"]["forward_only"]["p50_ms"]
    log(f"CPU baseline: e2e p50={cpu_e2e_p50}ms forward p50={cpu_fwd_p50}ms")

    data = np.load(f"{RUN}/inputs.npz")
    cpu_lg = np.load(f"{RUN}/cpu_logits_fp32.npy")
    masked_pos, wt_ids = data["masked_pos"], data["wt_ids"]

    from transformers import AutoTokenizer, AutoModelForMaskedLM
    tokenizer = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True, local_files_only=True)
    vocab = tokenizer.get_vocab()

    model = AutoModelForMaskedLM.from_pretrained(CKPT, trust_remote_code=True, local_files_only=True)
    model.eval()
    model.to(DEV)
    torch.npu.synchronize()
    log(f"model on {DEV}, HBM {torch.npu.memory_allocated()/2**20:.0f}MB")

    ids = torch.from_numpy(data["input_ids_masked"]).to(DEV)
    am = torch.from_numpy(data["attention_mask"]).to(DEV)
    ss = torch.from_numpy(data["ss_input_ids"]).to(DEV)

    # CPU masked-top1 for a like-for-like quality column
    hits_cpu = 0
    for j, pos in enumerate(masked_pos.tolist()):
        hits_cpu += int(cpu_lg[0, pos].argmax()) == int(wt_ids[j])
    cpu_top1 = round(hits_cpu / len(masked_pos), 4)

    sets, logits_store = [], {}

    def bench_forward(name, dtype, batch=1, compile_backend=None, notes=""):
        rec = {"id": name, "kind": "forward", "dtype": str(dtype).replace("torch.", ""),
               "batch": batch, "compile_backend": compile_backend, "status": "ok", "notes": notes}
        try:
            m = model
            if dtype != torch.float32:
                m = model.to(dtype)
            else:
                model.to(torch.float32)
            if compile_backend:
                m = torch.compile(m, backend=compile_backend, dynamic=False)
            b_ids = ids.repeat(batch, 1); b_am = am.repeat(batch, 1); b_ss = ss.repeat(batch, 1)
            with torch.no_grad():
                for _ in range(3):
                    out = m(input_ids=b_ids, attention_mask=b_am, ss_input_ids=b_ss)
                torch.npu.synchronize()
                ts = []
                for _ in range(10):
                    t = time.perf_counter()
                    out = m(input_ids=b_ids, attention_mask=b_am, ss_input_ids=b_ss)
                    torch.npu.synchronize()
                    ts.append((time.perf_counter() - t) * 1000.0)
            lg = out.logits.float().cpu().numpy()
            rec.update({"latency": pcts(ts), "peak_hbm_mb": round(torch.npu.max_memory_allocated() / 2**20, 1)})
            if batch == 1:
                prec = precision(cpu_lg, lg, masked_pos, wt_ids, vocab, data["input_ids"])
                prec["masked_top1_recovery_cpu"] = cpu_top1
                rec["precision_vs_cpu_fp32"] = prec
                rec["speedup_vs_cpu_forward_p50"] = round(cpu_fwd_p50 / rec["latency"]["p50_ms"], 3)
                np.save(f"{OPT}/logits_{name}.npy", lg)
            else:
                # same sample replicated -> per-sample equivalence on row 0
                prec = precision(cpu_lg, lg[:1], masked_pos, wt_ids, vocab, data["input_ids"])
                prec["masked_top1_recovery_cpu"] = cpu_top1
                rec["precision_vs_cpu_fp32_row0"] = prec
                rec["per_sample_p50_ms"] = round(rec["latency"]["p50_ms"] / batch, 3)
                rec["throughput_samples_per_s"] = round(1000.0 * batch / rec["latency"]["p50_ms"], 2)
                rec["speedup_vs_cpu_forward_p50"] = round(cpu_fwd_p50 / rec["per_sample_p50_ms"], 3)
            log(f"[{name}] p50={rec['latency']['p50_ms']:.2f}ms "
                f"speedup={rec.get('speedup_vs_cpu_forward_p50')} "
                f"max_abs={rec.get('precision_vs_cpu_fp32', rec.get('precision_vs_cpu_fp32_row0'))['max_abs_diff']:.2e} "
                f"argmax={rec.get('precision_vs_cpu_fp32', rec.get('precision_vs_cpu_fp32_row0'))['argmax_agreement_all_positions']}")
            if dtype != torch.float32 or compile_backend:
                del m
                model.to(torch.float32)
                torch.npu.empty_cache()
        except Exception as e:
            rec["status"] = "failed"
            rec["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
            rec["traceback_tail"] = traceback.format_exc()[-2000:]
            log(f"[{name}] FAILED: {rec['error'][:300]}")
            try:
                model.to(torch.float32); torch.npu.empty_cache()
            except Exception:
                pass
        sets.append(rec)
        return rec

    # ---------------------------------------------------------------- forward sets
    bench_forward("npu_fp32", torch.float32)
    bench_forward("npu_bf16", torch.bfloat16)
    bench_forward("npu_fp16", torch.float16)
    bench_forward("npu_bf16_bs4", torch.bfloat16, batch=4, notes="same PDB replicated x4")
    bench_forward("npu_bf16_bs8", torch.bfloat16, batch=8, notes="same PDB replicated x8")
    bench_forward("npu_bf16_graph", torch.bfloat16, compile_backend="npugraph_ex")
    bench_forward("npu_fp16_graph", torch.float16, compile_backend="npugraph_ex")
    bench_forward("npu_bf16_bs4_graph", torch.bfloat16, batch=4, compile_backend="npugraph_ex")

    # ---------------------------------------------------------------- e2e sets
    _orig_load = torch.load
    torch.load = lambda *a, **k: _orig_load(*a, **{**k, "map_location": "cpu", "weights_only": False})
    from prosst.structure.quantizer import (
        PdbQuantizer, pdb_conventer, predict_sturcture, extract_seq_from_pdb,
    )
    quantizer = PdbQuantizer(structure_vocab_size=2048)
    log("quantizer loaded (CPU)")

    def fwd_npu(m, ids_, am_, ss_):
        with torch.no_grad():
            return m(input_ids=ids_, attention_mask=am_, ss_input_ids=ss_)

    def e2e_run(quant_device, m, reps=5):
        """quantizer(+tokenize) + npu forward; returns latencies in ms."""
        ts = []
        for i in range(1 + reps):
            t = time.perf_counter()
            ss_tok = quantizer(PDB, return_residue_seq=False)
            sq = extract_seq_from_pdb(PDB)
            tk = tokenizer([sq], return_tensors="pt")
            i_d = tk["input_ids"].clone(); i_d[0, masked_pos] = 24
            s_d = torch.tensor([[1, *[int(x) + 3 for x in ss_tok], 2]], dtype=torch.long)
            out = fwd_npu(m, i_d.to(DEV), tk["attention_mask"].to(DEV), s_d.to(DEV))
            torch.npu.synchronize()
            dt = (time.perf_counter() - t) * 1000.0
            if i > 0:
                ts.append(dt)
        return ts

    # e2e: quantizer on CPU, forward NPU bf16
    m = model.to(torch.bfloat16)
    try:
        ts = e2e_run("cpu", m, reps=5)
        lat = pcts(ts)
        sets.append({
            "id": "e2e_npu_bf16", "kind": "e2e", "dtype": "bfloat16", "batch": 1, "status": "ok",
            "config": "PdbQuantizer on CPU + tokenize + ProSST forward on NPU bf16",
            "latency": lat, "speedup_vs_cpu_e2e_p50": round(cpu_e2e_p50 / lat["p50_ms"], 3),
            "notes": "structure quantization remains CPU (numpy subgraph build + sklearn KMeans)",
        })
        log(f"[e2e_npu_bf16] p50={lat['p50_ms']:.0f}ms speedup={sets[-1]['speedup_vs_cpu_e2e_p50']}")
    except Exception as e:
        sets.append({"id": "e2e_npu_bf16", "kind": "e2e", "status": "failed",
                     "error": f"{type(e).__name__}: {str(e)[:1200]}"})
        log(f"[e2e_npu_bf16] FAILED {e}")
    model.to(torch.float32); torch.npu.empty_cache()

    # ------------------------------------------------- e2e: quantizer GVP on NPU
    rec = {"id": "e2e_npu_bf16_qnpu", "kind": "e2e", "dtype": "bfloat16", "batch": 1, "status": "ok",
           "config": "GVP structure-quantizer encoder on NPU + ProSST forward on NPU bf16"}
    try:
        import torch_geometric.utils._scatter as tgsc
        tgsc.WITH_TORCH_SCATTER = False
        import prosst.structure.quantizer as PQ
        import prosst.structure.encoder.gvp as EG
        import prosst.structure.encoder.layer as EL

        def scatter_mean_shim(src, index, dim=0, dim_size=None, out=None):
            if dim_size is None:
                dim_size = int(index.max()) + 1
            shape = [dim_size] + list(src.shape[1:])
            o = torch.zeros(shape, dtype=src.dtype, device=src.device)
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
            arg = torch.zeros([dim_size] + list(src.shape[1:]), dtype=torch.long, device=src.device)
            return o, arg

        for mod in (PQ, EG, EL):
            if hasattr(mod, "scatter_mean"):
                mod.scatter_mean = scatter_mean_shim
            if hasattr(mod, "scatter_add"):
                mod.scatter_add = scatter_add_shim
            if hasattr(mod, "scatter_max"):
                mod.scatter_max = scatter_max_shim
        quantizer.model = quantizer.model.to(DEV)
        quantizer.device = DEV   # predict_sturcture moves the PyG batch to quantizer.device
        log("quantizer GVP encoder -> NPU (scatter shims installed)")
        m = model.to(torch.bfloat16)
        ts = e2e_run("npu", m, reps=5)
        lat = pcts(ts)
        rec.update({"latency": lat, "speedup_vs_cpu_e2e_p50": round(cpu_e2e_p50 / lat["p50_ms"], 3)})
        log(f"[e2e_npu_bf16_qnpu] p50={lat['p50_ms']:.0f}ms speedup={rec['speedup_vs_cpu_e2e_p50']}")
        quantizer.model = quantizer.model.to("cpu")
        model.to(torch.float32); torch.npu.empty_cache()
    except Exception as e:
        rec["status"] = "failed"
        rec["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
        rec["traceback_tail"] = traceback.format_exc()[-2500:]
        log(f"[e2e_npu_bf16_qnpu] FAILED: {str(e)[:300]}")
    sets.append(rec)

    # ---------------------------------------------------------------- assemble
    metrics = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime()),
            "agent": "prosst-migrator", "model": "AI4Protein/ProSST-2048",
            "script": "npu_optimize.py", "device_visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "device_name": torch.npu.get_device_name(0),
            "torch": torch.__version__, "torch_npu": __import__("torch_npu").__version__,
            "transformers": __import__("transformers").__version__,
            "torch_threads": torch.get_num_threads(),
            "warmup": 3, "reps": 10,
            "note": "same frozen inputs as CPU baseline (inputs.npz); shared host, loadavg recorded",
            "host_loadavg": open("/proc/loadavg").read().split()[:3],
        },
        "cpu_baseline_ref": {
            "source": "baseline.json",
            "e2e_p50_ms": cpu_e2e_p50, "e2e_p90_ms": baseline["timing"]["e2e"]["p90_ms"],
            "forward_p50_ms": cpu_fwd_p50, "forward_p90_ms": baseline["timing"]["forward_only"]["p90_ms"],
            "thread_sweep_forward_p50_ms": {k: v["p50_ms"] for k, v in
                                            baseline["timing"]["thread_sweep_forward"].items()},
            "masked_top1_recovery": cpu_top1,
        },
        "optimization_sets": sets,
        "wall_s": round(time.time() - t0, 1),
    }
    with open(f"{OPT}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    open(f"{RUN}/.ok", "w").write("opt")
    log(f"=== DONE {metrics['wall_s']}s -> {OPT}/metrics.json ===")
    for s in sets:
        log(f"  {s['id']:22s} {s['status']:6s} "
            f"p50={s.get('latency',{}).get('p50_ms','-')}ms "
            f"speedup={s.get('speedup_vs_cpu_forward_p50', s.get('speedup_vs_cpu_e2e_p50','-'))} "
            f"{s.get('error','')[:120]}")


if __name__ == "__main__":
    main()
