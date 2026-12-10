#!/usr/bin/env python3
"""
ProSST-2048 Phase 2: NPU (Ascend 910) forward + CPU<->NPU logits alignment.

Consumes the tensors frozen by baseline_cpu.py (inputs.npz) and the CPU fp32
reference logits (cpu_logits_fp32.npy), so the comparison is bit-for-bit on
identical inputs.

For each dtype in {fp32, bf16, fp16}:
  * model.to("npu").to(dtype) (fp32 = baseline device move only)
  * warmup=3, reps=10 -> p50/p90/min latency
  * logits pulled back to CPU, saved as npu_logits_<dtype>.npy
  * alignment vs CPU fp32 reference:
      max/mean abs diff, max/mean rel diff, cosine similarity,
      argmax agreement (all positions), masked-LM top1 recovery,
      zero-shot delta (ProteinGYM form) Spearman correlation
Writes  <out>/migration/align_<dtype>.json  and  align_summary.json

Run: python npu_align.py <out_dir>
"""
import os, sys, json, time, platform, traceback
import numpy as np
import statistics as stats

import torch

RUN = sys.argv[1] if len(sys.argv) > 1 else "/root/npu-migration-lab/runs/prosst"
MIG = f"{RUN}/migration"
os.makedirs(MIG, exist_ok=True)
LAB = "/root/npu-migration-lab"
CKPT = f"{LAB}/ckpt/prosst2048"

log = lambda *a: print(*a, flush=True)

# shared host: torch default 640 threads is pathologically slow (see baseline.json)
torch.set_num_threads(1)
# watchdog: if any op stalls, dump the python stack so the hanging op is visible
try:
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=True)
except Exception:
    pass


def pcts(ts_ms):
    s = sorted(ts_ms); n = len(s)
    return {"n": n, "p50_ms": round(stats.median(s), 3),
            "p90_ms": round(s[min(n - 1, int(round(0.9 * (n - 1))))], 3),
            "min_ms": round(s[0], 3), "max_ms": round(s[-1], 3), "mean_ms": round(stats.fmean(s), 3),
            "all_ms": [round(x, 3) for x in ts_ms]}


def align_metrics(cpu_lg, npu_lg, masked_pos, wt_ids, input_ids, vocab):
    d = np.abs(npu_lg.astype(np.float64) - cpu_lg.astype(np.float64))
    denom = np.maximum(np.abs(cpu_lg.astype(np.float64)), 1e-6)
    rel = d / denom
    cos = float(
        np.dot(cpu_lg.ravel().astype(np.float64), npu_lg.ravel().astype(np.float64))
        / (np.linalg.norm(cpu_lg.ravel().astype(np.float64)) * np.linalg.norm(npu_lg.ravel().astype(np.float64)))
    )
    am_cpu = cpu_lg.argmax(-1); am_npu = npu_lg.argmax(-1)
    agree = float((am_cpu == am_npu).mean())

    id2aa = {v: k for k, v in vocab.items()}
    hits_cpu = hits_npu = 0
    masked_rows = []
    for j, pos in enumerate(masked_pos.tolist()):
        r_c, r_n = cpu_lg[0, pos], npu_lg[0, pos]
        t_c, t_n = int(r_c.argmax()), int(r_n.argmax())
        hits_cpu += t_c == int(wt_ids[j]); hits_npu += t_n == int(wt_ids[j])
        masked_rows.append({
            "pos": int(pos), "wt": id2aa[int(wt_ids[j])],
            "cpu_top1": id2aa[t_c], "npu_top1": id2aa[t_n],
            "cpu_top1_logit": round(float(r_c[t_c]), 4), "npu_top1_logit": round(float(r_n[t_n]), 4),
            "top1_same": t_c == t_n,
        })

    # zero-shot mutation-effect Spearman over the identical probe grid
    from scipy.stats import spearmanr
    L = cpu_lg.shape[1]
    lp_c = cpu_lg[:, 1:-1, :].astype(np.float64)
    lp_n = npu_lg[:, 1:-1, :].astype(np.float64)
    lp_c = lp_c - lp_c.max(-1, keepdims=True); lp_c = lp_c - np.log(np.exp(lp_c).sum(-1, keepdims=True))
    lp_n = lp_n - lp_n.max(-1, keepdims=True); lp_n = lp_n - np.log(np.exp(lp_n).sum(-1, keepdims=True))
    probe_positions = np.linspace(2, L - 3, 5).astype(int).tolist()
    zs_c, zs_n = [], []
    for pos in probe_positions:
        wt = id2aa[int(input_ids[0, pos])]
        wt_id = vocab[wt]
        base_c, base_n = lp_c[0, pos - 1, wt_id], lp_n[0, pos - 1, wt_id]
        for aa, aid in vocab.items():
            if aa == wt or aa in ("<pad>", "<cls>", "<eos>", "<unk>", "<mask>"):
                continue
            zs_c.append(float(lp_c[0, pos - 1, aid] - base_c))
            zs_n.append(float(lp_n[0, pos - 1, aid] - base_n))
    rho = float(spearmanr(zs_c, zs_n).correlation) if len(zs_c) > 2 else None
    zs_max_diff = float(np.max(np.abs(np.array(zs_c) - np.array(zs_n)))) if zs_c else None

    return {
        "max_abs_diff": round(float(d.max()), 6),
        "mean_abs_diff": round(float(d.mean()), 8),
        "max_rel_diff": round(float(rel.max()), 6),
        "mean_rel_diff": round(float(rel.mean()), 8),
        "cosine_similarity": round(cos, 9),
        "argmax_agreement_all_positions": round(agree, 6),
        "argmax_agree_count": int((am_cpu == am_npu).sum()), "argmax_total": int(am_cpu.size),
        "masked_lm": {
            "n": int(len(masked_pos)),
            "cpu_top1_recovery": round(hits_cpu / len(masked_pos), 4),
            "npu_top1_recovery": round(hits_npu / len(masked_pos), 4),
            "per_position": masked_rows,
        },
        "zeroshot_delta": {
            "n_pairs": len(zs_c), "spearman_cpu_vs_npu": round(rho, 6) if rho is not None else None,
            "max_abs_delta_diff": round(zs_max_diff, 6) if zs_max_diff is not None else None,
            "exact_same_top_substitution": None,
        },
    }


def main():
    t0 = time.time()
    log("=== ProSST NPU align ===")
    import torch_npu
    log(f"torch={torch.__version__} torch_npu={torch_npu.__version__} "
        f"npu_avail={torch.npu.is_available()} count={torch.npu.device_count()} "
        f"name={torch.npu.get_device_name(0)}")

    # ---------------------------------------------------------------- canary
    # Shared device is flaky (plog shows ErrCode 507034/507035 vector-core
    # timeout/exception from unrelated procs). Gate every run on a 3-round canary.
    log("canary: matmul + embedding + sync x3")
    try:
        for i in range(3):
            a = torch.randn(256, 256).npu()
            s = (a @ a).sum().item()
            e = torch.nn.Embedding(2051, 768).to("npu:0")
            y = e(torch.randint(0, 2051, (1, 77)).npu()).sum().item()
            log(f"  canary round{i}: matmul_sum={s:.2f} emb_sum={y:.2f}")
        with open(f"{MIG}/canary.json", "w") as f:
            json.dump({"ok": True, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
                       "device_visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES")}, f)
    except Exception as e:
        log(f"CANARY_FAIL {type(e).__name__}: {e}")
        with open(f"{MIG}/canary.json", "w") as f:
            json.dump({"ok": False, "error": f"{type(e).__name__}: {e}",
                       "device_visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES")}, f)
        raise SystemExit(2)

    data = np.load(f"{RUN}/inputs.npz")
    input_ids = torch.from_numpy(data["input_ids"])
    input_ids_masked = torch.from_numpy(data["input_ids_masked"])
    attention_mask = torch.from_numpy(data["attention_mask"])
    ss_input_ids = torch.from_numpy(data["ss_input_ids"])
    masked_pos = data["masked_pos"]; wt_ids = data["wt_ids"]
    cpu_lg = np.load(f"{RUN}/cpu_logits_fp32.npy")
    log(f"inputs: ids={tuple(input_ids.shape)} ss={tuple(ss_input_ids.shape)} cpu_logits={cpu_lg.shape}")

    from transformers import AutoTokenizer, AutoModelForMaskedLM
    tokenizer = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True, local_files_only=True)
    vocab = tokenizer.get_vocab()

    model = AutoModelForMaskedLM.from_pretrained(CKPT, trust_remote_code=True, local_files_only=True)
    model.eval()
    log(f"model cls={type(model).__name__} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    dev = "npu:0"
    t = time.perf_counter()
    model = model.to(dev)
    torch.npu.synchronize()
    log(f"model -> {dev}: {time.perf_counter() - t:.2f}s  (HBM alloc {torch.npu.memory_allocated()/2**20:.0f}MB)")

    ids_d = input_ids_masked.to(dev); am_d = attention_mask.to(dev); ss_d = ss_input_ids.to(dev)

    results = {}
    for dtype_name, tdtype in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        rec = {"dtype": dtype_name, "ok": False}
        log(f"[{dtype_name}] start (warmup=3, reps=10)")
        try:
            m = model
            if tdtype != torch.float32:
                m = model.to(tdtype)
            with torch.no_grad():
                for _ in range(3):
                    out = m(input_ids=ids_d, attention_mask=am_d, ss_input_ids=ss_d)
                torch.npu.synchronize()
                log(f"[{dtype_name}] warmup done, timed loop")
                ts = []
                for _ in range(10):
                    t = time.perf_counter()
                    out = m(input_ids=ids_d, attention_mask=am_d, ss_input_ids=ss_d)
                    torch.npu.synchronize()
                    ts.append((time.perf_counter() - t) * 1000.0)
            npu_lg = out.logits.float().cpu().numpy()
            np.save(f"{MIG}/npu_logits_{dtype_name}.npy", npu_lg)
            tm = pcts(ts)
            rec.update({
                "ok": True, "device": dev, "latency": tm,
                "logits": {"shape": list(npu_lg.shape), "dtype_saved": "float32(cpu cast)",
                           "min": round(float(npu_lg.min()), 5), "max": round(float(npu_lg.max()), 5),
                           "mean": round(float(npu_lg.mean()), 6), "std": round(float(npu_lg.std()), 6)},
                "align_vs_cpu_fp32": align_metrics(cpu_lg, npu_lg, masked_pos, wt_ids,
                                                  data["input_ids"], vocab),
            })
            a = rec["align_vs_cpu_fp32"]
            log(f"[{dtype_name}] p50={tm['p50_ms']:.2f}ms p90={tm['p90_ms']:.2f}ms | "
                f"max_abs={a['max_abs_diff']:.3e} max_rel={a['max_rel_diff']:.3e} "
                f"cos={a['cosine_similarity']:.8f} argmax_agree={a['argmax_agreement_all_positions']:.4f} "
                f"top1={a['masked_lm']['npu_top1_recovery']:.3f} rho={a['zeroshot_delta']['spearman_cpu_vs_npu']}")
            if tdtype != torch.float32:
                del m
                model = model.to(torch.float32)
                torch.npu.empty_cache()
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()[-3000:]
            log(f"[{dtype_name}] FAILED: {rec['error']}")
            try:
                model = model.to(torch.float32)
                torch.npu.empty_cache()
            except Exception:
                pass
        results[dtype_name] = rec
        with open(f"{MIG}/align_{dtype_name}.json", "w") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)

    smi = os.popen("npu-smi info 2>&1 | head -6").read()
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime()),
        "device_visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "device_name": torch.npu.get_device_name(0),
        "torch": torch.__version__, "torch_npu": __import__("torch_npu").__version__,
        "transformers": __import__("transformers").__version__,
        "cann": os.environ.get("ASCEND_TOOLKIT_HOME", "unknown"),
        "input": {"pdb": f"{LAB}/repos/ProSST/example_data/p1.pdb", "L": int(input_ids.shape[1]),
                  "batch": 1, "n_masked": int(len(masked_pos))},
        "cpu_reference": {"config": "cpu_fp32_threads1", "np_logits": f"{RUN}/cpu_logits_fp32.npy"},
        "results": {k: {kk: vv for kk, vv in v.items() if kk in
                        ("ok", "dtype", "latency", "align_vs_cpu_fp32", "logits", "error")}
                    for k, v in results.items()},
        "npu_smi_head": smi,
        "wall_s": round(time.time() - t0, 1),
    }
    with open(f"{MIG}/align_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    open(f"{RUN}/.ok", "w").write("align")
    log(f"=== DONE {summary['wall_s']}s -> {MIG}/align_summary.json ===")
    log(json.dumps({k: {"ok": v["ok"], "p50_ms": v.get("latency", {}).get("p50_ms"),
                        "max_abs": v.get("align_vs_cpu_fp32", {}).get("max_abs_diff"),
                        "argmax": v.get("align_vs_cpu_fp32", {}).get("argmax_agreement_all_positions")}
                    for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
