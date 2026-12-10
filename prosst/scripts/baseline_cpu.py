#!/usr/bin/env python3
"""
ProSST-2048 CPU baseline harness (Phase 1).

Measures, on CPU fp32 with a fixed seed:
  - e2e latency  : PdbQuantizer(pdb) -> residue seq -> tokenize -> masked-LM forward
  - breakdown    : subgraph build / GVP embed + KMeans predict / tokenize / forward
  - forward-only : fixed pre-tokenized inputs, warmup>=2, reps=7 (median, p50, p90)
  - thread sweep : forward latency at torch thread counts {1,4,16,64} to expose
                   shared-host thread-oversubscription pathology
  - logits summary (shape/stats/top-k at masked positions)
  - zero-shot mutation-effect demo from masked-LM logits (ProteinGYM-style score)
Artifacts (consumed later by the NPU alignment script):
  inputs.npz            input_ids / attention_mask / ss_input_ids (exact tensors)
  cpu_logits_fp32.npy   reference logits
  baseline.json         all measurements + summaries

Run:  python baseline_cpu.py <out_dir>
"""
import os, sys, json, time, hashlib, platform
import statistics as stats

import numpy as np
import torch

# ---------------------------------------------------------------- repro setup
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.use_deterministic_algorithms(False)

LAB = "/root/npu-migration-lab"
PDB = f"{LAB}/repos/ProSST/example_data/p1.pdb"
CKPT = f"{LAB}/ckpt/prosst2048"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{LAB}/runs/prosst"
os.makedirs(OUT, exist_ok=True)

# torch>=2.6 defaults weights_only=True; ProSST ships AE.pt saved from CUDA tensors.
_orig_load = torch.load
def _compat_load(*a, **kw):
    kw.setdefault("map_location", "cpu")
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)
torch.load = _compat_load

NT = int(os.environ.get("PROSST_CPU_THREADS", "1"))
torch.set_num_threads(NT)

def pcts(ts_ms):
    s = sorted(ts_ms)
    n = len(s)
    return {
        "n": n,
        "p50_ms": round(stats.median(s), 3),
        "p90_ms": round(s[min(n - 1, int(round(0.9 * (n - 1))))], 3),
        "min_ms": round(s[0], 3),
        "max_ms": round(s[-1], 3),
        "all_ms": [round(x, 3) for x in ts_ms],
        "mean_ms": round(stats.fmean(s), 3),
        "stdev_ms": round(stats.pstdev(s), 3) if n > 1 else 0.0,
    }

def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())

log = lambda *a: print(*a, flush=True)


def main():
    t_start = time.time()
    log(f"=== ProSST CPU baseline | threads={NT} | out={OUT} ===")

    # ---------------------------------------------------------- structure quant
    from prosst.structure.quantizer import (
        PdbQuantizer, pdb_conventer, predict_sturcture, extract_seq_from_pdb,
    )
    t = time.perf_counter()
    quantizer = PdbQuantizer(structure_vocab_size=2048)
    t_qload = time.perf_counter() - t
    log(f"quantizer load: {t_qload:.2f}s")

    # instrumented single call: subgraph build vs embed+KMeans
    t = time.perf_counter()
    data_loader, results = pdb_conventer(
        [PDB], quantizer.subgraph_depth, quantizer.subgraph_interval, quantizer.max_distance
    )
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    st_labels = predict_sturcture(quantizer.model, quantizer.cluster_models, data_loader, quantizer.device)
    t_embed = time.perf_counter() - t
    ss_tokens = list(st_labels.values())[0]
    log(f"quantize breakdown: build={t_build:.2f}s embed+kmeans={t_embed:.2f}s  n={len(ss_tokens)}")

    seq = extract_seq_from_pdb(PDB)
    assert len(seq) == len(ss_tokens), (len(seq), len(ss_tokens))

    # e2e repetitions (quantize + tokenize + forward)
    from transformers import AutoTokenizer, AutoModelForMaskedLM
    tokenizer = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True, local_files_only=True)

    t = time.perf_counter()
    model = AutoModelForMaskedLM.from_pretrained(CKPT, trust_remote_code=True, local_files_only=True)
    model.eval()
    t_mload = time.perf_counter() - t
    n_param = sum(p.numel() for p in model.parameters())
    log(f"model load: {t_mload:.2f}s params={n_param/1e6:.1f}M")

    # ------------------------------------------------------------ fixed inputs
    tok_out = tokenizer([seq], return_tensors="pt")
    input_ids = tok_out["input_ids"]
    attention_mask = tok_out["attention_mask"]
    L = int(input_ids.shape[1])

    # deterministic masked-LM probe: mask 15% of residue positions (seeded)
    n_res = len(seq)
    rs = np.random.RandomState(SEED)
    n_mask = max(1, int(round(0.15 * n_res)))
    masked_pos = np.sort(rs.choice(np.arange(1, L - 1), size=n_mask, replace=False))
    wt_ids = input_ids[0, masked_pos].clone()
    input_ids_masked = input_ids.clone()
    input_ids_masked[0, masked_pos] = 24  # <mask>
    ss_input_ids = torch.tensor([[1, *[int(x) + 3 for x in ss_tokens], 2]], dtype=torch.long)
    assert ss_input_ids.shape == input_ids.shape, (ss_input_ids.shape, input_ids.shape)
    log(f"L={L} n_res={n_res} n_masked={n_mask} ss_max={int(ss_input_ids.max())}")

    np.savez(
        f"{OUT}/inputs.npz",
        input_ids=input_ids.numpy(), attention_mask=attention_mask.numpy(),
        ss_input_ids=ss_input_ids.numpy(), input_ids_masked=input_ids_masked.numpy(),
        masked_pos=masked_pos, wt_ids=wt_ids.numpy(),
    )

    def fwd(ids, mask, ss):
        with torch.no_grad():
            return model(input_ids=ids, attention_mask=mask, ss_input_ids=ss)

    # ------------------------------------------------------- forward-only timing
    fwd_times = []
    for i in range(2):
        fwd(input_ids_masked, attention_mask, ss_input_ids)
    for _ in range(7):
        t = time.perf_counter()
        out = fwd(input_ids_masked, attention_mask, ss_input_ids)
        fwd_times.append((time.perf_counter() - t) * 1000.0)
    logits = out.logits
    fwd_summary = pcts(fwd_times)
    log(f"forward-only p50={fwd_summary['p50_ms']:.1f}ms p90={fwd_summary['p90_ms']:.1f}ms")

    # ------------------------------------------------------------ e2e timing
    e2e_times = []
    for i in range(1 + 5):  # 1 warmup + 5 reps
        t0 = time.perf_counter()
        ss_ = quantizer(PDB, return_residue_seq=False)
        sq = extract_seq_from_pdb(PDB)
        tk = tokenizer([sq], return_tensors="pt")
        ids = tk["input_ids"].clone()
        ids[0, masked_pos] = 24
        _ = fwd(ids, tk["attention_mask"], ss_input_ids)
        dt = (time.perf_counter() - t0) * 1000.0
        if i > 0:
            e2e_times.append(dt)
        log(f"  e2e rep{i}: {dt/1000:.2f}s")
    e2e_summary = pcts(e2e_times)

    # ------------------------------------------------------------- tokenize t
    tok_times = []
    for _ in range(7):
        t = time.perf_counter()
        tokenizer([seq], return_tensors="pt")
        tok_times.append((time.perf_counter() - t) * 1000.0)
    tok_summary = pcts(tok_times)

    # ------------------------------------------------------------ thread sweep
    sweep = {}
    saved_nt = torch.get_num_threads()
    for nt in (1, 4, 16, 64):
        torch.set_num_threads(nt)
        try:
            fwd(input_ids_masked, attention_mask, ss_input_ids)
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                fwd(input_ids_masked, attention_mask, ss_input_ids)
                ts.append((time.perf_counter() - t) * 1000.0)
            sweep[str(nt)] = pcts(ts)
        finally:
            pass
        log(f"threads={nt:3d} forward p50={sweep[str(nt)]['p50_ms']:.1f}ms")
    torch.set_num_threads(saved_nt)

    # ------------------------------------------------------------ logits summary
    lg = logits.float()
    vocab = tokenizer.get_vocab()
    id2aa = {v: k for k, v in vocab.items()}
    argmax_all = lg.argmax(-1)[0].tolist()
    masked_topk, top1_hits = [], 0
    for j, pos in enumerate(masked_pos.tolist()):
        row = lg[0, pos]
        top = torch.topk(row, 5)
        wt = id2aa[int(wt_ids[j])]
        masked_topk.append({
            "pos": int(pos),
            "wt": wt,
            "top5": [[id2aa[int(i)], round(float(s), 4)] for s, i in zip(top.values, top.indices)],
            "top1": id2aa[int(top.indices[0])],
        })
        top1_hits += int(top.indices[0]) == int(wt_ids[j])

    # zero-shot mutation-effect demo: masked-LM delta log-prob at probe positions
    logp = torch.log_softmax(lg[:, 1:-1, :], dim=-1)[0]
    probe_positions = [p for p in np.linspace(2, L - 3, 5).astype(int).tolist()]
    zeroshot = []
    for pos in probe_positions:
        wt = id2aa[int(input_ids[0, pos])]
        row = logp[pos - 1].clone()
        row[int(vocab[wt])] = -1e9
        top = torch.topk(row, 3)
        zeroshot.append({
            "pdb_pos_1based": pos,
            "wt": wt,
            "full_seq|masked_seq_delta": [[id2aa[int(i)], round(float(s - logp[pos - 1, vocab[wt]]), 4)]
                                          for s, i in zip(top.values, top.indices)],
        })

    np.save(f"{OUT}/cpu_logits_fp32.npy", lg.numpy())

    # ---------------------------------------------------------------- assemble
    loadavg = open("/proc/loadavg").read().split()[:3]
    result = {
        "meta": {
            "timestamp": now_iso(),
            "agent": "prosst-migrator",
            "model": "AI4Protein/ProSST-2048",
            "repo": f"{LAB}/repos/ProSST",
            "repo_commit": "57ecaacc01ea3220c8ec0f81750eaf9b4527d104",
            "script": "baseline_cpu.py",
            "seed": SEED,
            "torch_threads": NT,
            "note": "median of 5 e2e / 7 forward reps after warmup; shared host, see host_loadavg",
        },
        "environment": {
            "host": platform.node(),
            "cpu_count": os.cpu_count(),
            "host_loadavg": loadavg,
            "cgroup_cpu_max": open("/sys/fs/cgroup/cpu.max").read().strip()
            if os.path.exists("/sys/fs/cgroup/cpu.max") else None,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_npu": __import__("torch_npu").__version__,
            "transformers": __import__("transformers").__version__,
            "numpy": np.__version__,
            "dtype": "float32",
            "device": "cpu",
            "npu_used": False,
        },
        "model": {
            "num_params_m": round(n_param / 1e6, 2),
            "hidden_size": model.config.hidden_size,
            "num_layers": model.config.num_hidden_layers,
            "num_heads": model.config.num_attention_heads,
            "vocab_size": model.config.vocab_size,
            "ss_vocab_size": model.config.ss_vocab_size,
            "position_embedding_type": model.config.position_embedding_type,
            "pos_att_type": list(model.config.pos_att_type),
            "load_s": round(t_mload, 3),
            "quantizer_load_s": round(t_qload, 3),
        },
        "input": {
            "pdb": PDB,
            "residue_len": n_res,
            "token_len": L,
            "batch": 1,
            "structure_vocab_size": 2048,
            "ss_token_min": int(min(ss_tokens)),
            "ss_token_max": int(max(ss_tokens)),
            "ss_ids_min": int(ss_input_ids.min()),
            "ss_ids_max": int(ss_input_ids.max()),
            "masked_positions": masked_pos.tolist(),
            "n_masked": int(n_mask),
            "masked_wt": [id2aa[int(x)] for x in wt_ids.tolist()],
        },
        "timing": {
            "e2e": {**e2e_summary, "config": f"cpu_fp32_threads{NT}",
                    "includes": "PdbQuantizer(structure quantization) + seq extract + tokenize + forward",
                    "n_warmup": 1, "n_reps": 5},
            "forward_only": {**fwd_summary, "config": f"cpu_fp32_threads{NT}", "n_warmup": 2, "n_reps": 7},
            "tokenize_only": {**tok_summary, "n_reps": 7},
            "quantizer_breakdown_ms": {
                "subgraph_build": round(t_build * 1000, 1),
                "gvp_embed_plus_kmeans": round(t_embed * 1000, 1),
                "note": "single instrumented call at the configured thread count",
            },
            "thread_sweep_forward": sweep,
        },
        "logits": {
            "shape": list(lg.shape),
            "dtype": str(lg.dtype),
            "stats": {
                "min": round(float(lg.min()), 5), "max": round(float(lg.max()), 5),
                "mean": round(float(lg.mean()), 6), "std": round(float(lg.std()), 6),
                "sum": round(float(lg.sum()), 3),
            },
            "argmax_first12": argmax_all[:12],
            "argmax_sample_positions": {str(p): argmax_all[p] for p in (5, 10, 20, 40, 60, 70)},
            "masked_top5": masked_topk,
            "masked_top1_recovery": {
                "n": int(n_mask), "correct": int(top1_hits),
                "rate": round(top1_hits / n_mask, 4),
            },
        },
        "zeroshot": {
            "method": "log_softmax(logits[:,1:-1,:]); delta = logp[mut]-logp[wt] (ProteinGYM zero-shot score form)",
            "probe_positions": zeroshot,
        },
        "artifacts": {
            "inputs_npz": f"{OUT}/inputs.npz",
            "cpu_logits": f"{OUT}/cpu_logits_fp32.npy",
        },
        "wall_s": round(time.time() - t_start, 1),
    }
    with open(f"{OUT}/baseline.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"=== DONE in {result['wall_s']}s -> {OUT}/baseline.json ===")
    log(json.dumps({
        "e2e_p50_s": round(e2e_summary["p50_ms"] / 1000, 3),
        "fwd_p50_ms": fwd_summary["p50_ms"],
        "fwd_p90_ms": fwd_summary["p90_ms"],
        "tok_p50_ms": tok_summary["p50_ms"],
        "masked_top1_rate": result["logits"]["masked_top1_recovery"]["rate"],
    }, indent=2))


if __name__ == "__main__":
    main()
