#!/usr/bin/env python3
"""Unified benchmark runner for the Pocket2Mol CPU->NPU migration.

Modes
-----
episodes    : repeat the full sampling episode N times (warmup + measured),
              report end-to-end / per-step / per-forward latency + validity.
single_step : fixed parent molecule, repeat one ``get_next`` call K times.
              Separates pure model-forward latency from data movement.
validity    : one longer episode, emits SMILES/SDF artifacts + validity stats.

All modes use the exact repo code path (get_init/get_next/AtomComposer/
reconstruct) so CPU and NPU differ only by ``--device``.

IMPORTANT (Ascend import-order workaround)
------------------------------------------
On this host (CANN 9.1.0 / torch_npu 2.10.0.post4 / rdkit 2026.09.1), importing
``rdkit.Chem`` *after* torch_npu has been loaded crashes the process with a
SIGSEGV inside ``rdkit.DataStructs.cDataStructs``.  Importing rdkit first makes
the same combination work.  So rdkit must be imported before torch: keep this
import at the very top of the file.
"""

import rdkit.Chem  # noqa: F401  (must precede torch/torch_npu - see docstring)

import argparse
import json
import os
import sys
import time

import numpy as np
import torch


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--mode", default="episodes",
                   choices=["episodes", "single_step", "validity"])
    p.add_argument("--out", required=True, help="output JSON path")
    p.add_argument("--sdf-dir", default=None, help="optional dir to write SDFs")
    p.add_argument("--num-samples", type=int, default=None)
    p.add_argument("--beam-size", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--runs", type=int, default=7, help="measured repeats")
    p.add_argument("--warmup", type=int, default=1, help="discarded warmup repeats")
    p.add_argument("--repeats", type=int, default=50, help="single_step repeats")
    p.add_argument("--threads", type=int, default=None,
                   help="torch CPU threads (1 for the pinned CPU baseline)")
    p.add_argument("--tag", default="")
    p.add_argument("--notes", default="")
    return p.parse_args()


def main():
    args = _parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from p2m_lab import (
        REPO,
        aggregate_runs,
        build_transforms,
        env_info,
        load_config,
        load_model,
        load_pocket,
        resolve_device,
        sample_once,
        setup_repo,
        sync_device,
        timing_summary,
    )

    if args.threads is not None:
        torch.set_num_threads(args.threads)

    repo = setup_repo()
    device = resolve_device(args.device)
    cfg = load_config(
        num_samples=args.num_samples,
        beam_size=args.beam_size,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    seed = cfg.sample.seed

    t_load0 = time.perf_counter()
    model, ckpt_cfg = load_model(device)
    transform, atom_composer, prot_feat, lig_feat = build_transforms(cfg, model)
    base_data = load_pocket(transform=transform)
    load_ms = (time.perf_counter() - t_load0) * 1e3

    # Record exactly which k-NN implementation is in use.
    import utils.pyg_shim as shim

    result = {
        "tag": args.tag,
        "notes": args.notes,
        "mode": args.mode,
        "env": env_info(device),
        "repo": repo,
        "pyg_impl": shim.backend_info(),
        "pocket": {
            "pdb": os.path.join(repo, "example/4yhj.pdb"),
            "n_protein_atoms": int(len(base_data.protein_pos)),
        },
        "config": {
            "seed": seed,
            "num_samples": int(cfg.sample.num_samples),
            "beam_size": int(cfg.sample.beam_size),
            "max_steps": int(cfg.sample.max_steps),
            "threshold": {k: float(v) for k, v in cfg.sample.threshold.items()},
            "threads": args.threads,
        },
        "model_build_ms": round(load_ms, 3),
    }

    if args.mode in ("episodes", "validity"):
        runs = []
        total = args.warmup + args.runs if args.mode == "episodes" else 1
        for i in range(total):
            r = sample_once(model, atom_composer, base_data, cfg, device, seed)
            r["run_index"] = i
            r["is_warmup"] = i < args.warmup if args.mode == "episodes" else False
            runs.append(r)
            print(
                f"[run {i + 1}/{total}] total={r['total_ms']:.1f}ms "
                f"fwd_p50={r['forward_ms'].get('p50')} fwd_p90={r['forward_ms'].get('p90')} "
                f"finished={r['finished']} failed={r['failed']} dup={r['duplicate']} "
                f"valid={r['validity_rate']}",
                flush=True,
            )
        result["episodes"] = {
            "all_runs": runs,
            "summary": aggregate_runs(runs, warmup_runs=args.warmup
                                      if args.mode == "episodes" else 0),
        }
        if args.sdf_dir:
            from rdkit import Chem

            os.makedirs(args.sdf_dir, exist_ok=True)
            last = runs[-1]
            for j, mol in enumerate(last["molecules"]):
                try:
                    from rdkit.Chem import AllChem

                    mol_obj = Chem.MolFromSmiles(mol["smiles"].replace("+", "+"))
                    if mol_obj is not None:
                        Chem.MolToMolFile(mol_obj, os.path.join(args.sdf_dir, f"{j}.sdf"))
                except Exception as e:  # pragma: no cover
                    print(f"warn: sdf write failed for {j}: {e}")
            with open(os.path.join(args.sdf_dir, "SMILES.txt"), "w") as f:
                for mol in last["molecules"]:
                    f.write(mol["smiles"] + "\n")

    elif args.mode == "single_step":
        # Fixed parent molecule: run get_init once, take one candidate, then
        # time get_next on exactly the same input object.
        import copy

        from sample import get_init, get_next
        from utils.misc import seed_all
        from utils.transforms import transform_data

        seed_all(seed)
        data0 = transform_data(copy.deepcopy(base_data), atom_composer)
        init_list = get_init(data0.to(device), model=model, transform=atom_composer,
                             threshold=cfg.sample.threshold)
        parent = copy.deepcopy(init_list[0]).to(device)

        move_ms, fwd_ms, total_ms = [], [], []
        for _ in range(args.repeats):
            seed_all(seed)
            sync_device(device)
            t0 = time.perf_counter()
            parent_dev = parent.to(device)
            sync_device(device)
            t1 = time.perf_counter()
            _ = get_next(parent_dev, model=model, transform=atom_composer,
                         threshold=cfg.sample.threshold)
            sync_device(device)
            t2 = time.perf_counter()
            move_ms.append((t1 - t0) * 1e3)
            total_ms.append((t2 - t0) * 1e3)
            fwd_ms.append((t2 - t1) * 1e3)
        result["single_step"] = {
            "repeats": args.repeats,
            "n_protein_atoms": int(len(parent.protein_pos)),
            "n_ligand_ctx_atoms": int(len(parent.ligand_context_pos)),
            "parent_device": str(parent.ligand_context_pos.device),
            "move_ms": timing_summary(move_ms),
            "get_next_ms": timing_summary(fwd_ms),
            "total_ms": timing_summary(total_ms),
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {args.out}")
    if "episodes" in result:
        print(json.dumps(result["episodes"]["summary"], indent=2))
    if "single_step" in result:
        print(json.dumps(result["single_step"], indent=2))


if __name__ == "__main__":
    main()
