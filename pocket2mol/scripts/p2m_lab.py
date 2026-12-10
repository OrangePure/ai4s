"""Shared utilities for the Pocket2Mol CPU->Ascend NPU migration lab.

Everything here is device-agnostic: the *same* code path runs on CPU (reference
baseline) and on Ascend NPU (torch_npu).  Device selection is explicit so the
only difference between a CPU run and an NPU run is the ``--device`` flag.

The sampling loop is a faithful copy of ``sample_for_pdb.py`` / ``sample.py``
(same repo functions: get_init / get_next / logp_to_rank_prob / threshold
handling / validity checks), with timing hooks added so that we can report:
  * end-to-end sampling wall time
  * per global step wall time
  * per model-forward wall time
"""

import copy
import json
import os
import random
import statistics
import sys
import time

import numpy as np
import torch

REPO = os.environ.get("P2M_REPO", "/root/npu-migration-lab/repos/Pocket2Mol")
CKPT = os.environ.get(
    "P2M_CKPT",
    "/root/npu-migration-lab/ckpt/pocket2mol/ckpt/pretrained_Pocket2Mol.pt",
)
CONFIG = os.path.join(REPO, "configs/sample_for_pdb.yml")
PDB = os.path.join(REPO, "example/4yhj.pdb")
CENTER = [32.0, 28.0, 36.0]
BBOX_SIZE = 23.0


# --------------------------------------------------------------------------- #
# environment / device
# --------------------------------------------------------------------------- #
def setup_repo(use_repo=REPO):
    """Make the Pocket2Mol repo importable and make it the cwd."""
    if use_repo not in sys.path:
        sys.path.insert(0, use_repo)
    os.chdir(use_repo)
    return use_repo


def resolve_device(name):
    """Resolve 'cpu' / 'npu[:N]' / 'cuda[:N]' / 'auto' into a torch.device."""
    name = (name or "cpu").strip().lower()
    if name == "auto":
        try:
            import torch_npu  # noqa: F401

            if torch.npu.is_available():
                return torch.device("npu:0")
        except Exception:
            pass
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    if name.startswith("npu"):
        import torch_npu  # noqa: F401  (registers the 'npu' backend)
    return torch.device(name)


def sync_device(device):
    if device.type == "npu":
        torch.npu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def env_info(device):
    import platform

    info = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "device_type": device.type,
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch_geometric

        info["torch_geometric"] = torch_geometric.__version__
    except Exception:
        pass
    try:
        import rdkit

        info["rdkit"] = rdkit.__version__
    except Exception:
        pass
    if device.type == "npu":
        import torch_npu

        info["torch_npu"] = torch_npu.__version__
        info["npu_device_name"] = torch.npu.get_device_name(device)
        info["ascend_rt_visible_devices"] = os.environ.get(
            "ASCEND_RT_VISIBLE_DEVICES", "unset"
        )
        info["npu_device_count"] = torch.npu.device_count()
        try:
            info["cann_version"] = torch_npu.version.cann_version
        except Exception:
            pass
    return info


# --------------------------------------------------------------------------- #
# timing helpers
# --------------------------------------------------------------------------- #
def pct(values, q):
    """Percentile with linear interpolation (numpy-free is not needed here)."""
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def timing_summary(values_ms):
    if not values_ms:
        return {"n": 0}
    return {
        "n": len(values_ms),
        "min": round(float(min(values_ms)), 3),
        "p50": round(pct(values_ms, 50), 3),
        "p90": round(pct(values_ms, 90), 3),
        "mean": round(float(statistics.mean(values_ms)), 3),
        "max": round(float(max(values_ms)), 3),
    }


# --------------------------------------------------------------------------- #
# data / model construction
# --------------------------------------------------------------------------- #
def load_pocket(pdb_path=PDB, center=CENTER, bbox_size=BBOX_SIZE, transform=None):
    """Featurise one pocket (CPU tensors), mirroring sample_for_pdb.py."""
    from sample_for_pdb import pdb_to_pocket_data

    data = pdb_to_pocket_data(pdb_path, center, bbox_size)
    if transform is not None:
        data = transform(data)
    return data


def build_transforms(cfg, model):
    from utils.transforms import (
        AtomComposer,
        ContrastiveSample,
        FeaturizeLigandAtom,
        FeaturizeProteinAtom,
        LigandCountNeighbors,
        LigandMaskAll,
        RefineData,
        Compose,
    )

    protein_featurizer = FeaturizeProteinAtom()
    ligand_featurizer = FeaturizeLigandAtom()
    masking = LigandMaskAll()
    transform = Compose(
        [
            RefineData(),
            LigandCountNeighbors(),
            protein_featurizer,
            ligand_featurizer,
            masking,
        ]
    )
    atom_composer = AtomComposer(
        protein_featurizer.feature_dim,
        ligand_featurizer.feature_dim,
        model.config.encoder.knn,
    )
    return transform, atom_composer, protein_featurizer, ligand_featurizer


def load_model(device, ckpt_path=CKPT):
    from models.maskfill import MaskFillModelVN
    from utils.transforms import ContrastiveSample, FeaturizeLigandAtom, FeaturizeProteinAtom

    protein_featurizer = FeaturizeProteinAtom()
    ligand_featurizer = FeaturizeLigandAtom()
    contrastive_sampler = ContrastiveSample(num_real=0, num_fake=0)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MaskFillModelVN(
        ckpt["config"].model,
        num_classes=contrastive_sampler.num_elements,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        num_bond_types=3,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["config"]


def load_config(num_samples=None, beam_size=None, max_steps=None, seed=None,
                 config_path=CONFIG):
    from utils.misc import load_config as _load

    cfg = _load(config_path)
    if num_samples is not None:
        cfg.sample.num_samples = num_samples
    if beam_size is not None:
        cfg.sample.beam_size = beam_size
    if max_steps is not None:
        cfg.sample.max_steps = max_steps
    if seed is not None:
        cfg.sample.seed = seed
    return cfg


# --------------------------------------------------------------------------- #
# sampling loop (faithful copy of sample_for_pdb.py, instrumented)
# --------------------------------------------------------------------------- #
def sample_once(model, atom_composer, base_data, cfg, device, seed,
                max_steps_override=None, collect_smiles=True):
    """Run one full sampling episode; returns metrics + molecules.

    Mirrors the reference loop in ``sample_for_pdb.py`` (same helpers, same
    thresholds, same validity classification), adding timing instrumentation.
    """
    from easydict import EasyDict
    from rdkit import Chem

    from sample import (
        STATUS_FINISHED,
        STATUS_RUNNING,
        get_init,
        get_next,
        logp_to_rank_prob,
    )
    from utils.misc import seed_all
    from utils.reconstruct import MolReconsError, reconstruct_from_generated_with_edges
    from utils.transforms import transform_data

    seed_all(seed)

    threshold = EasyDict(copy.deepcopy(cfg.sample.threshold))
    num_samples = cfg.sample.num_samples
    beam_size = cfg.sample.beam_size
    max_steps = max_steps_override if max_steps_override is not None else cfg.sample.max_steps

    pool = EasyDict(
        queue=[],
        failed=[],
        finished=[],
        duplicate=[],
        smiles=set(),
    )

    fwd_ms = []
    step_ms = []
    n_recons_error = 0
    n_fragments = 0

    data0 = transform_data(copy.deepcopy(base_data), atom_composer)

    sync_device(device)
    t_start = time.perf_counter()

    # ---- initialisation ----
    t0 = time.perf_counter()
    init_list = get_init(data0.to(device), model=model, transform=atom_composer,
                         threshold=threshold)
    sync_device(device)
    init_ms = (time.perf_counter() - t0) * 1e3
    pool.queue = init_list
    if len(pool.queue) > beam_size:
        pool.queue = init_list[:beam_size]

    global_step = 0
    terminated = "max_steps"
    while len(pool.finished) < num_samples:
        global_step += 1
        if global_step > max_steps:
            break
        t_step = time.perf_counter()
        queue_tmp = []
        for data in pool.queue:
            t_fwd = time.perf_counter()
            data_next_list = get_next(
                data.to(device), model=model, transform=atom_composer, threshold=threshold
            )
            fwd_ms.append((time.perf_counter() - t_fwd) * 1e3)
            for data_next in data_next_list:
                if data_next.status == STATUS_FINISHED:
                    try:
                        rdmol = reconstruct_from_generated_with_edges(data_next)
                        data_next.rdmol = rdmol
                        mol = Chem.MolFromSmiles(Chem.MolToSmiles(rdmol))
                        smiles = Chem.MolToSmiles(mol)
                        data_next.smiles = smiles
                        if smiles in pool.smiles:
                            pool.duplicate.append(data_next)
                        elif "." in smiles:
                            n_fragments += 1
                            pool.failed.append(data_next)
                        else:
                            pool.finished.append(data_next)
                            pool.smiles.add(smiles)
                    except MolReconsError:
                        n_recons_error += 1
                        pool.failed.append(data_next)
                elif data_next.status == STATUS_RUNNING:
                    queue_tmp.append(data_next)

        if len(queue_tmp) == 0:
            step_ms.append((time.perf_counter() - t_step) * 1e3)
            terminated = "no_running_candidates"
            break
        prob = logp_to_rank_prob(np.array([p.average_logp[2:] for p in queue_tmp]))
        n_tmp = len(queue_tmp)
        next_idx = np.random.choice(
            np.arange(n_tmp), p=prob, size=min(beam_size, n_tmp), replace=False
        )
        pool.queue = [queue_tmp[idx] for idx in next_idx]
        step_ms.append((time.perf_counter() - t_step) * 1e3)

    sync_device(device)
    total_ms = (time.perf_counter() - t_start) * 1e3

    molecules = []
    if collect_smiles:
        for d in pool.finished:
            molecules.append(
                {
                    "smiles": d.smiles,
                    "n_atoms": int(len(d.ligand_context_pos)),
                    "average_logp": [float(x) for x in np.asarray(d.average_logp)],
                }
            )

    n_considered = len(pool.finished) + len(pool.failed) + len(pool.duplicate)
    completed = len(pool.finished) >= num_samples
    return {
        "seed": seed,
        "total_ms": round(total_ms, 3),
        "init_ms": round(init_ms, 3),
        "n_steps_executed": len(step_ms),
        "terminated_reason": ("target_reached" if completed else
                              ("max_steps" if len(step_ms) >= max_steps else terminated)),
        "n_forwards": len(fwd_ms),
        "forward_ms": timing_summary(fwd_ms),
        "step_ms": timing_summary(step_ms),
        "finished": len(pool.finished),
        "failed": len(pool.failed),
        "failed_reconstruction": n_recons_error,
        "failed_fragments": n_fragments,
        "duplicate": len(pool.duplicate),
        "validity_rate": round(len(pool.finished) / n_considered, 4) if n_considered else 0.0,
        "molecules": molecules,
    }


def aggregate_runs(runs, warmup_runs=0):
    """Aggregate repeated episodes: median/p50/p90 of end-to-end and per-forward."""
    measured = runs[warmup_runs:] if warmup_runs else runs
    totals = [r["total_ms"] for r in measured]
    fwd_p50 = [r["forward_ms"].get("p50", float("nan")) for r in measured]
    fwd_p90 = [r["forward_ms"].get("p90", float("nan")) for r in measured]
    valid = [r["validity_rate"] for r in measured]
    return {
        "n_runs_measured": len(measured),
        "n_runs_warmup": warmup_runs,
        "total_ms": timing_summary(totals),
        "forward_ms_p50_per_run": [round(x, 3) for x in fwd_p50],
        "forward_ms_p90_per_run": [round(x, 3) for x in fwd_p90],
        "validity_rate_median": round(float(np.median(valid)), 4),
        "per_run": [
            {k: v for k, v in r.items() if k != "molecules"} for r in measured
        ],
    }
