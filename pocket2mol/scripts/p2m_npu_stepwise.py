#!/usr/bin/env python3
"""Module-by-module NPU checkpoint probe for Pocket2Mol's first forward.

Mirrors models/maskfill.py::sample_init but calls every sub-module explicitly and
synchronises after each one, so an async "vector core timeout" can be attributed
to a concrete stage (the generic traceback only points at a later .to()).

Usage: python3 p2m_npu_stepwise.py [device_index]
"""

import rdkit.Chem  # noqa: F401  (import-order workaround: must precede torch_npu)

import os
import sys
import time

import torch

REPO = "/root/npu-migration-lab/repos/Pocket2Mol"
sys.path.insert(0, REPO)
sys.path.insert(0, "/root/npu-migration-lab/runs/pocket2mol/scripts")
os.chdir(REPO)

from p2m_lab import build_transforms, load_config, load_model, load_pocket  # noqa: E402

DEV = int(sys.argv[1]) if len(sys.argv) > 1 else 0


def sync(msg, t0=None):
    torch.npu.synchronize()
    extra = f" ({(time.perf_counter() - t0) * 1e3:.1f} ms)" if t0 else ""
    print(f"[npu] {msg} OK{extra}", flush=True)


def main():
    dev = torch.device(f"npu:{DEV}")
    torch.npu.set_device(dev)
    print("visible devices:", torch.npu.device_count(), "device:", dev,
          "name:", torch.npu.get_device_name(dev), flush=True)
    model, _ = load_model(dev)
    cfg = load_config(num_samples=1, beam_size=1, max_steps=1)
    transform, atom_composer, _, _ = build_transforms(cfg, model)
    data = load_pocket(transform=transform)
    from utils.transforms import transform_data

    d = transform_data(data, atom_composer)
    d = d.to(dev)
    sync("data.to(npu)", t0=time.perf_counter())

    from models.common import embed_compose

    compose_feature = d.compose_feature.float()
    compose_pos = d.compose_pos
    idx_protein = d.idx_protein_in_compose
    idx_ligand = torch.empty(0, dtype=torch.long, device=dev)
    print("N_compose:", compose_pos.size(0), "N_protein:", idx_protein.numel(),
          "E_knn:", d.compose_knn_edge_index.size(1), flush=True)

    t = time.perf_counter()
    h = embed_compose(compose_feature, compose_pos, idx_ligand, idx_protein,
                      model.ligand_atom_emb, model.protein_atom_emb, model.emb_dim)
    sync("embed_compose", t)

    t = time.perf_counter()
    h = model.encoder(node_attr=h, pos=compose_pos,
                      edge_index=d.compose_knn_edge_index,
                      edge_feature=d.compose_knn_edge_feature)
    sync("encoder (6 x AttentionInteractionBlockVN)", t)

    t = time.perf_counter()
    y_frontier = model.frontier_pred(h, idx_protein)[:, 0]
    sync("frontier_pred", t)

    t = time.perf_counter()
    idx_focal = torch.arange(idx_protein.numel(), device=dev)
    rel_mu, abs_mu, sigma, pi = model.pos_predictor(h, idx_focal, compose_pos)
    sync("pos_predictor", t)

    t = time.perf_counter()
    pos_generated = model.pos_predictor.get_maximum(abs_mu, sigma, pi).reshape(-1, 3)
    pdf = model.pos_predictor.get_mdn_probability(
        mu=torch.repeat_interleave(abs_mu, 3, dim=0),
        sigma=torch.repeat_interleave(sigma, 3, dim=0),
        pi=torch.repeat_interleave(pi, 3, dim=0),
        pos_target=pos_generated)
    sync("mdn probability", t)
    print("n_query:", pos_generated.size(0), flush=True)

    # field / element prediction path (uses knn(x=compose, y=query) + scatter_add)
    t = time.perf_counter()
    from utils.pyg_shim import knn

    q_knn = knn(x=compose_pos, y=pos_generated, k=model.config.field.knn)
    sync("knn(compose, query)", t)
    print("q_knn:", tuple(q_knn.shape), "max row:", int(q_knn[0].max()),
          "< n_query:", pos_generated.size(0), flush=True)

    t = time.perf_counter()
    y_pred, _ = model.field(
        pos_query=pos_generated, edge_index_query=[], pos_compose=compose_pos,
        node_attr_compose=h, edge_index_q_cps_knn=q_knn)
    sync("field.forward (element)", t)
    print("y_pred:", tuple(y_pred.shape), flush=True)
    print("ALL STAGES OK", flush=True)


if __name__ == "__main__":
    main()
