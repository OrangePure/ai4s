#!/usr/bin/env python3
"""1) Validate utils/scatter_shim.py against torch_scatter on CPU (torch_scatter
   CPU kernels work, so it is a true reference).
2) Localise the NaN that appears in the first sampling step via module hooks.

Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 (pure CPU) for the speed of iteration.
"""

import os
import sys

import rdkit.Chem  # noqa: F401

import torch

REPO = "/root/npu-migration-lab/repos/Pocket2Mol"
sys.path.insert(0, REPO)
sys.path.insert(0, "/root/npu-migration-lab/runs/pocket2mol/scripts")
os.chdir(REPO)

torch.set_num_threads(4)


def compare(name, got, ref):
    ok = torch.allclose(got, ref, atol=1e-6, rtol=1e-6)
    print(f"  {name}: allclose={ok} max_abs={(got - ref).abs().max().item():.3e}",
          flush=True)
    return ok


def part1():
    print("=== scatter_shim vs torch_scatter (CPU reference) ===", flush=True)
    from torch_scatter import (
        scatter_add as ts_scatter_add,
        scatter_mean as ts_scatter_mean,
        scatter_softmax as ts_scatter_softmax,
        scatter_sum as ts_scatter_sum,
        scatter_max as ts_scatter_max,
    )
    from utils.scatter_shim import (
        scatter_add,
        scatter_max,
        scatter_mean,
        scatter_softmax,
        scatter_sum,
    )

    torch.manual_seed(0)
    n, dim_size, heads = 500, 37, 4
    idx = torch.randint(0, dim_size, (n,))
    # ensure every group is non-empty for mean/softmax comparability
    idx[:dim_size] = torch.arange(dim_size)
    src = torch.randn(n, heads)
    ok = True
    ok &= compare("scatter_add", scatter_add(src, idx, dim=0, dim_size=dim_size),
                  ts_scatter_add(src, idx, dim=0, dim_size=dim_size))
    ok &= compare("scatter_sum", scatter_sum(src, idx, dim=0, dim_size=dim_size),
                  ts_scatter_sum(src, idx, dim=0, dim_size=dim_size))
    ok &= compare("scatter_mean", scatter_mean(src, idx, dim=0, dim_size=dim_size),
                  ts_scatter_mean(src, idx, dim=0, dim_size=dim_size))
    ok &= compare("scatter_softmax", scatter_softmax(src, idx, dim=0),
                  ts_scatter_softmax(src, idx, dim=0))
    v1, _ = scatter_max(src, idx, dim=0, dim_size=dim_size)
    v2, _ = ts_scatter_max(src, idx, dim=0, dim_size=dim_size)
    ok &= compare("scatter_max", v1, v2)
    # Regression: wide dynamic range across groups (global-max shift would
    # underflow the low groups to 0/0 = NaN here).
    src_wide = torch.randn(n, heads) * 1000.0
    src_wide[0] = 1e6
    ok &= compare("scatter_softmax_wide_range",
                  scatter_softmax(src_wide, idx, dim=0),
                  ts_scatter_softmax(src_wide, idx, dim=0))
    # 3D (vector features) case
    src3 = torch.randn(n, heads, 3)
    ok &= compare("scatter_add_3d", scatter_add(src3, idx, dim=0, dim_size=dim_size),
                  ts_scatter_add(src3, idx, dim=0, dim_size=dim_size))
    return ok


def part2():
    print("=== NaN localisation in first get_next (CPU) ===", flush=True)
    from models.maskfill import MaskFillModelVN
    from sample import get_init, get_next
    from utils.misc import seed_all
    from utils.transforms import transform_data

    from p2m_lab import build_transforms, load_config, load_model, load_pocket

    dev = torch.device("cpu")
    model, _ = load_model(dev)
    cfg = load_config(num_samples=2, beam_size=2, max_steps=2)
    transform, atom_composer, _, _ = build_transforms(cfg, model)
    base = load_pocket(transform=transform)
    seed_all(cfg.sample.seed)
    data0 = transform_data(base, atom_composer)
    init_list = get_init(data0.to(dev), model=model, transform=atom_composer,
                         threshold=cfg.sample.threshold)
    print("init candidates:", len(init_list), flush=True)
    parent = init_list[0]

    reports = {}

    def hook(name):
        def fn(mod, inp, out):
            tensors = []
            if isinstance(out, torch.Tensor):
                tensors = [out]
            elif isinstance(out, (list, tuple)):
                tensors = [t for t in out if isinstance(t, torch.Tensor)]
            for t in tensors:
                if t.is_floating_point() and torch.isnan(t).any():
                    reports[name] = f"NaN in out shape {tuple(t.shape)}"
                    print(f"  !! NaN at {name}: shape {tuple(t.shape)}", flush=True)
                    return
        return fn

    for name, mod in [
        ("encoder", model.encoder),
        ("frontier_pred", model.frontier_pred),
        ("pos_predictor", model.pos_predictor),
        ("field", model.field),
        ("msg_module", model.field.message_module),
        ("edge_feat", model.field.edge_feat),
        ("edge_pred", model.field.edge_pred),
        ("edge_atten", model.field.edge_atten),
        ("atten_bias", model.field.edge_atten.atten_bias_lin),
        ("classifier", model.field.classifier),
    ]:
        mod.register_forward_hook(hook(name))

    data_next_list = get_next(parent.to(dev), model=model, transform=atom_composer,
                              threshold=cfg.sample.threshold)
    print("next candidates:", len(data_next_list), flush=True)
    print("NaN modules:", reports, flush=True)
    return reports


if __name__ == "__main__":
    ok = part1()
    print("SCATTER_SHIM_OK:", ok, flush=True)
    part2()
