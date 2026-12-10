#!/bin/bash
# Verify utils/pyg_shim.py against an independent brute-force reference and
# check CPU<->NPU consistency of the shim itself.
# Usage: bash verify_shim.sh [cpu|npu]
set -e
DEV="${1:-cpu}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-12}"
cd /root/npu-migration-lab/repos/Pocket2Mol
OUT=/root/npu-migration-lab/runs/pocket2mol/migration/logs
mkdir -p "$OUT"
timeout 600 python -u - "$DEV" <<'PY' 2>&1 | tee "$OUT/verify_shim.log"
import json, sys, time, torch
import numpy as np
sys.path.insert(0, '/root/npu-migration-lab/repos/Pocket2Mol')
from utils.pyg_shim import knn, knn_graph, radius, backend_info

dev_name = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
if dev_name.startswith('npu'):
    import torch_npu  # noqa
dev = torch.device(dev_name)
res = {'device': str(dev), 'backend': backend_info(), 'tests': {}}
print('device:', dev, 'torch:', torch.__version__, flush=True)

def brute_knn(x, y, k):
    """Independent O(N^2) reference: for each query in y, indices of k nearest x."""
    d = torch.cdist(y.double(), x.double())
    return torch.argsort(d, dim=1, stable=True)[:, :k]

def brute_graph(x, k):
    """PyG knn_graph(loop=False) reference: per centre, k nearest others by distance."""
    d = torch.cdist(x.double(), x.double())
    d.fill_diagonal_(float('inf'))
    return torch.argsort(d, dim=1, stable=True)[:, :k]

torch.manual_seed(0)
N, M = 137, 41
xp = torch.randn(N, 3, dtype=torch.float32) * 5
yq = torch.randn(M, 3, dtype=torch.float32) * 5

# ---- knn: row indexes y (query), col indexes x (ref) ----
for k in (1, 8, 32, 48):
    t = time.perf_counter()
    ei = knn(xp.to(dev), yq.to(dev), k)
    ei_c = ei.cpu()
    ref = brute_knn(xp, yq, min(k, N))
    rows_ok = bool(torch.equal(ei_c[0], torch.arange(M).repeat_interleave(min(k, N))))
    got = ei_c[1].view(M, -1)
    res['tests'][f'knn_k{k}'] = {
        'shape': list(ei_c.shape),
        'row_is_query_index': rows_ok,
        'ref_index_exact_order_match': bool(torch.equal(got.cpu(), ref)),
        'ref_index_same_sets': bool(all(
            set(got[j].tolist()) == set(ref[j].tolist()) for j in range(M))),
        'elapsed_ms': round((time.perf_counter() - t) * 1e3, 3),
    }
    print('knn k=%d' % k, res['tests'][f'knn_k{k}'], flush=True)

# ---- knn_graph: self-loops removed, k neighbours per centre ----
for flow in ('target_to_source', 'source_to_target'):
    kg = knn_graph(xp.to(dev), 8, flow=flow).cpu()
    centre, nbr = (kg[0], kg[1]) if flow == 'target_to_source' else (kg[1], kg[0])
    ref = brute_graph(xp, 8)
    per_centre = [nbr[centre == i].tolist() for i in range(N)]
    res['tests'][f'knn_graph_{flow}'] = {
        'shape': list(kg.shape),
        'no_self_loops': bool((kg[0] != kg[1]).all()),
        'degree_min': int(torch.bincount(centre, minlength=N).min()),
        'degree_max': int(torch.bincount(centre, minlength=N).max()),
        'neighbour_sets_match_bruteforce': bool(all(
            set(per_centre[i]) == set(ref[i].tolist()) for i in range(N))),
    }
    print('knn_graph flow=%s' % flow, res['tests'][f'knn_graph_{flow}'], flush=True)

kg_t2s = knn_graph(xp.to(dev), 8, flow='target_to_source').cpu()
kg_s2t = knn_graph(xp.to(dev), 8, flow='source_to_target').cpu()
res['tests']['knn_graph_flow_relation'] = {
    'source_to_target_is_flip_of_target_to_source': bool(torch.equal(kg_s2t, kg_t2s.flip(0))),
}

# ---- radius: row indexes y, col indexes x ----
def brute_radius(x, y, r, mmax=32):
    d = torch.cdist(y.double(), x.double())
    out = []
    for j in range(y.size(0)):
        idx = torch.nonzero(d[j] <= r).flatten()
        idx = idx[torch.argsort(d[j][idx], stable=True)][:mmax]
        out.append(idx)
    return out

for r in (1.5, 3.0):
    ei = radius(xp.to(dev), yq.to(dev), r).cpu()
    ref = brute_radius(xp, yq, r)
    got = [ei[1][ei[0] == j].tolist() for j in range(M)]
    res['tests'][f'radius_r{r}'] = {
        'shape': list(ei.shape),
        'matches_bruteforce': bool(got == [x.tolist() for x in ref]),
        'max_neighbours': int(max((len(g) for g in got), default=0)),
    }
    print('radius r=%s' % r, res['tests'][f'radius_r{r}'], flush=True)

res['tests']['empty'] = {
    'knn_empty': list(knn(torch.zeros(0, 3), yq.to(dev), 4).shape),
    'radius_empty': list(radius(torch.zeros(0, 3), yq.to(dev), 1.0).shape),
    'knn_graph_empty': list(knn_graph(torch.zeros(0, 3), 4).shape),
}

if dev.type != 'cpu':
    ei_cpu = knn(xp, yq, 8)
    ei_dev = knn(xp.to(dev), yq.to(dev), 8).cpu()
    kg_cpu = knn_graph(xp, 8, flow='target_to_source')
    kg_dev = knn_graph(xp.to(dev), 8, flow='target_to_source').cpu()
    rg_cpu = radius(xp, yq, 3.0)
    rg_dev = radius(xp.to(dev), yq.to(dev), 3.0).cpu()
    res['tests']['cpu_npu_consistency'] = {
        'knn_same_indices': bool(torch.equal(ei_cpu, ei_dev)),
        'knn_graph_same_indices': bool(torch.equal(kg_cpu, kg_dev)),
        'radius_same_indices': bool(torch.equal(rg_cpu, rg_dev)),
    }
    print('cpu<->npu consistency', res['tests']['cpu_npu_consistency'], flush=True)

try:
    from torch_geometric.nn import knn as pyg_knn
    pyg_knn(xp, yq, 8)
    res['pyg_stock'] = 'available'
except Exception as e:
    res['pyg_stock'] = f'{type(e).__name__}: {e}'

out = f"/root/npu-migration-lab/runs/pocket2mol/migration/logs/verify_shim_{dev.type}.json"
with open(out, 'w') as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2), flush=True)
print('WROTE', out, flush=True)
PY
