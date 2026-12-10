#!/bin/bash
cd /root/npu-migration-lab/runs/pocket2mol/scripts
python3 aggregate_metrics.py 2>&1 | tail -3
echo "===== baseline.json summary ====="
python3 - <<'PY'
import json
b = json.load(open('/root/npu-migration-lab/runs/pocket2mol/baseline.json'))
print("config:", json.dumps(b.get('config')))
for k in ('cpu', 'npu'):
    e = b[k]['end_to_end']
    print(k, 'episode p50/p90 ms:', e['total_ms']['p50'], '/', e['total_ms']['p90'],
          '| fwd p50 per-run:', e['forward_p50_per_run'])
    ss = b[k]['single_step']
    if ss:
        print(' ', k, 'single_step get_next p50/p90:', ss['get_next_ms']['p50'], '/', ss['get_next_ms']['p90'])
print('threads16 control fwd p50:', b['cpu']['threads16_control']['forward_p50_per_run'],
      'total p50:', b['cpu']['threads16_control']['total_ms']['p50'])
print('npu_vs_cpu:', json.dumps(b.get('npu_vs_cpu')))
v = b.get('validity_run') or {}
print('validity:', {k: v.get(k) for k in ('finished','failed','failed_reconstruction','failed_fragments','duplicate','validity_rate','total_ms','n_forwards','n_steps','terminated_reason','n_samples_requested','beam_size','max_steps')})
print('molecules:', [m['smiles'] for m in v.get('molecules', [])])
PY
echo "===== metrics.json summary ====="
python3 - <<'PY'
import json
m = json.load(open('/root/npu-migration-lab/runs/pocket2mol/optimize/metrics.json'))
print(json.dumps({k: m[k] for k in ('baseline_for_speedup','device_level_speedup') if k in m}, indent=1))
for o in m.get('optimizations', []):
    print(o['name'], o['status'], o.get('latency_ms', {}).get('p50') if o.get('latency_ms') else None,
          'speedup', o.get('speedup_vs_fp32_eager_p50'), 'err', (o.get('error') or '')[:100])
align = m.get('alignment', {})
for case, v in (align.get('cases') or {}).items():
    print('align', case, 'cpu_ms', v['cpu_forward_ms'], 'npu_ms', v['npu_forward_ms'])
    for t in v['tensors']:
        if 'max_abs' in t:
            print('   ', t['name'], 'max_abs', round(t['max_abs'], 9), 'max_rel', round(t['max_rel'], 9), 'cos', t['cosine'])
    for a in v['argmax']:
        print('   ', a)
print('knn identical:', align.get('knn_edge_index_identical'))
print('occupancy files:', [r['file'] for r in m['measurement_protocol']['occupancy_files']])
PY
echo "===== files ====="
find /root/npu-migration-lab/runs/pocket2mol -type f | sort
