#!/bin/bash
python3 - <<'PY'
import json
b = json.load(open('/root/npu-migration-lab/runs/pocket2mol/baseline.json'))
print("CONFIG", json.dumps(b['config']))
for k in ('cpu','npu'):
    e = b[k]['end_to_end']
    print(f"{k}: total p50={e['total_ms']['p50']} p90={e['total_ms']['p90']} mean={e['total_ms']['mean']} n={e['total_ms']['n']}")
    print(f"  fwd_p50_per_run={e['forward_p50_per_run']}")
    ss=b[k]['single_step']
    if ss: print(f"  single_step get_next p50={ss['get_next_ms']['p50']} p90={ss['get_next_ms']['p90']} n={ss['get_next_ms']['n']}")
print("CPU threads16 total p50=", b['cpu']['threads16_control']['total_ms']['p50'], "fwd p50 per run=", b['cpu']['threads16_control']['forward_p50_per_run'])
print("NPU_VS_CPU", json.dumps(b.get('npu_vs_cpu')))
v=b.get('validity_run') or {}
print("VALIDITY", {k:v.get(k) for k in ('finished','failed','failed_reconstruction','failed_fragments','duplicate','validity_rate','total_ms','n_forwards','n_steps','terminated_reason')})
m=json.load(open('/root/npu-migration-lab/runs/pocket2mol/optimize/metrics.json'))
print("OPT_BASE", json.dumps(m['baseline_for_speedup']))
for o in m['optimizations']:
    lat = o.get('latency_ms') or {}
    print("OPT", o['name'], o['status'], "p50=", lat.get('p50'), "p90=", lat.get('p90'), "spd=", o.get('speedup_vs_fp32_eager_p50'))
    d = o.get('accuracy_impact')
    if d:
        keys=[k for k in d if k.startswith('encoder') or k.startswith('field')]
        for k in keys[:4]:
            print("   ",k, {kk: round(vv,9) if isinstance(vv,float) else vv for kk,vv in d[k].items()})
print("DEVICE_SPEEDUP", json.dumps(m.get('device_level_speedup')))
PY
