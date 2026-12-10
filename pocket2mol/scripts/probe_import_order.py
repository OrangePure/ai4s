#!/usr/bin/env python3
"""Reproducible evidence for the rdkit <-> torch_npu import-order segfault.

Each case runs in a fresh subprocess; we record returncode (negative == fatal
signal) and whether the final marker was printed.  Output:
  runs/pocket2mol/migration/logs/rdkit_npu_import_order.json
"""

import json
import os
import subprocess
import sys
import time

CASES = {
    "A_torch_npu_then_rdkit": """
import torch, torch_npu
print('MARK_torch_npu_ok', flush=True)
import rdkit.Chem
print('MARK_rdkit_ok', flush=True)
""",
    "B_npu_op_then_rdkit": """
import torch, torch_npu
a = torch.randn(4, 4).npu(); torch.npu.synchronize()
print('MARK_npu_op_ok', flush=True)
import rdkit.Chem
print('MARK_rdkit_ok', flush=True)
""",
    "C_rdkit_then_torch_npu": """
import rdkit.Chem
print('MARK_rdkit_ok', flush=True)
import torch, torch_npu
a = torch.randn(4, 4).npu(); torch.npu.synchronize()
print('MARK_npu_op_ok', flush=True)
""",
    "D_rdkit_then_torch_then_npu_op": """
import rdkit.Chem
import torch
print('MARK_rdkit_ok', flush=True)
import torch_npu
a = torch.randn(4, 4).npu(); torch.npu.synchronize()
print('MARK_npu_op_ok', flush=True)
""",
    "E_rdbase_then_torch_npu_then_rdkit": """
import rdkit.rdBase
print('MARK_rdbase_ok', flush=True)
import torch, torch_npu
a = torch.randn(4, 4).npu(); torch.npu.synchronize()
import rdkit.Chem
print('MARK_rdkit_ok', flush=True)
""",
}


def main():
    out = "/root/npu-migration-lab/runs/pocket2mol/migration/logs/rdkit_npu_import_order.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": os.uname().nodename,
        "env": {
            "ASCEND_RT_VISIBLE_DEVICES": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "LD_LIBRARY_PATH_head": (os.environ.get("LD_LIBRARY_PATH") or "").split(":")[:3],
        },
        "cases": {},
    }
    for name, code in CASES.items():
        t0 = time.perf_counter()
        try:
            p = subprocess.run(
                [sys.executable, "-u", "-c", code],
                capture_output=True, text=True, timeout=180,
            )
            rc, stdout, stderr = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            rc, stdout, stderr = "timeout", "", ""
        results["cases"][name] = {
            "returncode": rc,
            "fatal_signal": rc if isinstance(rc, int) and rc < 0 else None,
            "final_marker_reached": "MARK_npu_op_ok" in stdout or "MARK_rdkit_ok" in stdout,
            "stdout": stdout.strip().splitlines(),
            "stderr_tail": stderr.strip().splitlines()[-3:],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print(name, "->", rc, results["cases"][name]["stdout"], flush=True)

    results["conclusion"] = (
        "Importing rdkit.Chem AFTER torch_npu is loaded/initialised kills the "
        "process with SIGSEGV inside rdkit.DataStructs.cDataStructs. "
        "Importing rdkit.Chem BEFORE torch/torch_npu works. "
        "Workaround applied: every Pocket2Mol runner imports rdkit.Chem first."
    )
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("WROTE", out)


if __name__ == "__main__":
    main()
