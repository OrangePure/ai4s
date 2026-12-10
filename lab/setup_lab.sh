#!/usr/bin/env bash
set +e
PX="http://proxy:7890"
export https_proxy=$PX http_proxy=$PX
LAB=/root/npu-migration-lab
mkdir -p $LAB/repos $LAB/refs $LAB/runs $LAB/logs $LAB/ckpt

echo "=== arch: $(uname -m)  kernel: $(uname -r)"
echo "=== mem/cpu: $(nproc) cores"
echo "=== python abi: $(python3 -c 'import sysconfig;print(sysconfig.get_platform())')"

echo "=== clone Pocket2Mol:"
if [ ! -d $LAB/repos/Pocket2Mol/.git ]; then
  timeout 300 git clone --depth 1 https://github.com/pengxingang/Pocket2Mol $LAB/repos/Pocket2Mol 2>&1 | tail -3
else echo "(exists)"; fi
echo "=== clone ProSST (openmedlab):"
if [ ! -d $LAB/repos/ProSST/.git ]; then
  timeout 300 git clone --depth 1 https://github.com/openmedlab/ProSST $LAB/repos/ProSST 2>&1 | tail -3
else echo "(exists)"; fi

echo "=== Pocket2Mol tree:"
find $LAB/repos/Pocket2Mol -maxdepth 2 -not -path '*/.git*' | head -40
echo "=== ProSST tree:"
find $LAB/repos/ProSST -maxdepth 2 -not -path '*/.git*' | head -40

echo "=== copy READMEs to refs:"
cp $LAB/repos/Pocket2Mol/README.md $LAB/refs/pocket2mol_README.md 2>/dev/null
cp $LAB/repos/ProSST/README.md $LAB/refs/prosst_README.md 2>/dev/null
wc -l $LAB/refs/*.md 2>/dev/null
