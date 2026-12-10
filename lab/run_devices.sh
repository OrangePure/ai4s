#!/bin/bash
# Canary-gated device loop: try candidate devices until a run reports success.
# usage: run_devices.sh <script_name> [device list]
SCRIPT=$1
shift
DEVS=${*:-"8 10 12 14 9"}
LAB=/root/npu-migration-lab
RUN=$LAB/runs/prosst
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=$LAB/repos/ProSST:${PYTHONPATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
cd $LAB
rm -f $RUN/.ok
for DEV in $DEVS; do
  echo "=========== trying ASCEND_RT_VISIBLE_DEVICES=$DEV ===========" | tee -a $RUN/logs/device_events.log
  echo "$(date -Is) attempt device=$DEV" >> $RUN/logs/device_events.log
  LOG=$RUN/logs/${SCRIPT}_dev${DEV}.log
  ASCEND_RT_VISIBLE_DEVICES=$DEV timeout 900 $LAB/venv/bin/python -u $RUN/scripts/${SCRIPT}.py $RUN > $LOG 2>&1
  RC=$?
  echo "$(date -Is) device=$DEV rc=$RC" >> $RUN/logs/device_events.log
  echo "rc=$RC  log=$LOG"
  tail -6 $LOG
  if [ -f $RUN/.ok ]; then echo "SUCCESS on device $DEV"; cp $LOG $RUN/logs/${SCRIPT}.log; exit 0; fi
  if [ $RC -ne 2 ]; then
    echo "non-canary failure (rc=$RC) -> retry on next device anyway"
  fi
done
echo "ALL DEVICES FAILED"
exit 1
