#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/aurora_ablation_20261104
start=$SECONDS
while [[ $(stat -c %s aurora_b_cloud_20261104.tar.uploading 2>/dev/null || echo 0) != 4039106560 ]]; do
  (( SECONDS-start < 3600 )) || { echo 'Upload did not complete within deployment budget'; exit 4; }
  sleep 10
done
sleep 2
printf '%s  %s\n' 5394425612794b92725726577656ab41b2252562ad43e02d5252f429e6007c81 aurora_b_cloud_20261104.tar.uploading | sha256sum -c -
test ! -e aurora_b_cloud_20261104.tar
mv -- aurora_b_cloud_20261104.tar.uploading aurora_b_cloud_20261104.tar
test ! -e aurora_b_cloud
tar -xf aurora_b_cloud_20261104.tar
printf 'EXTRACTION_COMPLETE\n'
while [[ ! -f preinstall_reuse_base.ready ]]; do
  (( SECONDS-start < 5400 )) || { echo 'Environment not ready; preserved logs'; exit 5; }
  sleep 10
done
cd aurora_b_cloud
test ! -e .venv
ln -s ../environment_reuse_base .venv
export PYTHONNOUSERSITE=1
.venv/bin/python -c 'from runtime import environment; from common import write; e=environment(); write("../environment_verified.json",e); print(e)'
printf '%s\n' 'ada torch=2.5.1 torchvision=0.20.1 cu124; exact preinstalled torch inherited read-only' > .venv/aurora_environment.ready
bash launch_background.sh --suite overnight --hours 12
printf 'LAUNCH_SUBMITTED\n'
