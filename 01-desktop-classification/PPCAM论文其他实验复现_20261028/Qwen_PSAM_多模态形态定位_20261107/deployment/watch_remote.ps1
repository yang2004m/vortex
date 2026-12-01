$ErrorActionPreference = 'Stop'
$knownHosts = 'C:/Users/DeepLearningGroup/Desktop/classification/PPCAM论文其他实验复现_20261028/B方案_云端完整消融_20261104/deployment/known_hosts'
& ssh -t -p 44781 -o "UserKnownHostsFile=$knownHosts" root@connect.westc.seetacloud.com 'cd /root/autodl-tmp/multimodal_deploy_20261107/aurora_multimodal && .venv/bin/python -u watch.py'
if ($LASTEXITCODE -ne 0) { throw "Remote watcher exited with code $LASTEXITCODE. Training is not restarted by this command." }
