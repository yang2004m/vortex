rm -rf /root/.local/share/Trash 
echo "[$(date +"%Y-%m-%d %H:%M:%S")] user execute shutdown command in container!" > /proc/1/fd/1 
ps -ef | grep supervisord | grep -v grep | awk '{print $2}' | xargs kill 
