import os, sys, warnings, time
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import paramiko
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
for attempt in range(4):
    try:
        c.connect('connect.westc.seetacloud.com', port=33881, username='root', password=os.environ['QWEN_SSH_PASSWORD'], timeout=20)
        break
    except Exception:
        if attempt == 3: raise
        time.sleep(2)
try:
    if sys.argv[1] == 'put':
        s = c.open_sftp()
        s.put(sys.argv[2], sys.argv[3]); s.close()
    elif sys.argv[1] == 'get':
        s = c.open_sftp()
        s.get(sys.argv[2], sys.argv[3]); s.close()
    else:
        _, out, err = c.exec_command(sys.argv[2], timeout=120)
        print(out.read().decode('utf-8', errors='replace'))
        print(err.read().decode('utf-8', errors='replace'))
        print('EXIT', out.channel.recv_exit_status())
        out.close(); err.close()
finally:
    c.close()
