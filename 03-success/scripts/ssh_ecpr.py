import sys
import paramiko

HOST = "connect.westd.seetacloud.com"
PORT = 16963
USER = "root"
PWD = "EE89GnDlVOt2"

cmds = sys.argv[1:]
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30,
          banner_timeout=30, auth_timeout=30)
for cmd in cmds:
    stdin, stdout, stderr = c.exec_command(cmd, timeout=600)
    out = stdout.read().decode(errors="replace")
    err = stderr.read().decode(errors="replace")
    print(f"$ {cmd}")
    print(out.rstrip())
    if err.strip():
        print("[stderr]", err.rstrip())
c.close()
