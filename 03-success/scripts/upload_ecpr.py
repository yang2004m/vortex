import os
import sys
import time

import paramiko
from paramiko import SFTPClient

HOST = "connect.westd.seetacloud.com"
PORT = 16963
USER = "root"
PWD = "EE89GnDlVOt2"

local = sys.argv[1]
remote = sys.argv[2]
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30,
          banner_timeout=30, auth_timeout=30)
sftp = c.open_sftp()
size = os.path.getsize(local)
t0 = time.time()
last = [0.0]

def cb(done, total):
    now = time.time()
    if now - last[0] > 5 or done == total:
        last[0] = now
        pct = 100.0 * done / max(total, 1)
        rate = done / max(now - t0, 1e-9) / 1e6
        print(f"{pct:5.1f}% {done/1e6:.1f}/{total/1e6:.1f} MB {rate:.1f} MB/s", flush=True)

sftp.put(local, remote, callback=cb)
print("DONE", round(time.time() - t0, 1), "s")
sftp.close()
c.close()
