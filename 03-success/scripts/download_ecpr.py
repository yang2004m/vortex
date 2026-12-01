import os
import sys
import time

import paramiko

HOST = "connect.westd.seetacloud.com"
PORT = 16963
USER = "root"
PWD = "EE89GnDlVOt2"
remote, local = sys.argv[1], sys.argv[2]
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PWD, timeout=30)
sftp = c.open_sftp()
t0 = time.time()
sftp.get(remote, local, callback=lambda d, t: None)
print("DONE", round(time.time() - t0, 1), os.path.getsize(local))
sftp.close(); c.close()
