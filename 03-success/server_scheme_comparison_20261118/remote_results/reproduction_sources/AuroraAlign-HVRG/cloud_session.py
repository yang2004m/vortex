"""Task SSH transport. Password is prompted once and never serialized or logged."""
import getpass,json,sys,time
from pathlib import Path
import paramiko

client=paramiko.SSHClient()
client.load_host_keys(str(Path(__file__).parent/'cloud_known_hosts'))
client.set_missing_host_key_policy(paramiko.RejectPolicy())
password=REDACTED_VALUE('Cloud SSH password: ')
client.connect('connect.westc.seetacloud.com',port=17810,username='root',password=password,
               allow_agent=False,look_for_keys=False,timeout=30,banner_timeout=30)
password=None
print('CONNECTED',flush=True)
sftp=client.open_sftp()
for line in sys.stdin:
    try:
        request=json.loads(line)
        if request.get('op')=='quit':break
        if request.get('op')=='upload':
            start=time.monotonic();last=[start]
            def progress(done,total):
                if time.monotonic()-last[0]>20:
                    print(json.dumps(dict(progress_bytes=done,total_bytes=total,elapsed=round(time.monotonic()-start))),flush=True);last[0]=time.monotonic()
            sftp.put(request['local'],request['remote'],callback=progress)
            print(json.dumps(dict(uploaded=request['remote'],seconds=round(time.monotonic()-start,2))),flush=True)
        elif request.get('op')=='download':
            sftp.get(request['remote'],request['local']);print(json.dumps(dict(downloaded=request['local'])),flush=True)
        else:
            stdin,stdout,stderr=client.exec_command(request['command'],timeout=request.get('timeout',120))
            if 'input' in request:stdin.write(request['input']);stdin.flush()
            stdin.channel.shutdown_write()
            output=stdout.read().decode('utf-8','replace');errors=stderr.read().decode('utf-8','replace')
            print(json.dumps(dict(exit_code=stdout.channel.recv_exit_status(),stdout=output[-60000:],stderr=errors[-16000:]),ensure_ascii=False),flush=True)
    except Exception as error:print(json.dumps(dict(error=type(error).__name__,message=str(error))),flush=True)
sftp.close();client.close()
