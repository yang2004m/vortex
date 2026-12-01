"""Interactive SSH control. Password is read without echo, never saved or logged."""
from pathlib import Path
import sys,json,getpass,socket,hashlib,base64,time,warnings
warnings.filterwarnings('ignore',category=DeprecationWarning)
import paramiko
ROOT=Path(__file__).resolve().parent
HOST='connect.westc.seetacloud.com';PORT=25440
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    known=ROOT/'deployment/known_hosts';known.parent.mkdir(parents=True,exist_ok=True)
    if not known.exists():
        t=paramiko.Transport(socket.create_connection((HOST,PORT),timeout=30));t.start_client(timeout=30)
        key=t.get_remote_server_key();fingerprint='SHA256:'+base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')
        known.write_text(f'[{HOST}]:{PORT} {key.get_name()} {key.get_base64()}\n',encoding='utf-8')
        save(ROOT/'deployment/host_key_receipt.json',dict(host=HOST,port=PORT,fingerprint=fingerprint,policy='first-connection public-key pin; subsequent changes rejected'))
        print('Pinned server public key:',fingerprint,flush=True);t.close()
    password=REDACTED_VALUE('SSH password (not saved): ')
    client=paramiko.SSHClient();client.load_host_keys(str(known));client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(HOST,port=PORT,username='root',password=password,allow_agent=False,look_for_keys=False,timeout=30,auth_timeout=30,banner_timeout=30)
    del password;client.get_transport().set_keepalive(20)
    print('RPC_READY',flush=True)
    for line in sys.stdin:
        try:
            r=json.loads(line);op=r['op']
            if op=='exec':
                _,out,err=client.exec_command(r['command'],timeout=r.get('timeout',60));a=out.read().decode('utf-8',errors='replace');b=err.read().decode('utf-8',errors='replace');status=out.channel.recv_exit_status()
                print(json.dumps(dict(id=r.get('id'),exit_code=status,stdout=a,stderr=b),ensure_ascii=False),flush=True)
            elif op in ('put','get'):
                with client.open_sftp() as s:
                    if op=='put':s.put(r['local'],r['remote'])
                    else:s.get(r['remote'],r['local'])
                print(json.dumps(dict(id=r.get('id'),status='TRANSFERRED',op=op),ensure_ascii=False),flush=True)
            elif op=='bye':break
            else:raise ValueError('Unsupported operation')
        except Exception as e:print(json.dumps(dict(status='ERROR',type=type(e).__name__,message=str(e)),ensure_ascii=False),flush=True)
    client.close()
if __name__=='__main__':main()
