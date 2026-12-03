"""Bounded Colab execution for paper_measure.py. Local CLI; explicit GPU/confirmation.

Example: python3 code/paper_colab_slice.py --gpu L4 --label replicate1 --confirm
Downloads periodic snapshots over the files API instead of keeping a websocket
open for the entire experiment. Never prints the session config or CLI error URLs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

CODE = Path(__file__).resolve().parent
FILES = ['paper_measure.py','stage1_l4_experiment.py','stage2_matrix_experiment.py','bench_vllm_matrix.py']


def remote_job(args):
    order = [('M1','ar'),('M1','spec'),('M2','spec'),('M2','ar')]
    cmd = [f'cd /content/paper', 'set -eu', 'export HF_HOME=/content/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false',
           "python -c 'import vllm; assert vllm.__version__ == \"0.34.0\"' || python -m pip install --disable-pip-version-check vllm==0.34.0"]
    for m,arm in order:
        if m not in args.models: continue
        a = ['python','-u','paper_measure.py','--session',args.label,'--gpu',args.gpu,
             '--model',m,'--arm',arm,'--suites',*args.suites,'--output','/content/requests.jsonl']
        if args.inputs: a.extend(['--inputs','inputs.jsonl'])
        cmd.append(shlex.join(a))
    return '\n'.join(cmd)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',choices=['L4','T4','A100'],required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--suites',nargs='+',choices=['fixed','context','nq_open','spec_bench','temp'],default=['fixed','context'])
    p.add_argument('--models',nargs='+',choices=['M1','M2'],default=['M1','M2'])
    p.add_argument('--inputs',type=Path)
    p.add_argument('--minutes',type=int,default=33,choices=range(5,61),metavar='5..60')
    p.add_argument('--out-dir',type=Path,required=True,help='a NEW directory on the local host')
    p.add_argument('--high-mem',action='store_true',help='request a high host-RAM T4 or A100 shape')
    p.add_argument('--confirm',action='store_true')
    a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',a.label): p.error('invalid session label')
    if set(a.suites)-{'fixed','context'} and (not a.inputs or not a.inputs.is_file()): p.error('real workload JSONL required')
    if not a.confirm: print(remote_job(a)); return 0
    dest=a.out_dir; dest.mkdir(parents=True,exist_ok=False)
    os.umask(0o077)
    session='paper-'+a.label
    status={'label':a.label,'requested_gpu':a.gpu,'models':a.models,'suites':a.suites,'budget_minutes':a.minutes,
            'high_mem':a.high_mem,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    def save(): (dest/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save()
    def interrupt(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    # The session config carries credentials, so it lives beside the run in a
    # private 0600 file (never in the repo): it lets you re-enter the session
    # with `colab --config <dest>/session.json exec -s <session> ...` while the
    # slice is running, which is the only way to see the remote log live.
    cfg=dest/'session.json'
    with tempfile.TemporaryDirectory(prefix='paper-colab-') as temp:
        tmp=Path(temp)
        base=['colab','--config',str(cfg)]
        def call(*args, text=None, timeout=50):
            return subprocess.run([*base,*args],input=text,capture_output=True,text=True,timeout=timeout,
                                  env=dict(os.environ,COLAB_CLI_ASSIGN_RETRIES='0'))
        def get(remote,local):
            target=dest/(local+'.partial')
            r=call('download','-s',session,'/content/'+remote,str(target))
            if r.returncode==0: os.replace(target,dest/local); return True
            if target.exists(): target.unlink()
            return False
        allocated=False
        try:
            bundle=tmp/'paper.zip'
            with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
                for name in FILES: z.write(CODE/name,name)
                if a.inputs: z.write(a.inputs,'inputs.jsonl')
                z.writestr('job.sh',remote_job(a))
            shape=['--high-mem','true'] if a.high_mem else []
            r=call('new','--gpu',a.gpu,'-s',session,*shape,timeout=180)
            if r.returncode:
                output=r.stderr+r.stdout
                status['state']='allocation_failed'; status['detail']=next((s for s in ('Service Unavailable','Forbidden','Too Many Requests','Too many assignments','Unauthorized','Gateway Timeout','Read timed out','SSLError','ProxyError','ConnectionError') if s in output),'CLI allocation failure'); save(); print(status,flush=True); return 2
            allocated=True
            end=time.monotonic()+60*a.minutes
            status['state']='allocated'; save(); print(f'{session}: allocated',flush=True)
            if call('upload','-s',session,str(bundle),'/content/paper.zip').returncode: raise RuntimeError('upload failed')
            setup='''import subprocess, zipfile, pathlib, sys
p=pathlib.Path('/content/paper'); p.mkdir(exist_ok=False)
with zipfile.ZipFile('/content/paper.zip') as f: f.extractall(p)
pathlib.Path('/content/requests.jsonl').touch()
proc=subprocess.Popen(['bash','-c', 'bash /content/paper/job.sh; echo $? > /content/paper.exit'],stdout=open('/content/paper.log','w'),stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
print('launched',proc.pid,flush=True)
'''
            if call('exec','-s',session,'--timeout','60',text=setup,timeout=90).returncode: raise RuntimeError('remote launch failed')
            status['state']='running'; save()
            while time.monotonic()<end:
                if get('paper.exit','exit.txt'):
                    ok=(dest/'exit.txt').read_text().strip()=='0'
                    status['state']='complete' if ok else 'engine_error'; break
                if not get('requests.jsonl','requests.jsonl'): print('checkpoint unavailable; will retry',flush=True)
                else: print(f"{session}: checkpoint {(dest/'requests.jsonl').stat().st_size} bytes",flush=True)
                time.sleep(min(25,max(0,end-time.monotonic())))
            else: status['state']='deadline'
        finally:
            if allocated:
                try:
                    if not get('requests.jsonl','requests.jsonl') and status.get('state')=='complete': status['state']='download_error'
                    get('paper.log','private-engine.log')
                finally:
                    try:
                        stopped=call('stop','-s',session,timeout=90).returncode==0
                        if not stopped: stopped=call('stop','-s',session,timeout=90).returncode==0
                        status['released']=stopped
                    finally: save()
            save()
    print(status,flush=True)
    return 0 if status.get('state')=='complete' and status.get('released') else 1


if __name__=='__main__': sys.exit(main())
