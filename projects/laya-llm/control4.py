"""Windows background launch, status/log viewing, and cooperative stop; stdlib only."""
import argparse
from collections import deque
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode=True
from common4 import PACKAGE,DEFAULT_KIT,resolve_kit,require,read,write,file_lock,verify_package


def windows_processes(process_id=None):
    expression='[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); Get-CimInstance Win32_Process'
    if process_id is not None:expression+=' -Filter "ProcessId='+str(int(process_id))+'"'
    expression+=' | Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress'
    proc=subprocess.run(['powershell','-NoProfile','-Command',expression],capture_output=True,text=True,encoding='utf-8',check=True)
    text=proc.stdout.strip()
    if not text:return []
    result=json.loads(text);return result if isinstance(result,list) else [result]


def alive(record):
    if not record or not record.get('pid'):return False
    for row in windows_processes(record['pid']):
        command=row.get('CommandLine') or ''
        if 'worker4.py' in command and record['token'] in command:return True
    return False


def status(project):
    process=read(project/'process.json') if (project/'process.json').is_file() else None
    print('EXPECTED_LAYA4_PROCESS_ALIVE',alive(process),flush=True)
    if process:print(json.dumps(process,ensure_ascii=False,indent=2),flush=True)
    for path in (project/'worker-status.json',project/'run/status.json'):
        if path.is_file():print(str(path)+'\n'+path.read_text(encoding='utf-8-sig'),flush=True)
    if (project/'smoke-report.json').is_file() and not (project/'run').is_dir():
        print('SMOKE_COMPLETE; MAIN_TRAINING_NOT_STARTED',flush=True)
    if process:
        path=Path(process['stderr'])
        if path.is_file():
            with path.open(encoding='utf-8',errors='replace') as stream:print(''.join(deque(stream,maxlen=15)),end='',flush=True)
    return process


def logs(project):
    record=status(project)
    require(record is not None,'No worker has been launched yet')
    print('LOG VIEWER ONLY. Closing this window or Ctrl+C does not stop the worker.',flush=True)
    with contextlib.ExitStack() as stack:
        streams=[]
        for field in ('stdout','stderr'):
            path=Path(record[field])
            # Logs are opened by the launcher before spawning the detached worker.
            stream=stack.enter_context(path.open(encoding='utf-8',errors='replace'))
            initial=''.join(deque(stream,maxlen=20));print(initial,end='',flush=True);streams.append((field,stream))
        next_process_check=0.0
        while True:
            printed=False
            for field,stream in streams:
                text=stream.read()
                if text:print(('STDERR: ' if field=='stderr' else '')+text,end='',flush=True);printed=True
            if not printed and time.monotonic()>=next_process_check:
                next_process_check=time.monotonic()+5
                if alive(record):
                    time.sleep(0.7);continue
                # One final read after observing process exit avoids losing buffered final output.
                for _,stream in streams:print(stream.read(),end='',flush=True)
                print('\nLOG_VIEW_ENDED. Inspect status/summary for success.',flush=True);return
            time.sleep(0.7)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action',choices=['Check','Prepare','Preflight','Smoke','Start','Status','Logs','Stop','Resume'],default='Status')
    p.add_argument('--kit-root',type=Path,default=DEFAULT_KIT);p.add_argument('--source-checkpoint',type=Path)
    p.add_argument('--project',type=Path,default=PACKAGE/'experiment');p.add_argument('--search-root',type=Path,action='append',default=[])
    args=p.parse_args();project=args.project.resolve()
    require(os.name=='nt','Run this launcher on the Windows laptop, not on the analysis PC')
    if args.action=='Status':status(project);return 0
    if args.action=='Logs':logs(project);return 0
    verify_package();project.mkdir(parents=True,exist_ok=True)
    with file_lock(project/'control.lock'):
        previous=read(project/'process.json') if (project/'process.json').is_file() else None
        if args.action=='Stop':
            require(alive(previous) and previous.get('action') in ('Start','Resume'),'No live fourth-training worker to pause')
            write(project/'stop.request.json',dict(requested=time.time(),token=previous['token']))
            print('COOPERATIVE_STOP_REQUESTED. Wait for LAYA4_PAUSED. The current update/checkpoint will finish.',flush=True)
            return 0
        require(not alive(previous),'A Laya4 worker is already active. Use Status/Logs')
        # Avoid starting stage 4 while an old stage-3 trainer is still using the same laptop.
        for row in windows_processes():
            command=row.get('CommandLine') or ''
            if row.get('Name','').lower().startswith('python') and any(script in command for script in ('train_laya.py','resume_laya.py','worker4.py')):
                raise RuntimeError('Another Laya trainer/worker is running, PID '+str(row['ProcessId']))
        if (project/'prepared.json').is_file():
            prepared=read(project/'prepared.json');kit=Path(prepared['kit']);source=Path(prepared['source_checkpoint'])
        else:kit,source=resolve_kit(args.kit_root,args.source_checkpoint,args.search_root)
        python=kit/'.venv/Scripts/python.exe';require(python.is_file(),'Existing Python environment not found: '+str(python))
        if args.action=='Preflight':require(not (project/'run').exists(),'Main-run directory exists. Use Status/Resume')
        if args.action in ('Smoke','Start','Resume'):require((project/'prepared.json').is_file(),'Run Prepare first')
        if args.action=='Start':
            require(not (project/'run').exists(),'Run directory exists. Inspect Status and use Resume if interrupted')
            require((project/'smoke-report.json').is_file() and read(project/'smoke-report.json')['state']=='complete','Run Smoke first')
        if args.action=='Resume':
            require((project/'run').is_dir(),'No fourth-run directory to resume')
            require(not (project/'run/summary.json').is_file(),'Training already completed')
            request=project/'stop.request.json'
            if request.exists():request.rename(project/('stop.request.previous-'+uuid.uuid4().hex[:8]+'.json'))
        token=uuid.uuid4().hex;stamp=time.strftime('%Y%m%d-%H%M%S')+'-'+token[:8]
        logdir=project/'logs';logdir.mkdir(exist_ok=True)
        stdout=logdir/(args.action+'-'+stamp+'.stdout.log');stderr=logdir/(args.action+'-'+stamp+'.stderr.log')
        command=[str(python),'-u','-B',str(PACKAGE/'worker4.py'),'--action',args.action,'--kit-root',str(kit),
                 '--source',str(source),'--project',str(project),'--token',token]
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',LAYA_RESUME_KIT=str(kit),
                 HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',TOKENIZERS_PARALLELISM='false')
        if args.action=='Check':return subprocess.run(command,env=env,cwd=PACKAGE).returncode
        with stdout.open('wb') as out,stderr.open('wb') as err:
            worker=subprocess.Popen(command,cwd=PACKAGE,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                                    creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP,close_fds=True)
        record=dict(pid=worker.pid,token=token,action=args.action,project=str(project),stdout=str(stdout),stderr=str(stderr),started=time.time())
        write(project/'process.json',record)
        print('LAYA4_BACKGROUND_STARTED',json.dumps(record,ensure_ascii=True),flush=True)
        print('Use -Action Status or -Action Logs. Closing this shell does not stop the worker.',flush=True)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:print('\nLog viewer closed; detached worker is unaffected.');raise SystemExit(0)
    except Exception as exc:print('LAYA4_CONTROL_ERROR:',str(exc),file=sys.stderr);raise SystemExit(1)
