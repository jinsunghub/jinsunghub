"""Detached worker; no installation, deployment or external model/API calls."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

sys.dont_write_bytecode=True
os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',TOKENIZERS_PARALLELISM='false')
from common4 import (read,write,emit,require,file_lock,inspect_files,hardware,prepare,verify_package,PACKAGE,unchanged)
from cpu_offload import keep_system_awake


def main():
    p=argparse.ArgumentParser();p.add_argument('--action',choices=['Check','Prepare','Preflight','Smoke','Start','Resume'],required=True)
    p.add_argument('--kit-root',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--project',type=Path,required=True);p.add_argument('--token',required=True)
    args=p.parse_args();project=args.project;project.mkdir(parents=True,exist_ok=True)
    with file_lock(project/'worker.lock'),keep_system_awake():
        write(project/'worker-status.json',dict(state='running',action=args.action,pid=os.getpid(),token=args.token,started=time.time()))
        try:
            verify_package()
            if args.action=='Check':
                report=inspect_files(args.kit_root,args.source)
                report['hardware']=hardware(args.kit_root,project)
                report['packages']={name:importlib.metadata.version(name) for name in ('torch','transformers','safetensors','huggingface-hub','tokenizers','numpy')}
                report.update(state='checked',no_installation=True,no_training=True)
                write(project/'check-report.json',report);emit('LAYA4_CHECK_COMPLETE',report)
            elif args.action=='Prepare':
                prepare(args.kit_root,args.source,project)
            else:
                # Shared kernel lock also prevents two fourth-experiment folders using one GPU.
                with file_lock(Path(tempfile.gettempdir())/'SafeAlley-Laya4-GPU0.lock'):
                    if args.action=='Preflight':
                        report=inspect_files(args.kit_root,args.source)
                        report['hardware']=hardware(args.kit_root,project)
                        report.update(state='checked',no_installation=True,no_training=True)
                        write(project/'check-report.json',report);emit('LAYA4_CHECK_COMPLETE',report)
                        prepare(args.kit_root,args.source,project)
                    if args.action in ('Smoke','Preflight'):
                        old_report=project/'smoke-report.json'
                        if old_report.exists():old_report.rename(project/('smoke-report.previous-'+uuid.uuid4().hex[:8]+'.json'))
                        os.environ['LAYA_RESUME_KIT']=str(args.kit_root)
                        tests=subprocess.run([sys.executable,'-u','-B',str(PACKAGE/'run_tests.py')],cwd=PACKAGE)
                        require(tests.returncode==0,'CPU integrity tests failed; main training remains blocked')
                    from train4 import train
                    train(project,smoke=args.action in ('Smoke','Preflight'),resume=args.action=='Resume')
            write(project/'worker-status.json',dict(state='finished',action=args.action,pid=os.getpid(),token=args.token,finished=time.time()))
        except BaseException as exc:
            report=dict(state='failed',action=args.action,error_type=type(exc).__name__,error=str(exc),production_changed=False)
            write(project/'worker-status.json',report)
            latest=project/'latest-run.json'
            if args.action in ('Preflight','Smoke','Start','Resume') and latest.is_file():
                run=Path(read(latest)['path'])
                if run.is_dir() and not (run/'summary.json').is_file():write(run/'status.json',report)
            emit('LAYA4_WORKER_FAILED_NO_AUTO_RESTART',report);traceback.print_exc()
            return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
