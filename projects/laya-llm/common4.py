"""File integrity, original-run discovery and isolated fourth-experiment preparation."""
import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

PACKAGE = Path(__file__).resolve().parent
DEFAULT_KIT = PACKAGE / 'local-kit'
RUN3 = 'stage3'
START_SHA = '19926e0695e0520f943511688c24ef80f945879e7b55007547e98efca33a1fae'
VALIDATION_SHA = 'f0272f541c3a6e826270ef2678abc3682a759f617b5dda52122813fc4f7fa3c7'
QUESTION_SHA = '2d31182e1538031cf65984d90bfe8d315c16071218d6140315003c8ce275504f'
OLD_DATA_SHA = '53e1c89859955fb0f886bae24a865cb992de0eb8b949543b5f591c27714949b6'
EXPECTED = dict(all8_correct=956, condition_correct=7956, condition_total=8000, sentences=1000,
                omissions=43, extra=0, direction=1, validation_loss=0.041956952468417276)
REQUIRED_MODEL = ('model.safetensors','rl_agent_config.json','encoder/config.json',
                  'tokenizer/tokenizer.json','tokenizer/tokenizer_config.json')
CFG = dict(epochs=1,micro_batch=1,grad_accum=96,global_batch=96,encoder_lr=1e-6,head_lr=3e-6,
           min_lr=1e-7,weight_decay=0.01,grad_clip=1.0,loss='soft-ce',precision='FP32',amp=False,
           gradient_checkpointing=True,validation_batch=1,max_len=1024,head_max_len=768,
           shuffle_options=['choice'],freeze_encoder=False,optimizer_device='cpu',
           foreach=False,fused=False,gradient_chunk_numel=262144,input_storage='compact_uint32')


def require(condition, message):
    if not condition:raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+'.writing-'+uuid.uuid4().hex)
    with pending.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    for attempt in range(20):
        try:os.replace(pending,path);break
        except PermissionError:
            if attempt==19:raise
            time.sleep(0.05)


def append(path,row):
    with Path(path).open('a',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n');stream.flush();os.fsync(stream.fileno())


def rows(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def emit(kind,value):print(kind,json.dumps(value,ensure_ascii=True),flush=True)


def model_assets(path):
    path=Path(path)
    for name in REQUIRED_MODEL:require((path/name).is_file(),'Missing model asset: '+str(path/name))
    files=[path/'model.safetensors',path/'rl_agent_config.json']
    for sub in ('encoder','tokenizer'):
        files.extend(p for p in (path/sub).rglob('*') if p.is_file() and p.suffix in ('.json','.txt','.model'))
    return sorted(files)


def snapshot(paths):
    return {str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=sha(p)) for p in paths}


def unchanged(saved):
    for name,entry in saved.items():
        path=Path(name)
        require(path.is_file() and path.stat().st_mtime_ns==entry['mtime_ns'] and sha(path)==entry['sha256'],
                'Protected original changed: '+name)


def copy_assets(source,dest,expected=START_SHA):
    source=Path(source);dest=Path(dest)
    require(not dest.exists(),'Destination already exists; no overwrite: '+str(dest))
    assets=model_assets(source)
    require(sha(source/'model.safetensors')==expected,'Wrong model weights: '+str(source))
    dest.mkdir(parents=True)
    for path in assets:
        target=dest/path.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        require(sha(path)==sha(target),'Copy hash mismatch: '+str(target))
    # In particular, training_state.pt and checkpoint.json from stage 3 are NOT copied.
    return dest


@contextlib.contextmanager
def file_lock(path):
    """Kernel-owned lock; automatically releases on process exit/crash."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        if path.stat().st_size==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:raise RuntimeError('Another Laya4 operation is active: '+str(path)) from exc
        else:
            import fcntl
            try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as exc:raise RuntimeError('Another Laya4 operation is active: '+str(path)) from exc
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream,fcntl.LOCK_UN)


def resolve_kit(requested,source=None,search_roots=()):
    requested=Path(requested)
    candidate=Path(source) if source else requested/'runs'/RUN3/'best_checkpoint'
    if candidate.is_dir() and requested.is_dir():return requested.resolve(),candidate.resolve()
    roots=[Path(p) for p in search_roots]
    require(roots, 'Set an explicit kit directory or search root')
    hits=[]
    for root in roots:
        if not root.is_dir():continue
        emit('SEARCH_COMPLETED_STAGE3',dict(root=str(root)))
        for current,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in ('.venv','.git','node_modules','pip-cache','__pycache__','checkpoints',
                'AppData','.cache','Windows','Program Files','Program Files (x86)','$RECYCLE.BIN','System Volume Information')]
            path=Path(current)
            if path.name!='best_checkpoint' or 'model.safetensors' not in files:continue
            meta=path.parent/'summary.json'
            if not meta.is_file():continue
            try:
                info=read(meta)
                if info.get('state')=='complete' and info.get('best',{}).get('update')==9500 and info['best'].get('sha256')==START_SHA:
                    possible=path.parent.parent.parent
                    if (possible/'base_data/questions.json').is_file():hits.append((possible.resolve(),path.resolve()))
            except (ValueError,OSError,KeyError):continue
    hits=list(dict.fromkeys(hits))
    require(len(hits)==1,'Cannot uniquely locate completed third-run kit. Use -KitRoot and -SourceCheckpoint; or -SearchRoot for another drive. Candidates: '+str(hits))
    return hits[0]


def inspect_files(kit,source):
    kit=Path(kit);source=Path(source)
    assets=model_assets(source)
    require(sha(source/'model.safetensors')==START_SHA,'Not the stage-3 best update-9500 weights')
    info=read(source.parent/'summary.json')
    require(info.get('state')=='complete' and info['best']['update']==9500 and info['best']['sha256']==START_SHA,
            'Completed stage-3 summary does not identify update 9500')
    for key in ('all8_correct','condition_correct'):
        require(info['best']['metrics'][key]==EXPECTED[key],'Unexpected original baseline metadata')
    expected_files={'base_data/questions.json':QUESTION_SHA,'base_data/validation1000.jsonl':VALIDATION_SHA,
                    'data/train200k.jsonl':OLD_DATA_SHA}
    for name,digest in expected_files.items():require((kit/name).is_file() and sha(kit/name)==digest,'Wrong/missing original file: '+name)
    for name in ('train_laya.py','runtime_helpers.py','prepare_data.py','protocol.json','bundle-manifest.json',
                 'base_data/train100k.jsonl','laya_source/laya/train.py'):
        require((kit/name).is_file(),'Missing original code/data: '+str(kit/name))
    # Validate original code against its original bundle; never rewrite it.
    bundle=read(kit/'bundle-manifest.json')['files']
    for name,digest in bundle.items():
        require((kit/name).is_file() and sha(kit/name)==digest,'Original bundle changed: '+name)
    return dict(kit=str(kit),source_checkpoint=str(source),source_sha256=START_SHA,
                source_assets=snapshot(assets),third_summary_sha256=sha(source.parent/'summary.json'),
                third_best_update=9500,validation_sha256=VALIDATION_SHA,questions_sha256=QUESTION_SHA)


def package_hash():return sha(PACKAGE/'PACKAGE_SHA256.json')


def verify_package():
    for name,expected in read(PACKAGE/'PACKAGE_SHA256.json')['files'].items():
        require(sha(PACKAGE/name)==expected,'Package file changed: '+name)


def hardware(kit,output_dir,gpu=True):
    from cpu_offload import host_memory
    total,available=host_memory()
    disk=shutil.disk_usage(output_dir if Path(output_dir).exists() else Path(output_dir).parent)
    report=dict(python=sys.version,python_executable=sys.executable,ram_total_gib=total/1024**3,
                ram_available_gib=available/1024**3,disk_available_gib=disk.free/1024**3)
    require(sys.version_info[:2]==(3,12) and sys.maxsize>2**32,'Use existing 64-bit Python 3.12')
    versions={name:importlib.metadata.version(name) for name in ('torch','transformers','safetensors','huggingface-hub','tokenizers','numpy')}
    report['packages']=versions
    for name,expected in dict(transformers='5.17.0',safetensors='0.8.0',**{'huggingface-hub':'1.33.0','tokenizers':'0.23.2','numpy':'2.5.4'}).items():
        require(versions[name]==expected,'Existing package version changed: '+name+' '+versions[name]+'; expected '+expected)
    proc=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free,driver_version','--format=csv,noheader'],
                        capture_output=True,text=True,check=True)
    report['nvidia_smi']=proc.stdout.strip()
    if gpu:
        import torch
        require(torch.__version__.split('+')[0]=='2.8.0' and torch.version.cuda=='12.8','Use existing torch 2.8.0+cu128')
        require(torch.cuda.is_available(),'CUDA is required; no CPU model-training fallback')
        free,vram=torch.cuda.mem_get_info()
        report.update(gpu=torch.cuda.get_device_name(0),vram_total_gib=vram/1024**3,vram_available_gib=free/1024**3,
                      torch=torch.__version__,cuda=torch.version.cuda)
        require(vram>=5.5*1024**3 and free>=4.5*1024**3,'Need >=6GB GPU, >=4.5GiB available VRAM')
        probe=torch.ones((8,8),device='cuda');require((probe@probe)[0,0].item()==8,'CUDA matrix probe failed');del probe
        torch.cuda.empty_cache()
    return report


def audit_data(kit):
    from collections import Counter
    from synthetic4 import FIELDS,SPEC,MAX_MASKED_REPEATS,norm,render,validate_row
    questions=read(PACKAGE/'questions.json');prior=set();exclusions={}
    candidates=[Path(kit)/'base_data/train100k.jsonl',Path(kit)/'data/train200k.jsonl',Path(kit)/'base_data/validation1000.jsonl']
    holdout=Path(kit)/'base_data/holdout1000.jsonl'
    if holdout.is_file():candidates.append(holdout)
    for folder in (Path(kit)/'base_data',Path(kit)/'data'):
        candidates.extend(p for p in folder.glob('train*.jsonl') if p not in candidates)
    for path in candidates:
        count=0
        for row in rows(path):prior.add(norm(row['query']));count+=1
        exclusions[str(path)]=dict(rows=count,sha256=sha(path))
    seen=set();ids=set();categories=Counter();distribution={f:Counter() for f in FIELDS};masked=Counter();count=0
    path=PACKAGE/'data/train400k.jsonl';packed=read(PACKAGE/'data/data-audit.json')
    require(sha(path)==packed['train_sha256'],'Packaged 400k data hash mismatch')
    for row in rows(path):
        validate_row(row,questions);normalized_query=norm(row['query'])
        require(normalized_query not in seen and normalized_query not in prior,'Duplicate/old/evaluation overlap: '+row['id'])
        require(row['id'] not in ids,'Duplicate training ID')
        seen.add(normalized_query);ids.add(row['id']);categories[row['category']]+=1;count+=1
        recipe=dict(row['recipe'],o='출발장소',d='도착장소');masked[norm(render(recipe,row['category'])[0])]+=1
        for f,label in row['choices'].items():distribution[f][label]+=1
        if count%20000==0:emit('AUDIT_400K',dict(sentences=count,total=400000))
    require(count==400000 and dict(categories)==SPEC,'Wrong 400k category counts')
    require(max(masked.values())<=MAX_MASKED_REPEATS,'Excessive place-only repetition')
    require(all(dict(distribution[f])=={k:v for k,v in packed['per_factor'][f].items() if v} for f in FIELDS),'Label distribution changed')
    return dict(state='verified',sentences=count,condition_records=count*8,total_updates=math.ceil(count*8/96),
                data_sha256=packed['train_sha256'],questions_sha256=QUESTION_SHA,validation_sha256=VALIDATION_SHA,
                exact_normalized_duplicates=0,exact_normalized_prior_overlap=0,exclusion_sources=exclusions,
                categories=dict(categories),per_factor={f:dict(v) for f,v in distribution.items()},
                human_reviewed=False,synthetic=True,teacher_calls=0,paid_api_calls=0)


def prepare(kit,source,project):
    verify_package();project=Path(project)
    require(not project.resolve().is_relative_to(Path(kit).resolve()),'Keep fourth experiment outside the old kit')
    project.mkdir(parents=True,exist_ok=True)
    originals=inspect_files(kit,source)
    if (project/'prepared.json').is_file():
        info=read(project/'prepared.json')
        require(info['package_sha256']==package_hash() and info['kit']==str(Path(kit).resolve()),'Prepared experiment belongs to another package/kit')
        verify_prepared(project);emit('LAYA4_ALREADY_PREPARED',info);return info
    require(not (project/'reference_9500').exists(),'Unfinished model copy found; inspect it, use a new -ProjectRoot')
    for name in ('protocol.json','runtime-changes.json'):
        require(not (project/name).exists(),'A reserved experiment file already exists: '+str(project/name))
    require(shutil.disk_usage(project).free>=40*1024**3,'Need >=40GiB free for isolated checkpoints and working copies')
    audit=audit_data(kit);write(project/'local-data-audit.json',audit)
    copy_assets(source,project/'reference_9500')
    config=dict(schema='safealley-laya-fourth-400k-v1',training=CFG,seed=20261102,train_sentences=audit['sentences'],
                condition_records=audit['condition_records'],total_updates=audit['total_updates'],validation_every=100,
                initialization='Stage-3 update-9500 weights only; NEW AdamW and cosine schedule at update 0',
                source_update=9500,source_sha256=START_SHA,validation_sha256=VALIDATION_SHA,
                expected_update0=EXPECTED,baseline_loss_absolute_tolerance=1e-6,
                early_stopping=False,fastapi_correction=False,freeze_encoder=False,lora=False,distillation=False,
                synthetic_labels=True,human_reviewed=False,teacher_calls=0,paid_api_calls=0,
                optimizer_resume_from_stage3=False,resume_only_within_stage4=True,
                checkpoint_policy='Atomic generations: last/best/final pointers in checkpoints.json; keep only referenced generations',
                production_changed=False,automatic_deployment=False)
    write(project/'protocol.json',config)
    provenance=project/'provenance';provenance.mkdir(exist_ok=True)
    shutil.copy2(Path(source).parent/'summary.json',provenance/'third-summary.json')
    shutil.copy2(Path(kit)/'protocol.json',provenance/'third-original-protocol.json')
    third=read(Path(source).parent/'summary.json');original=read(Path(kit)/'protocol.json')
    previous_cfg=dict(original['training'],**third.get('runtime_overrides',{}))
    write(project/'runtime-changes.json',dict(source_stage3_update=9500,start_weights_sha256=START_SHA,
          previous_actual_config=previous_cfg,fourth_actual_config=CFG,
          changed_training_fields={k:dict(before=previous_cfg.get(k),after=v) for k,v in CFG.items() if previous_cfg.get(k)!=v},
          previous_sentences=200000,new_sentences=400000,previous_schedule_updates=16667,new_schedule_updates=audit['total_updates'],
          optimizer='NEW AdamW: no stage-3 moments or step counter imported',scheduler='NEW cosine: update 0, T_max from actual records',
          source_seed=original['seed'],fourth_seed=20261102,production_changed=False))
    ref=snapshot(model_assets(project/'reference_9500'))
    info=dict(**originals,package_sha256=package_hash(),protocol_sha256=sha(project/'protocol.json'),
              data_sha256=audit['data_sha256'],project=str(project.resolve()),reference_assets=ref,
              state='prepared',main_training_started=False)
    unchanged(originals['source_assets']);write(project/'prepared.json',info);emit('LAYA4_PREPARED',info)
    return info


def verify_prepared(project):
    verify_package();project=Path(project);info=read(project/'prepared.json')
    require(info['package_sha256']==package_hash(),'Package changed after prepare')
    require(info['protocol_sha256']==sha(project/'protocol.json'),'Protocol changed after prepare')
    require(info['data_sha256']==sha(PACKAGE/'data/train400k.jsonl'),'Data changed after prepare')
    require(sha(Path(info['kit'])/'base_data/validation1000.jsonl')==VALIDATION_SHA,'Original validation data changed')
    require(sha(Path(info['kit'])/'base_data/questions.json')==QUESTION_SHA,'Original questions changed')
    unchanged(info['source_assets']);unchanged(info['reference_assets'])
    return info


def baseline_matches(result):
    diffs={key:dict(expected=value,actual=result.get(key)) for key,value in EXPECTED.items()
           if (not math.isclose(result.get(key,float('nan')),value,rel_tol=0,abs_tol=1e-6)
               if key=='validation_loss' else result.get(key)!=value)}
    return not diffs,diffs


def smoke_fingerprint(project,hardware_info):
    project=Path(project);info=read(project/'prepared.json')
    return dict(package_sha256=package_hash(),protocol_sha256=sha(project/'protocol.json'),
                data_sha256=info['data_sha256'],source_sha256=START_SHA,validation_sha256=VALIDATION_SHA,
                gpu=hardware_info['gpu'],torch=hardware_info['torch'],cuda=hardware_info['cuda'],packages=hardware_info['packages'])
