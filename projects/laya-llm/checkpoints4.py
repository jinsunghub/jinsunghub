"""Atomic small checkpoint index over immutable generations, with committed log offsets."""
import gc
import os
from pathlib import Path
import shutil
import time
import uuid
from common4 import append,read,write,require,sha,CFG
from runtime_helpers import better

HISTORIES=('updates.jsonl','validation-metrics.jsonl')


def history_offsets(run):
    return {name:(Path(run)/name).stat().st_size if (Path(run)/name).exists() else 0 for name in HISTORIES}


def restore_histories(run,offsets):
    run=Path(run);archive=None
    for name,offset in offsets.items():
        path=run/name
        require(offset>=0 and (path.stat().st_size if path.exists() else 0)>=offset,'Committed history is missing: '+name)
        if path.exists() and path.stat().st_size>offset:
            if archive is None:
                archive=run/'recovery-history'/uuid.uuid4().hex;archive.mkdir(parents=True)
            shutil.copy2(path,archive/name)
            with path.open('r+b') as stream:stream.truncate(offset);stream.flush();os.fsync(stream.fileno())
    return str(archive) if archive else None


def commit(run,model,tok,model_cfg,offload,state,metrics,choose_best=False,final=False):
    from safetensors.torch import save_file
    import torch
    run=Path(run);index_path=run/'checkpoints.json'
    index=read(index_path) if index_path.exists() else dict(last=None,best=None,final=None)
    require(shutil.disk_usage(run).free>=8*1024**3,'Need >=8GiB free to safely commit the next checkpoint')
    update=state['update'];tag=f'update-{update:06}-{uuid.uuid4().hex[:12]}'
    parent=run/'checkpoints';parent.mkdir(exist_ok=True)
    pending=parent/('.pending-'+tag);pending.mkdir()
    save_file(offload.checkpoint_weights(),str(pending/'model.safetensors'))
    model.encoder.config.save_pretrained(str(pending/'encoder'));tok.save_pretrained(str(pending/'tokenizer'))
    write(pending/'rl_agent_config.json',dict(model_cfg,max_len=1024,head_max_len=768))
    state=dict(state,history_offsets=history_offsets(run))
    # torch serialization stores only the ordinary optimizer state_dict, never the subclass.
    with (pending/'training_state.pt').open('wb') as stream:
        torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
    pointer=dict(update=update,path=str((parent/tag).resolve()),sha256=sha(pending/'model.safetensors'),
                 training_state_sha256=sha(pending/'training_state.pt'),metrics=metrics,
                 owner_run=str(run.resolve()),elapsed_seconds=state['elapsed_seconds'])
    write(pending/'checkpoint.json',pointer)
    pending.rename(parent/tag)
    index['last']=pointer
    if choose_best and (index['best'] is None or better(metrics,index['best']['metrics'])):index['best']=pointer
    if final:index['final']=pointer
    require(index['best'] is not None,'The baseline checkpoint must initialize best')
    # Single atomic commit of last, best and final: no split pointer updates after a crash.
    write(index_path,index)
    garbage_collect(run,index)
    return index


def garbage_collect(run,index):
    run=Path(run).resolve();retained={Path(p['path']).resolve() for p in index.values() if p}
    for path in (run/'checkpoints').glob('update-*'):
        if path.resolve() in retained or path.is_symlink():continue
        metadata=path/'checkpoint.json'
        if not metadata.is_file():continue
        if read(metadata).get('owner_run')!=str(run):continue
        require(path.resolve().parent==run/'checkpoints','Unsafe checkpoint cleanup path')
        shutil.rmtree(path)


def verify_pointer(run,pointer):
    path=Path(pointer['path']).resolve();run=Path(run).resolve()
    require(path.parent==run/'checkpoints' and pointer['owner_run']==str(run),'Checkpoint points outside this run')
    require(sha(path/'model.safetensors')==pointer['sha256'],'Corrupt fourth-run checkpoint weights')
    require(sha(path/'training_state.pt')==pointer['training_state_sha256'],'Corrupt fourth-run optimizer/RNG state')
    return path


def restore_state(torch,optimizer,scheduler,option_rng,state,protocol_sha,data_sha,total):
    from common4 import CFG,START_SHA
    require(state['schema']=='safealley-laya4-state-v1','Not a fourth-run checkpoint; stage-3 resume is forbidden')
    require(state['protocol_sha256']==protocol_sha and state['data_sha256']==data_sha,'Resume data/config mismatch')
    require(state['training']==CFG and state['total_updates']==total,'Resume settings/schedule mismatch')
    require(state['seed']==20261102 and state['world_size']==1 and state['global_batch']==96,
            'Resume seed/world size/global batch mismatch')
    require(state['all_records']==3200000 and state['source_sha256']==START_SHA,'Wrong fourth-run data or stage-3 parent')
    update=state['update'];require(type(update) is int and 0<=update<=total,'Invalid checkpoint update')
    require(state['next_global_record']==min(update*96,state['all_records']),'Wrong resume data position')
    require(state['scheduler']['T_max']==total and state['scheduler']['last_epoch']==update,'Wrong cosine schedule position')
    scheduler.load_state_dict(state['scheduler']);optimizer.load_state_dict(state['optimizer'])
    expected=state['scheduler']['_last_lr']
    require(len(expected)==2 and all(abs(g['lr']-lr)<1e-15 for g,lr in zip(optimizer.param_groups,expected)),'Resume LR mismatch')
    # Restore RNG last: loading models and constructing optimizer/scheduler may consume RNG.
    import random
    random.setstate(state['python_rng']);torch.set_rng_state(state['torch_cpu_rng'])
    torch.cuda.set_rng_state(state['torch_cuda_rng'],device=0);option_rng.setstate(state['option_rng'])
    return update
