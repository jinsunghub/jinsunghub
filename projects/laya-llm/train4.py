"""Stage 4: fresh supervised training from stage-3 best weights; exact state resume within stage 4."""
import gc
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import uuid
from array import array

os.environ.update(USE_TF='0',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  PYTHONDONTWRITEBYTECODE='1',HF_HUB_DISABLE_TELEMETRY='1')
sys.dont_write_bytecode=True
from common4 import (PACKAGE,CFG,START_SHA,EXPECTED,read,write,sha,rows,require,emit,append,
                     verify_prepared,hardware,smoke_fingerprint,baseline_matches,copy_assets,unchanged)
from cpu_offload import CpuAdamWOffload,require_memory,host_memory
from compact_items import make_compact_items
from runtime_helpers import make_items,window_offsets,better
from checkpoints4 import commit,restore_state,restore_histories,verify_pointer,history_offsets
from evaluate4 import evaluate


def configure(torch,seed):
    torch.set_num_threads(4);random.seed(seed);torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False


def runtime(kit):
    sys.path.insert(0,str(Path(kit)/'laya_source'))
    import torch
    from laya import train as tr
    return torch,tr


def load_model(torch,tr,checkpoint):
    model,tok,cfg=tr.load_checkpoint(str(checkpoint))
    for parameter in model.parameters():parameter.requires_grad_(True)
    model.to(torch.device('cuda:0'))
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.head_checkpointing=True
    return model,tok,cfg


def single_update(torch,tr,model,tok,items,order,option_rng,offload,scheduler,step):
    device=torch.device('cuda:0');optimizer=offload.optimizer
    model.train();model.zero_grad(set_to_none=True);optimizer.zero_grad(set_to_none=True)
    count,parts=window_offsets(step,len(items),96,CFG['micro_batch'])
    loss_sum=0.;lr_used=[group['lr'] for group in optimizer.param_groups]
    torch.cuda.synchronize();started=time.perf_counter()
    for offsets in parts:
        selected=[items[order[i]] for i in offsets]
        encoded=[tr.encode_item(tok,it,1024,768,tr.draw_option_order(it,option_rng,['choice'])) for it in selected]
        batch=tr.collate_items([encoded],tok.pad_token_id)
        logits=tr._forward(model,batch,device,False,False)
        loss=tr.soft_ce_loss(logits,batch['target'].to(device),batch['marker_mask'].to(device))
        require(torch.isfinite(loss).item(),'Non-finite training loss')
        (loss*(len(offsets)/count)).backward();loss_sum+=float(loss.detach())*len(offsets)
    torch.nn.utils.clip_grad_norm_(model.parameters(),CFG['grad_clip'],foreach=False)
    require_memory(1.0);offload.pull_gradients();optimizer.step();offload.push_weights();scheduler.step()
    optimizer.zero_grad(set_to_none=True);model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return dict(batch_train_loss=loss_sum/count,encoder_lr_used=lr_used[0],head_lr_used=lr_used[1],
                actual_batch=count,update_seconds=time.perf_counter()-started)


def state_dict(torch,offload,scheduler,option_rng,update,all_records,total,project,elapsed,train_seconds,validation_seconds,validation_count,metrics):
    return dict(schema='safealley-laya4-state-v1',update=update,next_global_record=min(update*96,all_records),
                all_records=all_records,total_updates=total,seed=20261102,world_size=1,global_batch=96,
                optimizer=offload.optimizer.state_dict(),scheduler=scheduler.state_dict(),python_rng=random.getstate(),
                torch_cpu_rng=torch.get_rng_state(),torch_cuda_rng=torch.cuda.get_rng_state(),option_rng=option_rng.getstate(),
                training=CFG,protocol_sha256=sha(Path(project)/'protocol.json'),
                data_sha256=read(Path(project)/'prepared.json')['data_sha256'],source_sha256=START_SHA,
                elapsed_seconds=elapsed,train_seconds=train_seconds,validation_seconds=validation_seconds,
                validation_count=validation_count,metrics=metrics)


def validate_baseline(result,project,run):
    ok,difference=baseline_matches(result)
    report=dict(state='match' if ok else 'baseline_mismatch',expected=EXPECTED,actual=result,differences=difference,
                source_update=9500,source_sha256=START_SHA,loss_absolute_tolerance=1e-6,main_training_started=False)
    write(Path(run)/'baseline-check.json',report)
    if not ok:
        write(Path(project)/'baseline-mismatch.json',report)
        emit('LAYA4_BASELINE_MISMATCH_MAIN_BLOCKED',report)
        raise RuntimeError('Update-0 validation differs from stage-3 update 9500. No training updates were run. Inspect baseline-check.json.')
    emit('LAYA4_BASELINE_MATCH',dict(all8_correct=result['all8_correct'],condition_correct=result['condition_correct'],validation_loss=result['validation_loss']))


def train(project,smoke=False,resume=False):
    project=Path(project);info=verify_prepared(project);kit=Path(info['kit'])
    require_memory(7.0);hw=hardware(kit,project);emit('LAYA4_GPU_READY',hw)
    fingerprint=smoke_fingerprint(project,hw)
    if not smoke:
        report=read(project/'smoke-report.json')
        require(report['state']=='complete' and report['fingerprint']==fingerprint,'Run a matching Smoke before Start/Resume')
    run=project/('smoke-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8] if smoke else 'run')
    if resume:
        require(run.is_dir(),'No fourth-run directory to resume')
        require(not (run/'summary.json').is_file(),'Fourth training already completed; use Status')
    else:
        require(not run.exists(),'Fourth-run directory exists. Use Status or Resume, never Start again')
        run.mkdir()
    write(project/'latest-run.json',dict(path=str(run),mode='smoke' if smoke else 'train'))
    write(run/'status.json',dict(state='preflight',mode='smoke' if smoke else 'train',production_changed=False))
    torch,tr=runtime(kit);configure(torch,20261102)
    index=read(run/'checkpoints.json') if (run/'checkpoints.json').is_file() else None
    if resume and index and index['last']['update']==read(project/'protocol.json')['total_updates']:
        require(index.get('final') is not None,'Final checkpoint pointer is missing')
        verify_pointer(run,index['last'])
        finish(project,run,torch,tr,info,hw,index,index['last'].get('elapsed_seconds',0))
        return
    all_rows=list(rows(kit/'base_data/validation1000.jsonl'));questions=read(PACKAGE/'questions.json')
    working=run/('working-model-'+uuid.uuid4().hex[:8])
    if resume and index:
        last=verify_pointer(run,index['last']);copy_assets(last,working,index['last']['sha256'])
    else:
        require(not resume or not (run/'updates.jsonl').exists() or (run/'updates.jsonl').stat().st_size==0,
                'No committed checkpoint but update history exists; inspect it instead of starting over')
        if resume:restore_histories(run,{name:0 for name in ('updates.jsonl','validation-metrics.jsonl')})
        copy_assets(project/'reference_9500',working)
    model,tok,model_cfg=load_model(torch,tr,working)
    # Tokenize once per sentence; compact input retains no 3.2M list of dictionaries.
    write(run/'status.json',dict(state='encoding_inputs',mode='smoke' if smoke else 'train',production_changed=False))
    data_audit=read(project/'local-data-audit.json')
    train_items,token_audit=make_compact_items(tr,tok,PACKAGE/'data/train400k.jsonl',questions,data_audit['sentences'])
    all_records=len(train_items);total=math.ceil(all_records/96)
    require(all_records==3200000 and total==read(project/'protocol.json')['total_updates'],'Actual data/update schedule mismatch')
    val_items,val_audit=make_items(tr,tok,kit/'base_data/validation1000.jsonl',questions,1000)
    write(run/'input-audit.json',dict(training=token_audit,validation=val_audit,total_updates=total,
                                    compact_storage_mib=train_items.storage_bytes()/1024**2))
    order=array('I',range(all_records));random.Random(20261102).shuffle(order);option_rng=random.Random(20261102)
    offload=CpuAdamWOffload(model,CFG);optimizer=offload.optimizer;offload.force_cpu_serial()
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total,eta_min=CFG['min_lr'])
    start_update=0;elapsed_before=0.;train_seconds=0.;validation_seconds=0.;validation_count=0
    started=time.perf_counter();session=uuid.uuid4().hex[:12]
    try:
        if resume and index:
            state=torch.load(last/'training_state.pt',map_location='cpu',weights_only=True)
            start_update=restore_state(torch,optimizer,scheduler,option_rng,state,sha(project/'protocol.json'),info['data_sha256'],total)
            offload.force_cpu_serial()
            archive=restore_histories(run,state['history_offsets']);emit('HISTORY_RECONCILED',dict(committed_update=start_update,archived_uncommitted=archive))
            elapsed_before=state['elapsed_seconds'];train_seconds=state['train_seconds']
            validation_seconds=state['validation_seconds'];validation_count=state['validation_count'];after=state['metrics'];del state
            emit('LAYA4_RESUME_STATE_LOADED',dict(from_update=start_update,next_update=start_update+1,next_global_record=min(start_update*96,all_records),total_updates=total))
        else:
            require(not optimizer.state and scheduler.last_epoch==0,'Fourth run must start with a NEW optimizer and scheduler')
            require([g['lr'] for g in optimizer.param_groups]==[1e-6,3e-6],'Wrong fresh starting learning rates')
            emit('LAYA4_UPDATE0_VALIDATION_START',dict(sentences=1000,source_update=9500))
            after=evaluate(tr,torch,model,tok,val_items,all_rows,questions,0,'validation',run/'baseline-validation-predictions.jsonl')
            validate_baseline(after,project,run);append(run/'validation-metrics.jsonl',after)
            validation_seconds+=after['inference_seconds'];validation_count+=1
            state=state_dict(torch,offload,scheduler,option_rng,0,all_records,total,project,time.perf_counter()-started,train_seconds,validation_seconds,validation_count,after)
            index=commit(run,model,tok,model_cfg,offload,state,after,choose_best=True);del state
            write(run/'initialization.json',dict(source_update=9500,source_sha256=START_SHA,optimizer_new=True,scheduler_new=True,
                                                inherited_stage3_optimizer=False,training=CFG,total_updates=total,all_records=all_records))
            emit('LAYA4_NEW_OPTIMIZER_READY',dict(update=0,encoder_lr=1e-6,head_lr=3e-6,T_max=total,all_records=all_records))
        # Clear a stop request only through the explicit Resume launcher, before the worker starts.
        limit=2 if smoke else total
        torch.cuda.reset_peak_memory_stats()
        if not smoke and (project/'stop.request.json').exists():
            write(run/'status.json',dict(state='paused',update=start_update,total_updates=total,
                                        resume_from_update=start_update,best=index['best'],production_changed=False))
            emit('LAYA4_PAUSED',dict(update=start_update));return
        for step in range(start_update,limit):
            update=step+1
            part=single_update(torch,tr,model,tok,train_items,order,option_rng,offload,scheduler,step)
            train_seconds+=part['update_seconds'];elapsed=elapsed_before+time.perf_counter()-started
            remaining_validations=math.ceil((total-update)/100)
            eta=(train_seconds/update)*(total-update)+(validation_seconds/max(validation_count,1))*remaining_validations
            row=dict(update=update,total_updates=total,schedule_total_updates=total,records_processed=min(update*96,all_records),
                     progress_percent=100*min(update*96,all_records)/all_records,**part,elapsed_seconds=elapsed,
                     session_elapsed_seconds=time.perf_counter()-started,session_id=session,session_updates=update-start_update,
                     resumed_from_update=start_update,eta_seconds=eta,global_batch=96,world_size=1,
                     optimizer_device='cpu',precision='FP32',validation_batch=1,
                     available_ram_gib=host_memory()[1]/1024**3,gradient_chunk_numel=262144,fastapi_correction=False,production_changed=False)
            append(run/'updates.jsonl',row);write(run/'status.json',dict(state='training',mode='smoke' if smoke else 'train',**row));emit('TRAIN_UPDATE',row)
            should_validate=(not smoke and (update%100==0 or update==total))
            if should_validate:
                write(run/'status.json',dict(state='validating',update=update,total_updates=total,production_changed=False))
                emit('VALIDATION_START',dict(update=update,sentences=1000))
                after=evaluate(tr,torch,model,tok,val_items,all_rows,questions,update,'validation')
                append(run/'validation-metrics.jsonl',after);validation_seconds+=after['inference_seconds'];validation_count+=1;emit('VALIDATION',after)
            stopped=(project/'stop.request.json').exists() and not smoke and update<total
            if should_validate or smoke or stopped:
                state=state_dict(torch,offload,scheduler,option_rng,update,all_records,total,project,
                                 elapsed_before+time.perf_counter()-started,train_seconds,validation_seconds,validation_count,after)
                index=commit(run,model,tok,model_cfg,offload,state,after,choose_best=should_validate,final=(update==total));del state
                emit('CHECKPOINT_COMMITTED',dict(update=update,last=index['last'],best=index['best'],final=index['final']))
            if stopped:
                write(run/'status.json',dict(state='paused',update=update,total_updates=total,resume_from_update=update,
                                            best=index['best'],production_changed=False))
                unchanged(info['source_assets']);unchanged(info['reference_assets']);emit('LAYA4_PAUSED',dict(update=update));return
            if smoke and update==1:
                # Real-device save/load test; discard all old tensor owners first to bound RAM.
                state_path=Path(index['last']['path'])/'training_state.pt'
                optimizer=scheduler=offload=model=None;gc.collect();torch.cuda.empty_cache()
                roundtrip=run/'roundtrip-model'
                copy_assets(index['last']['path'],roundtrip,index['last']['sha256'])
                model,tok,model_cfg=load_model(torch,tr,roundtrip)
                offload=CpuAdamWOffload(model,CFG);optimizer=offload.optimizer
                scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total,eta_min=CFG['min_lr'])
                state=torch.load(state_path,map_location='cpu',weights_only=True)
                restored=restore_state(torch,optimizer,scheduler,option_rng,state,sha(project/'protocol.json'),info['data_sha256'],total)
                require(restored==1,'Smoke checkpoint did not restore update 1')
                require(torch.equal(torch.get_rng_state(),state['torch_cpu_rng']),'Smoke CPU RNG restore mismatch')
                require(torch.equal(torch.cuda.get_rng_state(),state['torch_cuda_rng']),'Smoke CUDA RNG restore mismatch')
                require(option_rng.getstate()==state['option_rng'],'Smoke option-order RNG restore mismatch')
                require({float(v['step']) for v in optimizer.state.values()}=={1.0},'Smoke optimizer step/moments were reset')
                offload.force_cpu_serial();del state
                emit('LAYA4_SMOKE_RESUME_OK',dict(restored_update=1,next_update=2))
        if smoke:
            # Exercise the longest training input with backward, without another optimizer update.
            # Probe ALL question heads on the longest tokenized state, not only head 0.
            # Different head lengths can determine the actual VRAM peak.
            for factor_index in range(8):
                longest=train_items[train_items.longest_row*8+factor_index]
                model.train();model.zero_grad(set_to_none=True)
                batch=tr.collate_items([[tr.encode_item(tok,longest,1024,768)]],tok.pad_token_id)
                logits=tr._forward(model,batch,torch.device('cuda:0'),False,False)
                probe=tr.soft_ce_loss(logits,batch['target'].to('cuda:0'),batch['marker_mask'].to('cuda:0'))
                require(torch.isfinite(probe).item(),'Non-finite longest-input smoke loss');probe.backward();torch.cuda.synchronize();model.zero_grad(set_to_none=True)
            i=max(range(1000),key=lambda n:len(val_items[n*8]['state_ids']))
            validation_probe=evaluate(tr,torch,model,tok,val_items[i*8:(i+1)*8],[all_rows[i]],questions,2,'smoke-validation')
            result=dict(state='complete',fingerprint=fingerprint,baseline=read(run/'baseline-check.json'),trial_updates=2,
                        optimizer_scheduler_rng_roundtrip=True,global_batch=96,micro_batch=1,grad_accum=96,
                        precision='FP32',optimizer_device='cpu',longest_backward_passed=True,longest_backward_factors=list(questions),validation_probe=validation_probe,
                        peak_torch_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                        peak_torch_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
                        compact_input_mib=train_items.storage_bytes()/1024**2,
                        trial_seconds_per_update=train_seconds/2,rough_update_only_hours=train_seconds/2*total/3600,
                        total_updates=total,main_training_started=False,original_models_unchanged=True)
            unchanged(info['source_assets']);unchanged(info['reference_assets'])
        else:
            elapsed=elapsed_before+time.perf_counter()-started
    finally:
        # All heavy owners (including the offloader/optimizer reference cycle) must be collected.
        if smoke and 'probe' in locals():del probe,logits,batch
        del optimizer,scheduler,offload,model
        gc.collect();torch.cuda.empty_cache()
        if working.is_dir() and not working.is_symlink() and working.resolve().parent==run.resolve():shutil.rmtree(working)
        roundtrip=run/'roundtrip-model'
        if roundtrip.is_dir() and not roundtrip.is_symlink() and roundtrip.resolve().parent==run.resolve():shutil.rmtree(roundtrip)
    if smoke:
        # Remove only tensors created for this disposable trial; keep reports and JSONL logs.
        for path in (run/'checkpoints',working):
            if path.is_dir() and not path.is_symlink() and path.resolve().parent==run.resolve():shutil.rmtree(path)
        write(run/'trial-tensors-removed.json',dict(disposable_trial_only=True,training_checkpoints_not_reusable=True))
        write(project/'smoke-report.json',result);write(run/'status.json',result);emit('LAYA4_SMOKE_COMPLETE_MAIN_NOT_STARTED',result)
        return
    del train_items,order;gc.collect();torch.cuda.empty_cache()
    finish(project,run,torch,tr,info,hw,index,elapsed)


def finish(project,run,torch,tr,info,hw,index,elapsed):
    project=Path(project);run=Path(run);started=time.perf_counter();questions=read(PACKAGE/'questions.json')
    write(run/'status.json',dict(state='final_comparison',update=index['last']['update'],production_changed=False))
    comparison={};holdout=Path(info['kit'])/'base_data/holdout1000.jsonl'
    for arm,source,expected,update in (
        ('reference9500',project/'reference_9500',START_SHA,0),
        ('fourth_best',Path(index['best']['path']),index['best']['sha256'],index['best']['update'])):
        private=run/('compare-'+arm+'-'+uuid.uuid4().hex[:8]);copy_assets(source,private,expected)
        current,tok,cfg=tr.load_checkpoint(str(private));current.to('cuda:0');results={}
        for split,path in [('validation',Path(info['kit'])/'base_data/validation1000.jsonl'),('holdout',holdout)]:
            if not path.is_file():continue
            split_rows=list(rows(path));require(len(split_rows)==1000,'Wrong comparison split size')
            items,audit=make_items(tr,tok,path,questions,1000)
            metric=evaluate(tr,torch,current,tok,items,split_rows,questions,update,arm+'-'+split,
                            run/(arm+'-'+split+'-predictions.jsonl'))
            metric['split_sha256']=sha(path);results[split]=metric;emit('FINAL_COMPARISON',dict(model=arm,split=split,metrics=metric))
        comparison[arm]=dict(checkpoint_sha256=expected,source_stage3_update=9500,**results)
        del current,tok;gc.collect();torch.cuda.empty_cache();shutil.rmtree(private)
    unchanged(info['source_assets']);unchanged(info['reference_assets'])
    result=dict(state='complete',train_sentences=400000,condition_records=3200000,epochs=1,updates=index['last']['update'],
                source_stage3_update=9500,source_sha256=START_SHA,best=index['best'],last=index['last'],final=index['final'],
                baseline=read(run/'baseline-check.json')['actual'],comparison=comparison,
                protocol=read(project/'protocol.json'),data_sha256=info['data_sha256'],physical_gpu=hw['gpu'],
                wall_seconds=elapsed+time.perf_counter()-started,fastapi_correction=False,
                holdout_used_for_selection=False,holdout_previously_observed_in_stage3=holdout.is_file(),
                production_changed=False,automatic_deployment=False,original_models_unchanged=True)
    write(run/'summary.json',result);write(run/'status.json',result);emit('LAYA4_400K_COMPLETE',result)
