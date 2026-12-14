"""Same raw FP32 scoring as stage 3, plus factor breakdowns and measured inference time."""
import json
import os
from pathlib import Path
import random
import time
import uuid
from collections import Counter


def evaluate(tr,torch,model,tok,items,rows,questions,update,arm,output=None):
    device=torch.device('cuda:0');factors=tuple(questions);was_training=model.training
    python_rng=random.getstate();predictions=[];probabilities=[];loss_sum=0.
    try:
        with torch.random.fork_rng(devices=[0]):
            model.eval()
            torch.cuda.synchronize();started=time.perf_counter()
            with torch.no_grad():
                for offset in range(len(items)):
                    item=items[offset]
                    batch=tr.collate_items([[tr.encode_item(tok,item,1024,768)]],tok.pad_token_id)
                    logits=tr._forward(model,batch,device,False,False)
                    mask=batch['marker_mask'].to(device);target=batch['target'].to(device)
                    loss=tr.soft_ce_loss(logits,target,mask)
                    if not torch.isfinite(loss).item():raise RuntimeError('Non-finite validation loss')
                    loss_sum+=float(loss)
                    masked=logits.masked_fill(~mask,-1e4)
                    predictions.append(int(masked.argmax(-1).item()))
                    if output is not None:probabilities.extend(masked.softmax(-1).cpu().tolist())
                    if (offset+1)%800==0:print('EVAL_PROGRESS',arm,offset+1,'/',len(items),flush=True)
            torch.cuda.synchronize();elapsed=time.perf_counter()-started
    finally:
        model.train(was_training);random.setstate(python_rng)
    counts=Counter();per_factor={f:Counter() for f in factors};confusion={f:{} for f in factors}
    records=[];active={'apply','avoid','minimize','day','night'};condition_correct=0;all8=0
    for i,row in enumerate(rows):
        expected=row['choices'];actual={};answers={}
        for j,factor in enumerate(factors):
            labels=list(questions[factor]['criteria']);choice=labels[predictions[i*8+j]];gold=expected[factor];actual[factor]=choice
            correct=choice==gold;condition_correct+=correct;per_factor[factor]['correct']+=correct;per_factor[factor]['total']+=1
            for name,error in (('omissions',gold in active and choice not in active),
                               ('extra',gold not in active and choice in active),
                               ('direction',gold in active and choice in active and choice!=gold)):
                counts[name]+=error;per_factor[factor][name]+=error
            cells=confusion[factor].setdefault(gold,{});cells[choice]=cells.get(choice,0)+1
            if output is not None:answers[factor]=dict(choice=choice,probabilities=dict(zip(labels,probabilities[i*8+j][:len(labels)])))
        all8+=expected==actual
        if output is not None:records.append(dict(id=row['id'],query=row['query'],expected=expected,predicted=actual,answers=answers,all8_correct=expected==actual))
    metrics=dict(update=update,arm=arm,validation_loss=loss_sum/len(items),condition_correct=condition_correct,condition_total=len(items),
                 all8_correct=all8,sentences=len(rows),sentence_accuracy=all8/len(rows),condition_accuracy=condition_correct/len(items),
                 omissions=counts['omissions'],extra=counts['extra'],direction=counts['direction'],
                 per_factor={f:dict(**v,accuracy=v['correct']/v['total']) for f,v in per_factor.items()},confusion=confusion,
                 inference_seconds=elapsed,inference_ms_per_sentence=1000*elapsed/len(rows),
                 timing_scope='FP32 forward + per-item collation/transfers, excludes model load and data tokenization',
                 validation_batch=1,rng_preserved=True,fastapi_correction=False)
    if output is not None:
        path=Path(output);pending=path.with_name(path.name+'.writing-'+uuid.uuid4().hex)
        with pending.open('x',encoding='utf-8',newline='\n') as stream:
            for row in records:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            stream.flush();os.fsync(stream.fileno())
        os.replace(pending,path)
    return metrics
