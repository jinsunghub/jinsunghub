"""Shared CPU-only file/schedule helpers. Does not touch production."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
REFERENCE_SHA='050c0ec0a92a66928ffbee1738d30d93e191e8b759768c40652636039baa4e43'
START_SHA=REFERENCE_SHA  # Train only a private copy of the selected 1400 weights.


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    path=Path(path);pending=path.with_name(path.name+'.writing')
    pending.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    pending.replace(path)


def verify_bundle():
    manifest=read(ROOT/'bundle-manifest.json')
    for name,expected in manifest['files'].items():
        path=ROOT/name
        assert path.is_file() and sha(path)==expected,'Bundle changed: '+name
    return manifest


def model_snapshot(path,expected):
    path=Path(path)
    assert path.is_dir() and not path.is_symlink()
    for name in ('model.safetensors','rl_agent_config.json','encoder/config.json','tokenizer/tokenizer.json'):
        assert (path/name).is_file(),'Missing model asset: '+str(path/name)
    assert sha(path/'model.safetensors')==expected,'Wrong protected model: '+str(path)
    return {str(p):(p.stat().st_mtime_ns,sha(p)) for p in path.rglob('*') if p.is_file() and p.suffix!='.pyc'}


def assert_unchanged(snapshot):
    for name,(stamp,digest) in snapshot.items():
        path=Path(name)
        assert path.stat().st_mtime_ns==stamp and sha(path)==digest,'Protected source changed: '+name


def private_model(source,dest,expected):
    assert not dest.exists(),'Private candidate directory exists; inspect previous run.'
    shutil.copytree(source,dest)
    assert sha(dest/'model.safetensors')==expected
    return dest


def make_items(tr,tok,path,questions,count):
    # Match the previous trainer: each full query produces eight separately
    # supervised choice records; prototypes share immutable question data.
    templates={};heads={}
    for factor,question in questions.items():
        q=tr.to_internal(factor,question)
        head_ids,_,_=tr.build_head(tok,q,768);heads[factor]=len(head_ids)
        for choice in question['criteria']:
            target=tr.target_from_expected(q,choice)
            item,reason=tr.make_item(tok,q,target,[],768,1024)
            if reason:raise RuntimeError('Invalid fixed question: '+str(reason))
            templates[factor,choice]=item
    items=[];seen=set();counts={f:Counter() for f in questions};maximum=0
    with Path(path).open(encoding='utf-8') as stream:
        for n,row in enumerate(map(json.loads,stream),1):
            assert set(row['choices'])==set(questions) and row['id'] not in seen
            seen.add(row['id'])
            state_ids=tr.encode_state(tok,row['query'],1024)
            assert state_ids and len(state_ids)+max(heads.values())<=1024,'Input would be truncated; refuse altered examples'
            maximum=max(maximum,len(state_ids)+max(heads.values()))
            for f in questions:
                choice=row['choices'][f]
                items.append({**templates[f,choice],'state_ids':state_ids})
                counts[f][choice]+=1
            if n%10000==0:print('PREPARE_ITEMS',Path(path).name,n,'/',count,flush=True)
    assert n==count and len(items)==count*8
    return items,dict(sentences=n,condition_records=len(items),max_sequence_tokens=maximum,
                      per_factor={f:dict(v) for f,v in counts.items()})


def window_offsets(step,total,global_batch=96,micro_batch=1):
    start=step*global_batch;stop=min(total,start+global_batch)
    if start>=stop:raise ValueError('No records left')
    return stop-start,[list(range(i,min(i+micro_batch,stop))) for i in range(start,stop,micro_batch)]


def better(candidate,incumbent):
    return incumbent is None or (candidate['all8_correct'],-candidate['validation_loss'])>(incumbent['all8_correct'],-incumbent['validation_loss'])
