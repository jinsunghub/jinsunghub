import contextlib
import copy
import io
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock
import torch
from common4 import CFG,EXPECTED,START_SHA,baseline_matches,file_lock,read,write,rows
from checkpoints4 import restore_state,restore_histories,commit,verify_pointer
from cpu_offload import CpuAdamWOffload
from synthetic4 import create_row,validate_row,render,norm,FIELDS,SPEC


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Keep config outside Module registration to avoid a self-module cycle.
        self.encoder=torch.nn.Linear(4,6)
        object.__setattr__(self.encoder,'config',TinyConfig())
        self.head=torch.nn.Linear(6,2)
        self.dropout=torch.nn.Dropout(0.25)
    def forward(self,x):return self.head(self.dropout(self.encoder(x)))


class TinyConfig:
    def save_pretrained(self,path):
        path=Path(path);path.mkdir();write(path/'config.json',{'tiny':True})


class TinyTokenizer:
    def save_pretrained(self,path):
        path=Path(path);path.mkdir();write(path/'tokenizer.json',{'tiny':True});write(path/'tokenizer_config.json',{})


def setup(model):
    off=CpuAdamWOffload(model,CFG,chunk_numel=7)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(off.optimizer,T_max=33334,eta_min=1e-7)
    return off,sch


def step(model,off,sch,rng,x,y):
    model.train();model.zero_grad(set_to_none=True)
    scale=1+random.random()*0.01+rng.random()*0.01
    ((model(x)-y).square().mean()*scale).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
    off.pull_gradients();off.optimizer.step();off.push_weights();sch.step();model.zero_grad(set_to_none=True)


def saved(off,sch,rng,n,offsets=None):
    return dict(schema='safealley-laya4-state-v1',update=n,next_global_record=n*96,all_records=3200000,total_updates=33334,
                seed=20261102,world_size=1,global_batch=96,source_sha256=START_SHA,
                protocol_sha256='protocol',data_sha256='data',training=copy.deepcopy(CFG),
                optimizer=copy.deepcopy(off.optimizer.state_dict()),scheduler=copy.deepcopy(sch.state_dict()),
                python_rng=random.getstate(),torch_cpu_rng=torch.get_rng_state(),torch_cuda_rng=torch.get_rng_state(),
                option_rng=rng.getstate(),elapsed_seconds=100.0,history_offsets=offsets or {})


class FourthRunTests(unittest.TestCase):
    def test_fresh_optimizer_has_no_stage3_moments_or_schedule(self):
        off,sch=setup(Tiny())
        self.assertEqual(len(off.optimizer.state),0)
        self.assertEqual(sch.last_epoch,0);self.assertEqual(sch.T_max,33334)
        self.assertEqual([g['lr'] for g in off.optimizer.param_groups],[1e-6,3e-6])
        self.assertEqual(math.ceil(400000*8/96),33334)
        self.assertEqual(3200000%96,32)

    def test_cpu_offloaded_fourth_resume_matches_uninterrupted_dropout(self):
        torch.manual_seed(19);random.seed(19)
        model=Tiny();off,sch=setup(model);rng=random.Random(19)
        x,y=torch.randn(4,4),torch.randn(4,2)
        for _ in range(3):step(model,off,sch,rng,x,y)
        weights=copy.deepcopy(model.state_dict());state=saved(off,sch,rng,3)
        stream=io.BytesIO();torch.save(state,stream);stream.seek(0);state=torch.load(stream,weights_only=True)
        for _ in range(3):step(model,off,sch,rng,x,y)
        expected=copy.deepcopy(model.state_dict());expected_rng=(random.getstate(),torch.get_rng_state().clone(),rng.getstate())
        resumed=Tiny();resumed.load_state_dict(weights);other,scheduler=setup(resumed);rr=random.Random(0)
        with mock.patch.object(torch.cuda,'set_rng_state'):
            update=restore_state(torch,other.optimizer,scheduler,rr,state,'protocol','data',33334)
        self.assertEqual(update,3);other.force_cpu_serial()
        self.assertEqual(scheduler.state_dict(),state['scheduler'])
        for _ in range(3):step(resumed,other,scheduler,rr,x,y)
        for key,tensor in resumed.state_dict().items():torch.testing.assert_close(tensor,expected[key],rtol=0,atol=0)
        self.assertEqual(random.getstate(),expected_rng[0]);self.assertTrue(torch.equal(torch.get_rng_state(),expected_rng[1]));self.assertEqual(rr.getstate(),expected_rng[2])

    def test_resume_rejects_stage3_state_and_wrong_data_position(self):
        off,sch=setup(Tiny());rng=random.Random(1);state=saved(off,sch,rng,0)
        for key,value in [('schema','stage3'),('data_sha256','other'),('protocol_sha256','other'),('next_global_record',96),('seed',1),('global_batch',48)]:
            bad=copy.deepcopy(state);bad[key]=value
            with self.assertRaises(RuntimeError),mock.patch.object(torch.cuda,'set_rng_state'):
                restore_state(torch,off.optimizer,sch,rng,bad,'protocol','data',33334)
        bad=copy.deepcopy(state);bad['scheduler']['T_max']=16667
        with self.assertRaises(RuntimeError):restore_state(torch,off.optimizer,sch,rng,bad,'protocol','data',33334)

    def test_baseline_mismatch_blocks_even_small_accuracy_change(self):
        self.assertTrue(baseline_matches(EXPECTED)[0])
        for key,value in [('all8_correct',955),('condition_correct',7955),('omissions',44),('validation_loss',0.042)]:
            changed=dict(EXPECTED,**{key:value});self.assertFalse(baseline_matches(changed)[0])
        self.assertTrue(baseline_matches(dict(EXPECTED,validation_loss=EXPECTED['validation_loss']+1e-8))[0])

    def test_log_rollback_preserves_tail_and_exact_committed_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);committed=b'{"update":100}\n';extra=b'{"update":101}\n{"upd'
            (run/'updates.jsonl').write_bytes(committed+extra)
            archived=restore_histories(run,{'updates.jsonl':len(committed),'validation-metrics.jsonl':0})
            self.assertEqual((run/'updates.jsonl').read_bytes(),committed)
            self.assertEqual((Path(archived)/'updates.jsonl').read_bytes(),committed+extra)
            with self.assertRaises(RuntimeError):restore_histories(run,{'updates.jsonl':10000})

    def test_atomic_checkpoint_and_gc_keep_best_separate_from_last_final(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);model=Tiny();off,sch=setup(model);rng=random.Random(1)
            bestmetric={'all8_correct':956,'validation_loss':0.04}
            first=commit(run,model,TinyTokenizer(),{},off,saved(off,sch,rng,0),bestmetric,choose_best=True)
            second=commit(run,model,TinyTokenizer(),{},off,saved(off,sch,rng,1),{'all8_correct':900,'validation_loss':0.1},choose_best=True,final=True)
            self.assertEqual(second['best'],first['best']);self.assertNotEqual(second['last']['path'],second['best']['path'])
            self.assertEqual(second['last'],second['final']);verify_pointer(run,second['last'])
            self.assertEqual(len(list((run/'checkpoints').glob('update-*'))),2)
            broken=Path(second['last']['path'])/'training_state.pt';broken.write_bytes(b'corrupted')
            with self.assertRaises(RuntimeError):verify_pointer(run,second['last'])

    def test_failure_before_index_replace_keeps_previous_checkpoint(self):
        import checkpoints4
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);model=Tiny();off,sch=setup(model);rng=random.Random(1);metric={'all8_correct':956,'validation_loss':0.04}
            before=commit(run,model,TinyTokenizer(),{},off,saved(off,sch,rng,0),metric,choose_best=True)
            original_write=checkpoints4.write
            def fail_index(path,value):
                if Path(path).name=='checkpoints.json':raise OSError('simulated power loss before index commit')
                return original_write(path,value)
            with mock.patch.object(checkpoints4,'write',side_effect=fail_index),self.assertRaises(OSError):
                commit(run,model,TinyTokenizer(),{},off,saved(off,sch,rng,1),metric,choose_best=True)
            self.assertEqual(read(run/'checkpoints.json'),before);verify_pointer(run,before['last'])

    def test_duplicate_worker_kernel_lock_is_exclusive(self):
        with tempfile.TemporaryDirectory() as temp:
            with file_lock(Path(temp)/'worker.lock'):
                with self.assertRaises(RuntimeError):
                    with file_lock(Path(temp)/'worker.lock'):pass
            with file_lock(Path(temp)/'worker.lock'):pass

    def test_composition_labels_cover_all_categories_and_tampering_rejected(self):
        questions=read(Path(__file__).parents[1]/'questions.json');rng=random.Random(7)
        for category in SPEC:
            for n in range(60):
                row,skeleton=create_row(rng,category,n);validate_row(row,questions)
                if category=='partial':self.assertEqual(list(row['choices'].values()).count('pending'),1)
                if category in ('neutral','nonrequest'):self.assertEqual(set(row['choices'].values()),{'skip'})
                if category.startswith('compound'):self.assertEqual(sum(c!='skip' for c in row['choices'].values()),int(category[-1]))
                row['choices']['distance']='pending' if row['choices']['distance']!='pending' else 'skip'
                with self.assertRaises(ValueError):validate_row(row,questions)


if __name__=='__main__':unittest.main()
