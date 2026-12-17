import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import yaml

from tap2drum.common import ROOT,digest
from tap2drum.codec import metadata,encode,decode,load_dac,target_audio
from train.model import ScaledTRIA,align,generate,masks,objective
from train.metrics import counts,scores,selection
from train.runtime import rate,schedule,optimizer,checkpoint,restore,update
from train.smoke import tiny,synthetic_batches
from train.validation import ce_validation,protocol


def config():
    return yaml.safe_load((ROOT/'configs/scaled_tria.yaml').read_text())


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)
        self.cfg = tiny(config())
        self.model = ScaledTRIA(self.cfg).eval()
        self.b = next(synthetic_batches(3))
        self.b['levels'] = torch.tensor([0,2,8])
        self.b['mask'][0] = True
        self.b['text_mask'][:,-1] = False
        self.b['valid'][:,-2:] = False

    def logits(self):
        b = self.b
        return self.model(b['codes'],b['levels'],b['mask'],b['h'],b['states'],b['text_mask'],b['valid'])[0]

    def test_architecture(self):
        m = ScaledTRIA(config())
        self.assertEqual(m.counts()['trainable'],104401408)
        self.assertEqual(len(m.blocks),14)
        self.assertTrue(all(b.cross_attention.heads==b.self_attention.heads==10 for b in m.blocks))
        self.assertEqual(len(m.token_embeddings),9)
        self.assertEqual(len(m.output_heads),9)
        self.assertEqual(m.text_projection(torch.ones(1,3,768)).shape,(1,3,640))

    def test_no_leakage(self):
        b = self.b
        original = self.logits()
        for i,c in enumerate(b['levels']):
            b['codes'][i,c+1:] = -1
            b['codes'][i,c,b['mask'][i]] = -1
        b['codes'][:,:,-2:] = -1
        b['states'][:,-1] = 500
        torch.testing.assert_close(self.logits(),original)
        b['states'][:,0] += 5
        self.assertFalse(torch.allclose(self.logits(),original))

    def test_masked_injection(self):
        b = self.b
        def inputs(h):
            return self.model.inputs(b['codes'],b['levels'],b['mask'],h,b['valid'])[0]
        x,y = inputs(b['h']),inputs(b['h']*0)
        torch.testing.assert_close(x[~b['mask']],y[~b['mask']])
        self.assertFalse(torch.equal(x,y))
        self.model.train()
        self.model.condition_dropout = 1.
        torch.testing.assert_close(inputs(b['h']),inputs(b['h']*0))

    def test_lengths_alignment(self):
        for n,frames in [(300,517),(500,862)]:
            h = torch.zeros(1,3,n)
            h[:,:,100] = 1
            peak = align(h,frames)[0,0].argmax().item()
            self.assertLess(abs((peak+.5)*512/44100-2),.006)
            z = torch.ones(1,frames,dtype=torch.bool)
            logits,_ = self.model(torch.zeros(1,9,frames,dtype=torch.long),torch.tensor([0]),z,
                                h,self.b['states'][:1],self.b['text_mask'][:1],z)
            self.assertEqual(logits.shape,(1,frames,1024))
            self.assertTrue(torch.isfinite(logits).all())

    def test_objective(self):
        b = self.b
        b['mask'][1,1:] = False
        b['mask'][1,0] = True
        b['codes'][:,:,-2:] = -99
        loss,rows = objective(self.model,b)
        logits = self.logits()
        terms = []
        for i,c in enumerate(b['levels']):
            mask = b['mask'][i]&b['valid'][i]
            terms.append(torch.nn.functional.cross_entropy(logits[i,mask],b['codes'][i,c,mask]))
        torch.testing.assert_close(loss,torch.stack(terms).mean())
        self.assertEqual(rows[1,2],1)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))

    def test_generation(self):
        b = self.b
        self.model.train()
        seen = []
        def observe(module,args):
            codes,levels,mask = args[:3]
            i = levels[0].item()
            self.assertTrue(torch.all(codes[:,i+1:]==-1))
            self.assertTrue(torch.all(codes[:,:i]>=0))
            self.assertTrue(torch.equal(codes[:,i]==-1,mask))
            if seen:
                prior = seen[-1][1]
                torch.testing.assert_close(codes[prior>=0],prior[prior>=0])
            if not seen or i!=seen[-1][0]:
                self.assertTrue(mask.all())
            seen.append((i,codes.clone()))
        hook = self.model.register_forward_pre_hook(observe)
        args = self.model,b['h'],b['states'],b['text_mask'],20,42
        generated = generate(*args)
        hook.remove()
        self.assertTrue(self.model.training)
        self.assertEqual([i for i,_ in seen],[i for i in range(9) for _ in range(8 if i<5 else 4)])
        self.assertTrue((generated>=0).all() and (generated<1024).all())
        torch.testing.assert_close(generated,generate(*args))

    def test_fixed_validation(self):
        cfg = self.cfg
        class Fixture:
            pairs = {'ce':[1,2,3]}
            def validation(_,i):
                kind,mask = masks(20,random.Random(i),cfg['masking'])
                return dict(h=self.b['h'][i-1],states=self.b['states'][i-1],
                            attention_mask=self.b['text_mask'][i-1],codes=self.b['codes'][i-1],
                            level=i,mask=mask,kind=kind,cross=True,template=3,fallback=False)
        data = Fixture()
        data.cfg = cfg
        self.model.train()
        before = [p.clone() for p in self.model.parameters()]
        self.assertEqual(ce_validation(self.model,data),ce_validation(self.model,data))
        self.assertTrue(self.model.training)
        for x,y in zip(before,self.model.parameters()):
            torch.testing.assert_close(x,y)

    def test_resume(self):
        t = self.cfg['training']
        opt = optimizer(self.model,t)
        self.model.checkpointing = True
        loader = synthetic_batches(12)
        with patch.object(opt,'step',wraps=opt.step) as step:
            rows,*_ = update(self.model,opt,loader,self.cfg,1,100000,True)
            self.assertEqual(step.call_count,1)
            self.assertEqual(len(rows),48)
        with tempfile.TemporaryDirectory() as folder:
            state = dict(config=self.cfg,manifest_fingerprints='x',global_step=1,total_updates=100000,
                         elapsed_gpu_seconds=1500,validation_protocol=dict(count=16))
            path = checkpoint(Path(folder),self.model,opt,state)
            expected = update(self.model,opt,loader,self.cfg,2,100000)[0]
            restored = restore(path,self.model,opt,self.cfg,'x')
            self.assertEqual(state,restored)
            actual = update(self.model,opt,loader,self.cfg,2,100000)[0]
            torch.testing.assert_close(expected,actual)
        with self.assertRaises(ValueError):
            optimizer(self.model,dict(t,micro_batch_size=6))

    def test_schedule(self):
        t = self.cfg['training']
        self.assertAlmostEqual(rate(t,500,120000),3e-5)
        self.assertAlmostEqual(rate(t,5000,120000),3e-4)
        self.assertAlmostEqual(rate(t,120000,120000),3e-5)
        for mean,n in [(.95,150000),(1.18,120000),(1.4,100000),(2.,72000)]:
            self.assertEqual(schedule(500*mean,mean,self.cfg),n)
        self.assertEqual(protocol(120000,1,10,650,self.cfg)['count'],16)
        self.assertEqual(protocol(120000,1,10,400,self.cfg)['interval'],20000)
        with self.assertRaises(RuntimeError):
            protocol(120000,1,10,70,self.cfg)

    def test_metrics(self):
        self.assertEqual(counts([.03,.05],[0,.04,.05]),(2,1,0))
        self.assertEqual(counts([.1,.13],[.11]),(1,0,1))
        gt = dict(kick=[0],snare=[1],hihat=[])
        self.assertAlmostEqual(scores([(gt,gt)])['macro_f1_30ms'],2/3)
        a = dict(ce=4,val_ce_cb0_full_mask=3)
        self.assertIsNone(selection(a,'macro_f1_30ms',1))
        self.assertGreater(selection(a,'ce',1),selection(a,'ce',2))
        a.update(macro_f1_30ms=.4)
        self.assertGreater(selection(a,'macro_f1_30ms',2),
                           selection(dict(a,val_ce_cb0_full_mask=4),'macro_f1_30ms',1))

    def test_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'a.wav'
            x = np.zeros((44100*12,2),np.float32)
            x[44100*3,0] = .5
            sf.write(path,x,44100)
            y = target_audio(tmp,dict(sha256=digest(path),start=32000,audio_filename='a.wav'))
            self.assertEqual(y.argmax(),88200)
            self.assertEqual(len(y),441000)
            self.assertEqual(y.max(),.25)

    @unittest.skipUnless(os.environ.get('DAC_CHECKPOINT'),'set DAC_CHECKPOINT for real DAC')
    def test_dac(self):
        info = metadata()
        m = load_dac(info)
        self.assertFalse(any(p.requires_grad for p in m.parameters()))
        x = torch.randn(1,1,441000)*.05
        c = encode(m,x)
        self.assertEqual(c.shape,(1,9,862))
        self.assertEqual(decode(m,c).shape,x.shape)
        self.assertEqual(encode(m,x[:,:,:264600]).shape,(1,9,517))
        b = self.b
        generated = generate(self.model,b['h'][:1],b['states'][:1],b['text_mask'][:1],20,42)
        self.assertEqual(decode(m,generated,10000).shape,(1,1,10000))
    def test_driver_resume_and_final_validation(self):
        from contextlib import ExitStack
        from types import SimpleNamespace
        from train.train import run
        from tap2drum.common import read
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = self.cfg
            cfg['experiment']['output_dir'] = tmp
            cfg['training'].update(calibration_updates=101,checkpoint_interval=100,log_interval=100)
            cfg['validation']['ce_interval'] = 2
            fixture = SimpleNamespace(fingerprint='test',cfg=cfg)
            def mock(name,**kw):
                return stack.enter_context(patch('train.train.'+name,**kw))
            mock('Data',return_value=fixture)
            mock('decoder_info')
            mock('signal.signal')
            mock('batches',return_value=synthetic_batches(12))
            mock('schedule',return_value=104)
            bench = mock('benchmark',return_value=dict(count=16,interval=104,ce_seconds=.1,generation_seconds=.1))
            ce = mock('ce_validation',return_value=dict(ce=2.,val_ce_cb0_full_mask=3.))
            gen = mock('generation_validation',return_value=dict(generated=16))
            # Simulate only the long warm-up. Exercise actual optimizer, checkpoint and resume paths.
            from collections import Counter
            def simulated(model,opt,loader,cfg,step,total):
                if step>=101:
                    return update(model,opt,loader,cfg,step,total)
                meta = [dict(kind='full',cross=True,fallback=False,template=1)]
                return torch.tensor([[1.,1.,1.,1.,0.,0.]]),meta,{},Counter(total=1.)
            mock('update',side_effect=simulated)
            args = SimpleNamespace(resume=None,session_hours=None)
            run(cfg,args)
            out = Path(tmp)
            self.assertEqual(bench.call_count,1)
            self.assertEqual(gen.call_count,1)
            self.assertEqual(ce.call_count,2)
            self.assertEqual(read(out/'best/metrics.json')['ce'],2.)
            paths = sorted((out/'checkpoints').glob('step_*.pt'))
            self.assertEqual(len(paths),2)
            self.assertEqual(paths[0].name,'step_000102.pt')
            args.resume = str(paths[0])
            run(cfg,args)
            self.assertEqual(bench.call_count,1)
            self.assertEqual(gen.call_count,2)
            args.resume = 'latest'
            run(cfg,args)
            self.assertEqual(gen.call_count,2)

