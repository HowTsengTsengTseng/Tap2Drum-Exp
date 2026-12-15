import csv
import multiprocessing as mp
import os
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import mido
import numpy as np
import soundfile as sf

from dataset import draw,delay_indices
from tap2drum.common import L,SR,Cache,atomic,audio,digest,peak_start,key,read
from tap2drum.models import (PROMPT,checked_codes,descriptions,strings,references,
                              roundtrip)
from tap2drum.plan import FIELDS,records,window,scan,pairs,heldout,inventory,plan
from tap2drum.rhythm import magnitude,rhythm,process


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_peak(self):
        for x in ([4,0,0,1],[1,0,0,-4],[1,-1,1,1],[2,0,0,1,2],[0,0,2,2,0]):
            sums = [sum(v*v for v in x[i:i+2]) for i in range(len(x)-1)]
            self.assertEqual(peak_start(x,2),(sums.index(max(sums)),max(sums)))
        self.assertEqual(peak_start([3,0,0,0,2,2,2],3),(4,12))
        self.assertEqual(peak_start(np.ones(L))[0],0)
        for x in ([],[1],[0,0],[np.nan,1],[np.inf,1]):
            with self.assertRaises(ValueError):
                peak_start(x,2)
        sf.write(self.root/'a.wav',np.array([[1.,-1.],[0.,1.]]),SR,subtype='FLOAT')
        np.testing.assert_equal(audio(self.root/'a.wav'),[0,.5])

    def fixture(self,starts=(0,SR),duration=None,hits=(1,2,3)):
        midi = mido.MidiFile(ticks_per_beat=480)
        track = midi.add_track()
        last = 0
        for i,t in enumerate(hits):
            track.append(mido.Message('note_on',note=[36,38,42][i%3],velocity=90,
                                      time=int((t-last)*960)))
            last = t
        midi.save(self.root/'notes.mid')
        rows = []
        for i,s in enumerate(starts):
            name = f'{i}.wav'
            x = np.full((duration or [L+SR]*2)[i],.01,dtype='float32')
            x[s:s+L] = .2
            sf.write(self.root/name,x,SR)
            rows.append(dict(recording=str(i),audio_filename=name,midi_filename='notes.mid',
                             split='train',performance='P',kit_name=['A','B kit'][i],genre='funk'))
        return scan(self.root,rows)

    def test_midi(self):
        self.assertEqual(window([(0,),(1,),(L,),(L+1,)],1),[(1,),(L,)])
        rows = self.fixture(hits=(0,.5,2,3))
        self.assertEqual(rows[1]['reason'],'few_onsets')
        self.assertTrue(rows[1]['source_ok'])

    def test_pairs(self):
        for starts,n in [((0,SR),4),((0,0),2)]:
            pool = pairs(self.fixture(starts))
            self.assertEqual(len(pool),2)
            self.assertEqual(len({p['h'] for _,ps in pool.values() for p in ps}),n)
            for t,ps in pool.values():
                self.assertEqual(sum(p['self_pair'] for p in ps),1)
                for p in ps:
                    self.assertEqual(p['start'],starts[int(t['recording'])])
            self.assertEqual(heldout(pool,'test',42),heldout(dict(reversed(list(pool.items()))),'test',42))
        rows = self.fixture(duration=[L,L+SR])
        self.assertEqual(len(pairs(rows)),1)
        self.assertEqual(rows[1]['reason'],'no_cross_source')

    def test_metadata(self):
        args = SimpleNamespace(data_root=self.root,metadata=None)
        def make(split):
            with (self.root/'a.csv').open('w') as f:
                w = csv.DictWriter(f,fieldnames=sorted(FIELDS))
                w.writeheader()
                for i,s in enumerate(['train',split]):
                    w.writerow(dict(id='1',kit_name=str(i),style=' funk /groove',session='s',
                                    drummer='d',split=s,audio_filename=str(i)))
        make('train')
        self.assertEqual(records(args)[0]['genre'],'funk')
        make('test')
        with self.assertRaises(ValueError):
            records(args)

    def test_sampling(self):
        rng = random.Random(42)
        choices = [draw(rng,[dict(self_pair=True),dict(self_pair=False)]) for _ in range(30000)]
        self.assertAlmostEqual(sum(p['self_pair'] for p,i in choices)/len(choices),.2,delta=.01)
        counts = Counter(i%3 for p,i in choices)
        for i,p in enumerate([.5,.3,.2]):
            self.assertAlmostEqual(counts[i]/len(choices),p,delta=.01)

    def test_descriptions(self):
        self.assertEqual(PROMPT,'Describe only the drum sounds in this clip. In one short English sentence describe the kick attack and weight, snare resonance, cymbal brightness and room decay. Omit tempo, rhythm, genre, brand and model numbers. Skip any attribute you cannot hear.')
        entry = dict(approved=False,reviewer='me',phrases=['Bright\nhats!','Clear hats','Crisp hats'])
        with self.assertRaises(ValueError):
            descriptions(entry)
        entry['approved'] = True
        t = dict(genre='',kit_name='B kit')
        lines = strings(t,descriptions(entry))
        self.assertEqual(lines[0],'Solo drums, B kit. Bright hats.')
        self.assertEqual(lines[-1],'')
        refs,_ = references([dict(t,split=s,active=True,target=str(i),performance=str(i),onsets=5)
                             for i,s in enumerate(['test','train','train','train'])],['B kit'])
        self.assertTrue(all(r['split']=='train' for r in refs['B kit']))

    def test_nmf(self):
        x = np.random.default_rng(123).normal(size=L).astype('float32')
        path = self.root/'test.wav'
        sf.write(path,x,SR,subtype='FLOAT')
        v = magnitude(x,10)
        self.assertEqual(v.shape,(1025,500))
        self.assertAlmostEqual(v.max(),1.)
        np.testing.assert_allclose(v,magnitude(2*x,10),atol=1e-7)
        self.assertEqual(rhythm(x[:6*SR],6)[0].shape,(3,300))
        task = self.root,dict(audio_filename=path.name,sha256=digest(path)),[dict(h='a',start=0)]
        _,h,info = process(task)[0]
        self.assertEqual(info['centers'],sorted(info['centers']))
        self.assertIsInstance(info['warnings'],list)
        self.assertEqual(h.dtype,np.float32)
        self.assertTrue(np.isfinite(h).all() and h.min()>=0)
        with mp.get_context('spawn').Pool(1) as pool:
            other = pool.map(process,[task])[0][0][1]
        np.testing.assert_allclose(h,other,atol=1e-5)

    def test_codec(self):
        codes = np.zeros((1,2,4,500),dtype=np.int64)
        self.assertEqual(checked_codes(codes).dtype,np.int16)
        codes[0,0,0,0] = 2048
        with self.assertRaises(ValueError):
            checked_codes(codes)
        roundtrip(np.ones(L))
        with self.assertRaises(ValueError):
            roundtrip(np.ones(L-1))
        for n in (300,500):
            t,mask = delay_indices(n)
            self.assertEqual(mask.sum(),4*n)
            self.assertEqual(t[3,-1],n-1)
            for i in range(4):
                np.testing.assert_equal(t[i,mask[i]],np.arange(n))

    def test_cache(self):
        with self.assertRaises(RuntimeError):
            with atomic(self.root/'bad') as f:
                f.write_text('partial')
                raise RuntimeError()
        self.assertFalse((self.root/'bad').exists())
        fp = key(640,'model1')
        c = Cache(self.root,'nmf',fp)
        c.put([dict(key='a')],[np.ones(4)])
        self.assertIn('a',Cache(self.root,'nmf',fp).index)
        for rev in (key(320,'model1'),key(640,'model2')):
            self.assertFalse(Cache(self.root,'nmf',rev).index)
        c.index['a'][0].write_bytes(b'broken')
        self.assertFalse(Cache(self.root,'nmf',fp).index)

    @unittest.skipUnless(os.getenv('EGMD_REAL'),'set EGMD_REAL to E-GMD root')
    def test_real(self):
        args = SimpleNamespace(data_root=Path(os.environ['EGMD_REAL']),output_root=self.root,
                               kits=Path('configs/egmd_kits.csv'),smoke=True,seed=42,
                               metadata=None,resume=False)
        inventory(args)
        plan(args)
        from scripts.extract_egmd_nmf import run
        args.workers,args.benchmark = 2,100
        print(read(self.root/'reports/counts.json')['train']['examples'])
        run(args)
