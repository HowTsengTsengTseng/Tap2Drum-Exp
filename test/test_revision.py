import json
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from tap2drum.captions import (PROMPT, Ledger, annotate, assemble, clean, ordered_targets,
                               pools, strings)
from tap2drum.common import defaults, NMF_OPTIONS, SR, L, nmf_revision, key
from tap2drum.rhythm import compensate, rhythm

ANSWER = 'A deep punchy kick, a crisp dry snare and bright metallic hi-hats.'


def row(i,kit='A'):
    return dict(target=str(i),kit_name=kit,performance=str(i),split='train',start=0,
                active=i%2==0,genre='funk')


class Revision(unittest.TestCase):
    def test_references(self):
        rows = [row(i) for i in range(50)] + [row(60,'B'),row(60,'B')]
        rows[0]['split'] = 'validation'
        rows[1]['split'] = 'test'
        cfg = defaults()['caption']
        groups = ordered_targets(rows,cfg,42)
        self.assertEqual(groups,ordered_targets(rows[::-1],cfg,42))
        refs = groups['A'][:cfg['references_per_kit']]
        self.assertEqual(len(refs),32)
        self.assertEqual(len({r['performance'] for r in refs}),32)
        self.assertEqual(sum(r['active'] for r in refs),24)
        self.assertTrue(all(t['active'] for t in refs[:24]))
        self.assertTrue(all(t['split']=='train' for t in refs))
        self.assertEqual(len(groups['B']),1)

    def test_clean(self):
        self.assertEqual(PROMPT,"""Describe the timbre of the drum kit in this audio in one concise English sentence.

Focus on the kick's weight and attack, the snare's resonance and decay, the hi-hats' brightness and texture, and the overall room ambience.

Describe only audible characteristics. Do not mention tempo, rhythm, genre, performance style, brand names or model numbers.

Use specific acoustic adjectives and avoid generic descriptions.""")
        for bad in ('Music.', 'Drums and musical instruments.', 'The audio contains a drum kit.',
                    'A fast rock rhythm at approximately 120 BPM.', 'A deep kick, a deep kick.',
                    '', 'A soft piano.', '{"kick":"deep"}','A Roland kick.'):
            self.assertTrue(clean(bad)[1],bad)
        self.assertEqual(clean('Description: “A  dry\n snare!”'),('A dry snare.',None))
        self.assertEqual(clean(ANSWER),(ANSWER,None))

    def test_pools(self):
        entries = {i:dict(kit_name='A',cleaned=s,reason=None,approved=True,
                          correction=None,standard=False)
                   for i,s in enumerate([ANSWER,ANSWER.upper(),'Bright hats.'])}
        pool,standards,_ = pools(entries,['A','B'],32)
        self.assertEqual(pool,{'A':[ANSWER,'Bright hats.'],'B':[]})
        self.assertNotIn('B',standards)
        self.assertEqual(strings('Studio Kit','',ANSWER)[0],f'Solo drums on the Studio Kit. {ANSWER}')
        self.assertEqual(strings('Studio Kit','',ANSWER)[0],strings('Studio Kit','',ANSWER)[1])
        many = ['A warm kick with '+chr(i+65)+chr(i+65)+'.' for i in range(32)]
        mapping,lines = assemble([row(0),row(1),row(2,'B')],{'A':many,'B':many})
        self.assertEqual(len(mapping),2)
        self.assertEqual(len(lines),192)
        for group in mapping.values():
            self.assertEqual(len(group['text_ids']),128)

    def test_retries(self):
        args = SimpleNamespace(device='cpu',data_root=None,review_only=False)
        cfg = dict(defaults()['caption'],references_per_kit=1)
        with tempfile.TemporaryDirectory() as directory, patch('tap2drum.captions.load_record',
                return_value=np.ones(L)), patch('tap2drum.models.qwen') as model:
            model.return_value.side_effect = ['Music.',ANSWER]
            for _ in range(2):
                ledger = Ledger(Path(directory),cfg,'sha')
                rows = annotate(args,{'A':[row(0),row(1)]},{'0':row(0),'1':row(1)},ledger)
                self.assertEqual(rows[-1]['cleaned'],ANSWER)
                self.assertEqual(ledger.counts,{'primary':1,'retry':1})
                self.assertEqual(ledger.calls[-1]['target'],'1')
            self.assertEqual(model.return_value.call_count,2)

    def test_old_responses_and_empty_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'raw.jsonl').write_text('{"target":"0","raw_response":"old"}\n')
            ledger = Ledger(folder,defaults()['caption'],'sha')
            self.assertFalse(ledger.current)
            self.assertFalse(ledger.calls)
            self.assertTrue(list(folder.glob('previous-*.jsonl')))
        entries = {'id':dict(kit_name='A',cleaned='',reason='generic',approved=False,
                             correction=None,standard=False)}
        pool,standards,_ = pools(entries,['A'],32)
        self.assertEqual(pool['A'],[])
        self.assertNotIn('A',standards)
        entries['id'].update(approved=True,correction=ANSWER)
        self.assertEqual(pools(entries,['A'],32)[1]['A'],ANSWER)

    def test_ledger_resume(self):
        args = SimpleNamespace(device='cpu',data_root=None,review_only=False)
        cfg = dict(defaults()['caption'],max_primary_calls=1,max_total_calls=2)
        with tempfile.TemporaryDirectory() as directory, patch('tap2drum.captions.load_record',
                return_value=np.ones(L)), patch('tap2drum.models.qwen') as model:
            folder = Path(directory)
            model.return_value.side_effect = [KeyboardInterrupt(),ANSWER]
            with self.assertRaises(KeyboardInterrupt):
                Ledger(folder,cfg,'sha').request(args,row(0),'primary')
            for _ in range(2):
                ledger = Ledger(folder,cfg,'sha')
                ledger.request(args,row(0),'primary')
                ledger.request(args,row(1),'retry')
            self.assertEqual(ledger.counts,{'primary':1,'retry':1})
            self.assertEqual(model.return_value.call_count,2)

    def test_kl(self):
        self.assertEqual(NMF_OPTIONS,dict(n_components=3,init='nndsvda',solver='mu',
            beta_loss='kullback-leibler',max_iter=500,tol=1e-4,random_state=42))
        self.assertNotEqual(nmf_revision(),key('old','nmf'))
        h,info = rhythm(np.zeros(L))
        self.assertTrue(info['zero'])
        self.assertFalse(h.any())
        w = np.zeros((80,3))
        w[60,0],w[20,1] = 4,2
        h = np.arange(15.).reshape(3,5)
        a,b,c = compensate(w,h)
        np.testing.assert_allclose(a@b,w@h)
        self.assertTrue(c[0]<c[1]<c[2]==np.inf)
        import librosa
        np.testing.assert_allclose(c[:2],librosa.mel_frequencies(n_mels=82,fmax=SR/2)[[21,61]])
        with patch('tap2drum.rhythm.NMF') as model:
            def fit(x):
                warnings.warn('limit',ConvergenceWarning)
                return w
            model.return_value.fit_transform.side_effect = fit
            model.return_value.components_ = np.ones((3,500))
            model.return_value.n_iter_ = 500
            model.return_value.reconstruction_err_ = 1.
            h,info = rhythm(np.ones(L))
            model.assert_called_once_with(**NMF_OPTIONS)
            self.assertTrue(info['convergence_warning'])
            self.assertTrue(np.isfinite(h).all())
