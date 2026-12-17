"""Exercise the pipeline offline. Prefer real Parquet when installed."""
import csv
import json
import importlib.util
import io
import tempfile
import unittest
from contextlib import ExitStack,redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf
import yaml

from dataset import TrainingCache
from tap2drum.common import Cache, L, SR, DAC_ID, QWEN, key, read, write
from tap2drum.models import gpu, caption_table, fingerprint, T5
from scripts.extract_egmd_nmf import run
from tap2drum.plan import FIELDS,inventory,plan
from tap2drum.validate import validate


class Integration(unittest.TestCase):
    def test_smoke(self):
        with ExitStack() as stack:
            d = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(redirect_stdout(io.StringIO()))
            root = d/'cache'
            if not importlib.util.find_spec('pyarrow'):
                def save(base,name,rows):
                    write(base/'manifests'/f'{name}.parquet',rows)
                def load(base,name):
                    return read(base/'manifests'/f'{name}.parquet')
                for mod in ('tap2drum.plan','tap2drum.validate'):
                    stack.enter_context(patch(mod+'.save_table',save))
                for mod in ('tap2drum.validate','dataset','tap2drum.models','scripts.extract_egmd_nmf'):
                    stack.enter_context(patch(mod+'.table',load))
            else:
                from tap2drum.common import table as load
            args = SimpleNamespace(output_root=root,data_root=d,metadata=None,seed=42,
                                   smoke=True,resume=True,kits=d/'selection.csv',device='cpu',
                                   workers=1,benchmark=1,stage='captions',revision=None,
                                   through='candidates',review_only=False,dtype='float32')
            midi = mido.MidiFile(ticks_per_beat=480)
            track = midi.add_track()
            x = np.zeros(L,dtype='float32')
            for i,n in enumerate([36,38,42],1):
                track.append(mido.Message('note_on',note=n,velocity=80,time=960))
                x[i*SR:i*SR+20] = .8
            midi.save(d/'drums.mid')
            sf.write(d/'clip.wav',x,SR)
            with (d/'e-gmd-v1.0.0.csv').open('w') as f:
                w = csv.DictWriter(f,fieldnames=sorted(FIELDS))
                w.writeheader()
                for i,s in enumerate(['train']*3+['validation','test']):
                    for k in range(16):
                        name = f'{i}_{k}.wav'
                        (d/name).hardlink_to(d/'clip.wav')
                        w.writerow(dict(id=str(i),kit_name=f'kit{k}',drummer='d',session='s',
                                        style='funk/groove',split=s,audio_filename=name,
                                        midi_filename='drums.mid'))
            inventory(args)
            with (root/'reports/kits.csv').open() as f:
                rows = list(csv.DictReader(f))
            with args.kits.open('w') as f:
                w = csv.DictWriter(f,fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(dict(r,rationale='fixture') for r in rows)
            plan(args)
            with patch('tap2drum.plan.scan',side_effect=AssertionError('unexpected scan')):
                plan(args)
            cfg = yaml.safe_load((root/'config.yaml').read_text())
            cfg['pins'] = {DAC_ID:'a'*64,QWEN:'b'*40,T5:'c'*40}
            cfg['gpu_dependencies'] = {}
            cfg['dac_metadata'] = dict(checkpoint_sha256='a'*64)
            write(root/'codec/metadata.json',cfg['dac_metadata'])
            fp = cfg['fingerprints']
            for stage in ('codec','text'):
                fp[stage] = fingerprint(cfg,stage,cfg['pins'][T5 if stage=='text' else DAC_ID])
            write(root/'config.yaml',yaml.safe_dump(cfg))
            ts = load(root,'targets')
            self.assertEqual(len(ts),80)
            response = 'A deep kick and bright hi-hats.'
            with patch('tap2drum.models.qwen',return_value=lambda x:response) as model:
                for _ in range(2):
                    gpu(args)
                self.assertEqual(model.call_count,1)
            file = root/'captions/reviewed.json'
            review = read(file)
            with self.assertRaises(ValueError):
                caption_table(root,cfg,ts)
            self.assertEqual(sum(e['required'] for e in review['entries'].values()),16)
            for item in review['entries'].values():
                if item['required']:
                    item.update(approved=True,standard=True)
                    if item['kit_name']=='kit0':
                        item['correction'] = 'A warm, punchy kick.'

            write(file,review)
            with patch('tap2drum.models.qwen',side_effect=AssertionError('unexpected inference')):
                args.review_only = True
                gpu(args)
            cfg = yaml.safe_load((root/'config.yaml').read_text())
            fp = cfg['fingerprints']
            lines = caption_table(root,cfg,ts)
            self.assertEqual(len(lines),len(set(lines.values())))
            groups = read(root/'captions/candidates.json')['groups']
            self.assertEqual(len(groups),16)
            pool = read(root/'captions/kit_caption_pool.json')
            self.assertEqual(pool['kit0'],['A warm, punchy kick.'])
            self.assertEqual(pool['kit1'],[response])
            self.assertEqual(len(lines),36)
            for t in ts:
                if t['split']=='train':
                    group = groups[t['caption_group']]
                    self.assertEqual(len(group['text_ids']),4)
                    self.assertIn(t['kit_name']+' kit',lines[group['text_ids'][0]])
                    self.assertEqual(lines[group['text_ids'][3]],pool[t['kit_name']][0])
                else:
                    self.assertNotIn('funk',t['caption'])
                    self.assertNotIn(t['kit_name'],t['caption'])
                    self.assertEqual(len(t['text_ids']),1)
            def encode(args,lines,sha,cache):
                cache.put([dict(key=k,caption=s,mask=[1],ids=[1]) for k,s in lines.items()],
                          np.ones((len(lines),1,768),dtype=args.dtype))
            args.stage = 'text'
            with patch('tap2drum.models.text',encode):
                gpu(args)
            self.assertEqual(read(root/'reports/caption_diversity.json')['text']['unique'],len(lines))
            Cache(root,'codec',fp['codec']).put([dict(key=t['codec'],start=t['start'],sha256=t['sha256'],samples=441000) for t in ts],
                                               np.zeros((len(ts),9,862),dtype='int16'))
            jobs = load(root,'nmf_jobs')
            expected = {p['h'] for name in ('train_sources','validation','test')
                        for p in load(root,name)}
            self.assertEqual({j['h'] for j in jobs},expected)
            self.assertEqual(sum(j['source'] in {t['recording'] for t in ts if t['split']=='train'}
                                 for j in jobs),48)
            run(args)
            self.assertEqual(read(root/'reports/nmf_benchmark.json')['done'],1)
            cache = Cache(root,'nmf',fp['nmf'])
            self.assertEqual(len(cache.index),1)
            # All fixture WAVs are hard links to the exact same crop.
            h,meta = cache.get(next(iter(cache.index)))
            todo = [dict(meta,key=j['h']) for j in jobs if j['h'] not in cache.index]
            cache.put(todo,[h]*len(todo))
            run(args)
            folder = root/'reports/reconstructions'/fp['codec']
            folder.mkdir(parents=True)
            for t in [t for t in ts if t['split']=='train'][:10]:
                sf.write(folder/(t['codec']+'.wav'),np.ones(441000),44100)
            with self.assertRaises(FileNotFoundError):
                with patch('tap2drum.validate.sf.read',side_effect=FileNotFoundError):
                    validate(args)
            self.assertFalse((root/'SMOKE.json').exists())
            validate(args)
            self.assertFalse((root/'READY.json').exists())
            data = TrainingCache(root,smoke=True)
            item = data.sample()
            self.assertEqual(item['codes'].dtype,np.int64)
            self.assertEqual(item['states'].shape,(1,768))
            self.assertEqual(item['h'].shape,(3,500))
            for _ in range(100):
                item = data.sample()
                t = next(t for t in ts if t['target']==item['target'])
                self.assertTrue(item['caption'].endswith(pool[t['kit_name']][0]))
            from train.data import Data,collate
            from train.smoke import tiny
            from tap2drum.common import ROOT
            training = tiny(yaml.safe_load((ROOT/'configs/scaled_tria.yaml').read_text()))
            training['data']['processed_root'] = str(root)
            dataset = Data(training,d/'run',smoke=True)
            self.assertEqual(dataset[19]['mask'],dataset[19]['mask'])
            self.assertEqual(dataset[19]['caption_id'],dataset[19]['caption_id'])
            sample = dataset[19]
            target = dataset.cache.rows[sample['target']]
            job = next(j for j in jobs if j['source']==sample['source'] and j['start']==sample['start'])
            self.assertEqual(job['start'],target['start'])
            self.assertIn(sample['caption_id'],groups[target['caption_group']]['text_ids'])
            self.assertEqual(collate([sample])['codes'].shape,(1,9,862))
            val = dataset.pairs['generation']
            self.assertEqual(len({p['target_kit'] for p in val}),16)
            with patch.object(dataset.cache.caches['codec'],'get',side_effect=AssertionError('target leak')):
                self.assertNotIn('codes',dataset.validation(val[0],with_codes=False))
            stats = read(root/'reports/caption_diversity.json')
            self.assertEqual(stats['total_calls'],48)
            self.assertEqual(stats['kits']['kit1']['duplicate_responses'],2)
            self.assertEqual(stats['kits']['kit1']['expected_reuse'],3)
            for pair in load(root,'test'):
                target = next(t for t in ts if t['target']==pair['target'])
                self.assertEqual(lines[pair['caption_id']],target['caption'])
                self.assertNotEqual(pair['source_kit'],target['kit_name'])

            # Replanning with new sampling probabilities must reuse all expensive stages.
            from tap2drum.common import defaults, config
            updated = defaults()
            updated['caption']['template_probabilities'] = dict.fromkeys(
                updated['caption']['template_probabilities'],.25)
            with patch('tap2drum.plan.defaults',return_value=updated):
                plan(args)
            fresh = config(args)
            for name in ('codec','text','nmf'):
                self.assertEqual(fresh['fingerprints'][name],fp[name])
            self.assertEqual(fingerprint(fresh,'codec',fresh['pins'][DAC_ID]),fp['codec'])
            self.assertEqual([(t['target'],t['start']) for t in ts],
                             [(t['target'],t['start']) for t in load(root,'targets')])
            args.stage = 'captions'
            with patch('tap2drum.models.qwen',side_effect=AssertionError('recomputed')):
                gpu(args)
            self.assertEqual(caption_table(root,config(args),load(root,'targets')),lines)
            self.assertFalse((root/'SMOKE.json').exists())
