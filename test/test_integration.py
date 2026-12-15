"""Exercise the pipeline offline. Prefer real Parquet when installed."""
import csv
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
from tap2drum.common import Cache, L, SR, MUSIC, QWEN, key, read, write
from tap2drum.models import captions, caption_table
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
                for mod in ('tap2drum.validate','dataset'):
                    stack.enter_context(patch(mod+'.table',load))
            else:
                from tap2drum.common import table as load
            args = SimpleNamespace(output_root=root,data_root=d,metadata=None,seed=42,
                                   smoke=True,resume=True,kits=d/'selection.csv',device='cpu')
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
            cfg['pins'] = {MUSIC:'a'*40,QWEN:'b'*40}
            cfg['gpu_dependencies'] = {}
            fp = cfg['fingerprints']
            for stage in ('codec','captions','text'):
                fp[stage] = key(cfg['plan'],stage,cfg['pins'][QWEN if stage=='captions' else MUSIC],{})
            write(root/'config.yaml',yaml.safe_dump(cfg))
            ts = load(root,'targets')
            self.assertEqual(len(ts),80)
            with patch('tap2drum.models.qwen',return_value=lambda x:'A short dry kick with bright hats.') as model:
                for _ in range(2):
                    captions(args,cfg,ts,cfg['pins'][QWEN],fp['captions'])
                self.assertEqual(model.call_count,1)
            file = root/'captions/reviewed.json'
            review = read(file)
            with self.assertRaises(ValueError):
                caption_table(root,cfg,ts)
            for item in review['kits'].values():
                item.update(approved=True,reviewer='fixture',supported_by=item['references'],
                            phrases=['Dry kick','A dry kick','The kick is dry'])
            write(file,review)
            lines = caption_table(root,cfg,ts)
            write(root/'text/strings.json',lines)
            Cache(root,'text',fp['text']).put([dict(key=k,caption=s,mask=[1]) for k,s in lines.items()],
                                            np.ones((len(lines),64,768),dtype='float32'))
            Cache(root,'codec',fp['codec']).put([dict(key=t['codec']) for t in ts],
                                               np.zeros((len(ts),4,500),dtype='int16'))
            jobs = load(root,'nmf_jobs')
            expected = {p['h'] for name in ('train_sources','validation','test')
                        for p in load(root,name)}
            self.assertEqual({j['h'] for j in jobs},expected)
            self.assertEqual(sum(j['source'] in {t['recording'] for t in ts if t['split']=='train'}
                                 for j in jobs),48)
            Cache(root,'nmf',fp['nmf']).put([dict(key=j['h'],warnings=[],zero=False) for j in jobs],
                                            np.ones((len(jobs),3,500),dtype='float32'))
            folder = root/'reports/reconstructions'/fp['codec']
            folder.mkdir(parents=True)
            for t in [t for t in ts if t['split']=='train'][:10]:
                sf.write(folder/(t['codec']+'.wav'),x,SR)
            validate(args)
            self.assertFalse((root/'READY.json').exists())
            data = TrainingCache(root,smoke=True)
            item = data.sample()
            self.assertEqual(item['codes'].dtype,np.int64)
            self.assertEqual(item['states'].shape,(1,768))
            self.assertEqual(item['h'].shape,(3,500))
            for pair in load(root,'test'):
                target = next(t for t in ts if t['target']==pair['target'])
                self.assertEqual(lines[pair['caption_id']],target['caption'])
                self.assertNotEqual(pair['source_kit'],target['kit_name'])
