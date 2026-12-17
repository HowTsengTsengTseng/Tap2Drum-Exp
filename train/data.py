"""Sampling keyed by consumed example index so prefetch cannot advance resume."""
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from dataset import TrainingCache
from tap2drum.common import digest, key, read, write, TEMPLATES
from .model import masks


def fixed_pairs(cache,cfg,smoke=False):
    v = cfg['validation']
    rng = random.Random(v['seed'])
    groups = defaultdict(list)
    for p in cache.validation:
        t = cache.rows[p['target']]
        if t['split']!='validation' or p['caption_id']!=t['caption_id'] or p['performance']!=t['performance']:
            raise ValueError('Invalid validation manifest')
        kind,mask = masks(862,rng,cfg['masking'])
        groups[t['kit_name']].append(dict(p,level=rng.randrange(9),kind=kind,mask=mask,
                                          codec=t['codec'],length=862))
    if not smoke and (len(groups)!=cfg['data']['num_kits'] or min(map(len,groups.values()))<2):
        raise ValueError("Need two validation pairs per kit for generation")
    for rows in groups.values():
        rng.shuffle(rows)
        rows.sort(key=lambda p:p['self_pair'])
    ordered = [rows[i] for i in range(max(map(len,groups.values())))
               for _,rows in sorted(groups.items()) if i<len(rows)]
    return dict(ce=ordered[:v['ce_num_pairs']],generation=ordered[:v['generation_num_pairs']])


class Data:
    def __init__(self,cfg,out,smoke=False):
        self.cfg = cfg
        if cfg['validation']['onset_tolerance_ms']!=30:
            raise ValueError('Checkpoint scoring requires a 30 ms onset tolerance')
        if cfg['generation']['guidance'] or cfg['generation']['mask_schedule']!='cosine':
            raise ValueError('Only unguided cosine refinement is supported')
        root = Path(cfg['data']['processed_root'])
        self.cache = cache = TrainingCache(root,smoke=smoke and not (root/'READY.json').exists())
        ready = cache.ready
        if cfg['data']['cross_kit_probability']!=.8 or cfg['data']['duration']!=10:
            raise ValueError('This cache requires 10s crops and the 80% cross-kit policy')
        if ready['template_weights']!=[cfg['text']['template_probabilities'][k] for k in TEMPLATES]:
            raise ValueError('Template probabilities differ from cache')
        expected = {'nmf':set(),'codec':set(),'text':set()}
        for pairs in list(cache.sources.values())+[cache.validation]:
            for p in pairs:
                t = cache.rows[p['target']]
                expected['nmf'].add(p['h'])
                expected['codec'].add(t['codec'])
                if t['split']=='train':
                    expected['text'].update(cache.groups[t['caption_group']]['text_ids'])
                else:
                    expected['text'].add(t['caption_id'])
        hashes = {}
        for name,keys in expected.items():
            index = cache.caches[name].index
            missing = keys-index.keys()
            if missing:
                raise ValueError(f'{len(missing)} missing/corrupt {name} records')
            hashes[name] = key(sorted({digest(path) for path in cache.caches[name].path.glob('*.json')}))
        self.pairs = fixed_pairs(cache,cfg,smoke)
        if cfg['validation']['transcriber']:
            for p in self.pairs['generation']:
                t = cache.rows[p['target']]
                p['midi_sha256'] = digest(Path(cfg['data']['root'])/t['midi_filename'])
        path = out/'validation_pairs.json'
        if path.exists():
            if read(path)!=self.pairs:
                raise ValueError('Validation manifest changed. Use a new experiment directory.')
        else:
            write(path,self.pairs)
        self.fingerprint = key(hashes,ready['manifests'],ready['fingerprints'],ready['reviewed'],
                               ready['candidates'],digest(path))

    def __getitem__(self,index):
        rng = random.Random(f"{self.cfg['experiment']['seed']}/{index}")
        row = self.cache.sample(rng)
        kind,mask = masks(row['codes'].shape[1],rng,self.cfg['masking'])
        return dict(row,kind=kind,mask=mask,level=rng.randrange(9))

    def validation(self,p,with_codes=True):
        return dict(self.cache.example(p,p['caption_id'],with_codes=with_codes),
                    level=p['level'],kind=p['kind'],mask=p['mask'])


def collate(rows):
    def pad(field):
        return pad_sequence([torch.as_tensor(r[field]) for r in rows],batch_first=True)
    b = dict(states=pad('states').float(),text_mask=pad('attention_mask').bool(),
             h=torch.stack([torch.as_tensor(r['h']) for r in rows]),
             meta=[{k:r[k] for k in ('kind','cross','template','fallback')} for r in rows])
    if 'codes' in rows[0]:
        codes = [torch.as_tensor(r['codes']).long().T for r in rows]
        b.update(codes=pad_sequence(codes,batch_first=True).transpose(1,2),
                 valid=pad_sequence([torch.ones(len(x),dtype=torch.bool) for x in codes],batch_first=True),
                 mask=pad('mask').bool(),levels=torch.tensor([r['level'] for r in rows]))
    return b


def move(batch,device):
    return {k:v.to(device,non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}


def batches(data,cfg,step):
    d,t = cfg['data'],cfg['training']
    n = d['num_workers']
    return iter(torch.utils.data.DataLoader(data,batch_size=t['micro_batch_size'],
        sampler=range(step*48,t['max_updates']*48),num_workers=n,collate_fn=collate,
        generator=torch.Generator().manual_seed(42),pin_memory=d['pin_memory'],
        persistent_workers=bool(n and d['persistent_workers'])))
