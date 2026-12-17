"""Cache-only training sampler. Instantiate with one RNG seed per worker."""
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tap2drum.common import Cache, read, table, digest, manifest_hashes, nmf_revision


def draw(rng, sources, pool_size=1, weights=(.3,.2,.2,.3)):
    cross = rng.random()<.8
    choices = [p for p in sources if p['self_pair'] != cross]
    pair = rng.choice(choices or [p for p in sources if p['self_pair']])
    phrase = rng.randrange(pool_size)
    template = rng.choices(range(4),weights=weights)[0]
    return pair, phrase*4+template


class TrainingCache:
    def __init__(self, root, seed=42, smoke=False):
        root = Path(root)
        ready = read(root/('SMOKE.json' if smoke else 'READY.json'))
        if (ready['fingerprints']['nmf']!=nmf_revision() or manifest_hashes(root)!=ready['manifests'] or
                digest(root/'captions/reviewed.json')!=ready['reviewed']):
            raise ValueError('Stale validation. Rebuild affected features and validate again.')
        path = root/'captions/candidates.json'
        if not ready.get('candidates') or ready['candidates']!=digest(path):
            raise ValueError('Stale kit mappings. Rebuild captions and validate.')
        self.ready = ready
        if ready['shapes']['codes'] != [9,862] or ready.get('dac') != read(root/'codec/metadata.json'):
            raise ValueError("Rebuild DAC cache and validate")
        self.groups = read(path)['groups']
        self.weights = ready['template_weights']
        self.caches = {s:Cache(root,s,ready['fingerprints'][s]) for s in ('text','nmf','codec')}
        self.targets = defaultdict(list)
        self.rows = {t['target']:t for t in table(root,'targets')}
        self.validation = table(root,'validation')
        for t in self.rows.values():
            if t['split']=='train':
                self.targets[t['performance']].append(t)
        self.ids = sorted(self.targets)
        self.sources = defaultdict(list)
        for p in table(root,'train_sources'):
            self.sources[p['target']].append(p)
        self.rng = random.Random(seed)
        self.stats = Counter()

    def sample(self, rng=None):
        rng = rng or self.rng
        t = rng.choice(self.targets[rng.choice(self.ids)])
        ids = self.groups[t['caption_group']]['text_ids']
        sources = self.sources[t['target']]
        p,i = draw(rng,sources,len(ids)//4,self.weights)
        item = self.example(p,ids[i],template=i%4,fallback=not any(not q['self_pair'] for q in sources))
        if rng is self.rng:
            self.stats['template',i%4] += 1
            self.stats['caption',item['caption']] += 1
            self.stats['target',t['target']] += 1
        return item

    def example(self,p,caption_id,template=3,fallback=False,with_codes=True):
        t = self.rows[p['target']]
        if t['start']!=p['start'] or t['split']=='test':
            raise ValueError('Invalid crop or split')
        states,meta = self.caches['text'].get(caption_id)
        item = dict(target=t['target'],source=p['source'],caption=meta['caption'],
                    caption_id=caption_id,performance=t['performance'],start=t['start'],
                    target_recording=t['recording'],source_kit=p['source_kit'],target_kit=t['kit_name'],
                    split=t['split'],cross=not p['self_pair'],fallback=fallback,template=template,
                    h=self.caches['nmf'].get(p['h'])[0],states=states[:len(meta['mask'])],
                    attention_mask=np.array(meta['mask'],dtype=bool))
        if with_codes:
            item['codes'] = self.caches['codec'].get(t['codec'])[0].astype(np.int64)
        return item
