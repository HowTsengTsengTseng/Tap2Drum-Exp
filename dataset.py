"""Cache-only training sampler. Instantiate with one RNG seed per worker."""
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tap2drum.common import Cache, read, table, digest, manifest_hashes


def draw(rng, sources):
    cross = rng.random()<.8
    pair = rng.choice([p for p in sources if p['self_pair'] != cross])
    phrase = rng.randrange(3)
    template = rng.choices(range(3),weights=(5,3,2))[0]
    return pair, phrase*3+template


def delay_indices(frames):
    t = np.arange(frames+3)[None,:]-np.arange(4)[:,None]
    return t,(t>=0)&(t<frames)


class TrainingCache:
    def __init__(self, root, seed=42, smoke=False):
        root = Path(root)
        ready = read(root/('SMOKE.json' if smoke else 'READY.json'))
        if (manifest_hashes(root)!=ready['manifests'] or
                digest(root/'captions/reviewed.json')!=ready['reviewed']):
            raise ValueError('Stale validation. Run text and validate again.')
        self.caches = {s:Cache(root,s,ready['fingerprints'][s]) for s in ('text','nmf','codec')}
        self.targets = defaultdict(list)
        for t in table(root,'targets'):
            if t['split']=='train':
                self.targets[t['performance']].append(t)
        self.ids = sorted(self.targets)
        self.sources = defaultdict(list)
        for p in table(root,'train_sources'):
            self.sources[p['target']].append(p)
        self.rng = random.Random(seed)
        self.stats = Counter()

    def sample(self):
        t = self.rng.choice(self.targets[self.rng.choice(self.ids)])
        p,i = draw(self.rng,self.sources[t['target']])
        states,meta = self.caches['text'].get(t['text_ids'][i])
        self.stats['template',i%3] += 1
        self.stats['caption',meta['caption']] += 1
        self.stats['target',t['target']] += 1
        return dict(target=t['target'],source=p['source'],caption=meta['caption'],
                    h=self.caches['nmf'].get(p['h'])[0],
                    codes=self.caches['codec'].get(t['codec'])[0].astype(np.int64),
                    states=states[:len(meta['mask'])], attention_mask=np.array(meta['mask']))
