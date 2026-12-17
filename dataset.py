"""Cache-only training sampler. Instantiate with one RNG seed per worker."""
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tap2drum.common import Cache, read, table, digest, manifest_hashes, nmf_revision


def draw(rng, sources, pool_size=1, weights=(.3,.2,.2,.3)):
    cross = rng.random()<.8
    pair = rng.choice([p for p in sources if p['self_pair'] != cross])
    phrase = rng.randrange(pool_size)
    template = rng.choices(range(4),weights=weights)[0]
    return pair, phrase*4+template


def delay_indices(frames):
    t = np.arange(frames+3)[None,:]-np.arange(4)[:,None]
    return t,(t>=0)&(t<frames)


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
        self.groups = read(path)['groups']
        self.weights = ready['template_weights']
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
        ids = self.groups[t['caption_group']]['text_ids']
        p,i = draw(self.rng,self.sources[t['target']],len(ids)//4,self.weights)
        states,meta = self.caches['text'].get(ids[i])
        self.stats['template',i%4] += 1
        self.stats['caption',meta['caption']] += 1
        self.stats['target',t['target']] += 1
        return dict(target=t['target'],source=p['source'],caption=meta['caption'],
                    h=self.caches['nmf'].get(p['h'])[0],
                    codes=self.caches['codec'].get(t['codec'])[0].astype(np.int64),
                    states=states[:len(meta['mask'])], attention_mask=np.array(meta['mask']))
