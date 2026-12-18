import argparse
import hashlib
import json
import tempfile
from contextlib import contextmanager
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import yaml

ROOT = Path(__file__).resolve().parents[1]
SR = 32000
L = SR * 10
SPLITS = ('train', 'validation', 'test')
DAC_ID = 'tria/dac-44khz-7.7kbps'
QWEN = 'Qwen/Qwen2-Audio-7B-Instruct'


def project_path(value):
    return ROOT / Path(value).expanduser()


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=project_path, default=ROOT/'data/e-gmd-v1.0.0')
    p.add_argument('--output-root', type=project_path, default=ROOT/'data/processed/egmd_peak10_v1')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true')
    return p


def key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:32]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def versions(names):
    result = {}
    for name in names.split():
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def revision():
    return key([(p.name, digest(p)) for p in [ROOT/'tap2drum/plan.py', ROOT/'tap2drum/common.py']],
               versions('numpy scipy soxr soundfile mido scikit-learn pyarrow'))


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write(path, data):
    with atomic(path) as tmp:
        tmp.write_text(data if isinstance(data, str) else
                       json.dumps(data, indent=2, sort_keys=True, allow_nan=False))


def read(path):
    return json.loads(path.read_text())


def save_table(root, name, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    with atomic(root/'manifests'/f'{name}.parquet') as tmp:
        pq.write_table(pa.Table.from_pylist(rows), tmp)


def table(root, name):
    import pyarrow.parquet as pq
    return pq.read_table(root/'manifests'/f'{name}.parquet').to_pylist()


def manifest_hashes(root):
    return {p.name: digest(p) for p in sorted((root/'manifests').glob('*.parquet'))}


def config(args):
    root = args.output_root
    cfg = yaml.safe_load((root/'config.yaml').read_text())
    if (cfg['revision'] != revision() or cfg['seed'] != args.seed or
            cfg['manifests'] != manifest_hashes(root)):
        raise ValueError('Plan changed or incomplete. Re-run plan.')
    if not cfg.get('valid_plan'):
        raise ValueError('Invalid plan. Inspect counts and alignment.')
    stable = {k:v for k,v in cfg.items() if k not in
              ('plan','pins','manifests','fingerprints','gpu_dependencies','dac_metadata','text_dtype')}
    if key(stable) != cfg['plan'] or cfg['fingerprints']['nmf'] != nmf_revision():
        raise ValueError('Plan configuration changed. Re-run plan.')
    return cfg


def audio(path):
    x, rate = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite')
    if rate != SR and x.size:
        x = soxr.resample(x, rate, SR, quality='HQ')
    return x


def peak_start(x, length=L):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('invalid_audio')
    if x.size < length:
        raise ValueError('too_short')
    prefix = np.empty(x.size + 1)
    prefix[0] = 0
    np.cumsum(x*x, out=prefix[1:])
    energy = prefix[length:] - prefix[:-length]
    start = int(energy.argmax())
    if energy[start] <= 0:
        raise ValueError('silent')
    return start, float(energy[start])


def load_record(data, row):
    path = data/row['audio_filename']
    if digest(path) != row['sha256']:
        raise ValueError(f'{path} changed, re-plan')
    return audio(path)


def crop(x, start):
    y = x[start:start+L]
    if start < 0 or y.size != L or not np.isfinite(y).all() or not y.any():
        raise ValueError('invalid source interval')
    return y / max(1., float(abs(y).max()))


# A shard becomes visible only once the matching checksum descriptor exists.
class Cache:
    def __init__(self, root, stage, fingerprint, resume=True):
        self.path = root/stage/fingerprint
        self.index = {}
        self.stage = stage
        if resume:
            for desc in sorted(self.path.glob('*.json')):
                try:
                    info = read(desc)
                    arr = desc.with_suffix('.npy')
                    if info['hash'] != digest(arr) or info['id'] != key(info['rows'], info['hash']):
                        continue
                    for i, row in enumerate(info['rows']):
                        self.index[row['key']] = (arr, i, row)
                except (OSError, KeyError, ValueError, TypeError):
                    continue

    def put(self, rows, arrays):
        if not rows or len(rows) != len(arrays):
            raise ValueError('empty or inconsistent shard')
        path = self.path/(key([r['key'] for r in rows])+'.npy')
        with atomic(path) as tmp:
            with tmp.open('wb') as f:
                np.save(f, np.stack(arrays), allow_pickle=False)
        checksum = digest(path)
        write(path.with_suffix('.json'), dict(hash=checksum, rows=rows, id=key(rows, checksum)))
        for i, row in enumerate(rows):
            self.index[row['key']] = (path, i, row)

    def get(self, k):
        path, i, meta = self.index[k]
        return np.load(path, mmap_mode='r')[i].copy(), meta


T5 = 'google-t5/t5-base'
TEMPLATES = ('genre_kit_timbre','kit_timbre','genre_timbre','timbre_only')
NMF_OPTIONS = dict(n_components=3, init='nndsvda', solver='mu',
                   beta_loss='kullback-leibler', max_iter=500, tol=1e-4, random_state=42)
MEL = dict(n_mels=80, fmin=0, fmax=SR//2, htk=False, norm='slaney')
STFT = dict(n_fft=2048, win_length=2048, hop=640, center=True, padding='constant', window='hann')


def nmf_revision():
    return key(SR,L,STFT,MEL,'mel-magnitude-global-max-v1',NMF_OPTIONS,'centroid-p99-v1',
               versions('numpy scipy scikit-learn librosa'), digest(ROOT/'tap2drum/rhythm.py'))


def defaults():
    settings = yaml.safe_load((ROOT/'configs/preprocessing.yaml').read_text())
    c = settings['caption']
    weights = c['template_probabilities']
    if not (1 <= c['references_per_kit'] <= 32 and c['selection_strategy']=='random'
            and isinstance(c['prefer_complete_drum_set'],bool)
            and 0 <= c['max_primary_calls'] <= min(512,c['max_total_calls'])
            and c['max_total_calls']<=640 and c['model']==QWEN
            and c['max_new_tokens']==160 and c['do_sample'] is False
            and 1 <= c['manual_review_per_kit'] <= 4
            and set(weights)==set(TEMPLATES) and min(weights.values())>=0
            and abs(sum(weights.values())-1)<1e-8
            and settings['text']['dtype'] in ('float32','float16')
            and settings['text']['model']==T5 and settings['text']['max_length']==64
            and settings['text']['deduplicate'] and settings['text']['pooling']=='none'):
        raise ValueError('Invalid preprocessing settings')
    return settings


@contextmanager
def stage_lock(root, name):
    import fcntl
    root.mkdir(parents=True,exist_ok=True)
    with (root/f'.{name}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
