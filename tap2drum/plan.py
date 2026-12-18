import csv
import io
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
import yaml

from .common import (defaults, nmf_revision, MEL, STFT, NMF_OPTIONS, TEMPLATES, L, SR, SPLITS, DAC_ID, QWEN, ROOT, audio, digest,
                     key, manifest_hashes, peak_start, read, revision, save_table,
                     versions, write)

FIELDS = set('id drummer session style split kit_name midi_filename audio_filename'.split())


def records(args):
    data = args.data_root.resolve()
    if not data.is_dir():
        raise FileNotFoundError(data)
    paths = [args.metadata] if args.metadata else sorted(data.rglob('*.csv'))
    preferred = [p for p in paths if p.name == 'e-gmd-v1.0.0.csv']
    matches = []
    for p in preferred or paths:
        with p.open(encoding='utf-8-sig') as f:
            if FIELDS <= set(next(csv.reader(f), [])):
                matches.append(p)
    if not paths:
        raise FileNotFoundError(f'No E-GMD metadata CSV under {data}')
    if len(matches) != 1:
        raise ValueError('Expected one E-GMD CSV. Check headers or use --metadata')
    with matches[0].open(encoding='utf-8-sig') as f:
        rows = [{k: (r[k] or '').strip() for k in FIELDS} for r in csv.DictReader(f)]
    if not rows:
        raise ValueError('empty metadata')
    shared = len({(r['drummer'], r['session'], r['id']) for r in rows}) < len(rows)
    splits, seen, files = {}, set(), set()
    for r in rows:
        if r['split'] not in SPLITS or not all(r[k] for k in ('id','session','drummer')):
            raise ValueError(r)
        for field in ('audio_filename','midi_filename'):
            if r[field]:
                r[field] = (data/r[field]).resolve().relative_to(data).as_posix()
        # Kit-specific IDs use the leading performance number of the GMD filename.
        ident = r['id']
        if not shared:
            match = re.match(r'^(\d+)(?:_|$)', Path(r['midi_filename']).stem)
            if not match:
                raise ValueError(f'Cannot identify kit-independent performance: {ident}')
            ident = match[1]
        perf = r['performance'] = '/'.join((r['drummer'], r['session'], ident))
        if splits.setdefault(perf, r['split']) != r['split']:
            raise ValueError(f'split leakage: {perf}')
        k = perf, r['kit_name']
        if (k in seen and r['kit_name']) or (r['audio_filename'] and r['audio_filename'] in files):
            raise ValueError(f'duplicate performance/kit or WAV: {k}')
        files.add(r['audio_filename'])
        seen.add(k)
        r['recording'] = key(k, r['audio_filename'])
        r['genre'] = ' '.join(r['style'].partition('/')[0].split())
    return sorted(rows, key=lambda r: (r['performance'], r['kit_name']))


def inventory(args):
    rows = records(args)
    kits = defaultdict(set)
    for r in rows:
        if r['kit_name']:
            kits[r['kit_name']].add(r['performance'])
    full = {r['performance'] for r in rows}
    train = sorted({r['performance'] for r in rows if r['split']=='train'})
    random.Random(args.seed).shuffle(train)
    refs = []
    lookup = {(r['performance'], r['kit_name']):r for r in rows}
    complete = sorted(k for k in kits if kits[k] == full)
    for perf in train:
        if not complete:
            break
        row = lookup[perf, complete[0]]
        try:
            if activity(notes(args.data_root/row['midi_filename'])):
                refs.append(perf)
        except (ValueError, EOFError, OSError):
            continue
        if len(refs) == 3:
            break
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['kit_name','reference_ids','rationale','performances','complete','audition_wavs'])
    for k in sorted(kits):
        wavs = [lookup[p,k]['audio_filename'] for p in refs if (p,k) in lookup]
        w.writerow([k,'|'.join(refs),'',len(kits[k]),k in complete,'|'.join(wavs)])
    path = args.output_root/'reports/kits.csv'
    write(path, buf.getvalue())
    write(path.with_name('inventory.json'), dict(rows=len(rows), performances=len(full),
          missing_kit=sum(not r['kit_name'] for r in rows), kits=len(kits),
          splits=Counter(r['split'] for r in rows), complete=complete))
    print(len(rows), 'rows,',len(kits),'kits. Audition and select 16 from',path)


def notes(path):
    t = 0.
    events = set()
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == 'note_on' and msg.velocity:
            events.add((round(t*SR), msg.note, msg.velocity))
    return sorted(events)


def window(events, start):
    return [e for e in events if start <= e[0] < start+L]


def activity(events):
    pitches = {e[1] for e in events}
    return all(pitches & group for group in ({35,36},{37,38,40},{42,44,46}))


def lag_ms(x, events):
    # Correlate millisecond energy rises with MIDI impulses over +/-100 ms.
    env = np.sqrt(np.mean(x[:len(x)//32*32].reshape(-1,32)**2, axis=1))
    rise = np.maximum(0, np.diff(env, prepend=0))
    points = np.unique([s//32 for s,_,_ in events if 100 <= s//32 < len(env)-100])
    if len(points) < 3:
        return None
    scores = np.array([rise[points+i].sum() for i in range(-100,101)])
    return int(scores.argmax())-100 if scores.max() > 0 else None


def scan(data, rows):
    midis, errors = {}, {}
    for r in rows:
        try:
            midis[r['recording']] = notes(data/r['midi_filename'])
        except (OSError, EOFError, ValueError, KeyError, IndexError, ZeroDivisionError):
            errors[r['recording']] = 'invalid_midi'
    counts = Counter(key(v) for v in midis.values())
    consensus = next((k for k,n in counts.items() if n > len(midis)/2), None)
    for r in rows:
        rid = r['recording']
        r.update(status='excluded', reason='', samples=0, duration=0., start=None,
                 end=None, energy=None, gain=None, onsets=0, active=False,
                 sha256='', lag_ms=None, correction=0, valid_start=0, source_ok=False)
        if rid in errors or key(midis[rid]) != consensus:
            r['reason'] = errors.get(rid,'midi_mismatch')
            continue
        path = data/r['audio_filename']
        if not path.is_file():
            r['reason'] = 'missing_audio'
            continue
        try:
            x = audio(path)
            r.update(samples=len(x), duration=len(x)/SR, sha256=digest(path))
            s, energy = peak_start(x)
        except (sf.LibsndfileError, OSError):
            r['reason'] = 'corrupt_audio'
            continue
        except ValueError as exc:
            r['reason'] = str(exc)
            continue
        hits = window(midis[rid], s)
        r.update(start=s, end=s+L, energy=energy, gain=1/max(1.,float(abs(x[s:s+L]).max())),
                 onsets=len(hits), active=activity(hits), source_ok=True)
        if r['split']=='train':
            r['lag_ms'] = lag_ms(x, midis[rid])
        if len(hits) < 3:
            r['reason'] = 'few_onsets'
        else:
            r['status'] = 'eligible'
    starts = sorted({r['start'] for r in rows if r['status']=='eligible'})
    for r in rows:
        r['valid_starts'] = []
        if r['source_ok'] and starts:
            x = audio(data/r['audio_filename'])
            r['valid_starts'] = [s for s in starts if s+L <= len(x) and x[s:s+L].any()]
    return rows


def pairs(rows):
    result = {}
    for t in rows:
        if t['status'] != 'eligible':
            continue
        s = t['start']
        sources = []
        for r in rows:
            if s not in r['valid_starts'] or not r['source_ok']:
                continue
            h = key(r['split'],r['recording'],r['sha256'],s,L,SR,'mono-soxr-HQ-v1')
            sources.append(dict(source=r['recording'], source_kit=r['kit_name'], start=s,
                                end=s+L, h=h, self_pair=r is t))
        if len(sources) < 2:
            t.update(status='excluded', reason='no_cross_source')
            continue
        tid = next(p['h'] for p in sources if p['self_pair'])
        t.update(status='pairable')
        target = dict(t, target=tid, codec=tid, missing_genre=not t['genre'],
                      caption='', caption_id='', text_ids=[])
        result[tid] = target, [dict(p,target=tid) for p in sources]
    return result


def heldout(pool, split, seed, limit=256):
    rng = random.Random(f'{seed}-{split}')
    remaining = sorted(pool)
    rng.shuffle(remaining)
    kits, perfs, windows = Counter(), Counter(), set()
    chosen = []
    def rank(i):
        t = pool[i][0]
        p = t['performance']
        return ((p,t['start']) in windows, perfs[p], kits[t['kit_name']])
    while remaining and len(chosen)<limit:
        i = min(remaining, key=rank)
        remaining.remove(i)
        t, sources = pool[i]
        kits[t['kit_name']] += 1
        perfs[t['performance']] += 1
        windows.add((t['performance'],t['start']))
        pair = rng.choice([p for p in sources if not p['self_pair']])
        chosen.append(dict(pair,performance=t['performance'],target_kit=t['kit_name'],
                           generation_seed=rng.randrange(2**31), caption_id='',
                           generate=split=='validation' and len(chosen)<32))
    return chosen


def grouped(rows, field):
    result = defaultdict(list)
    for r in rows:
        result[r[field]].append(r)
    return result


def alignment(rows, seed, smoke):
    train = [r for r in rows if r['split']=='train' and r['lag_ms'] is not None]
    by_kit = grouped(train,'kit_name')
    offsets = {k:float(np.median([r['lag_ms'] for r in v])) for k,v in by_kit.items()}
    bad = {k for k,v in offsets.items() if abs(v)>20}
    for r in rows:
        if r['kit_name'] in bad and r['source_ok']:
            r.update(status='excluded',reason='unresolved_offset',source_ok=False)
    checks = []
    for group in grouped(train,'performance').values():
        for i,a in enumerate(group):
            for b in group[:i]:
                checks.append((a['recording'],b['recording'],a['lag_ms'],b['lag_ms']))
    random.Random(seed).shuffle(checks)
    return dict(median_ms=offsets, excluded=sorted(bad), sampled_pairs=checks[:30],
                passed=smoke or (len(checks)>=30 and len(offsets)==16 and not bad))


def plan(args):
    root = args.output_root
    rows = records(args)
    with args.kits.open(encoding='utf-8-sig') as f:
        selected = list(csv.DictReader(f))
    kits = {r['kit_name'] for r in selected}
    if len(kits)!=16 or len(selected)!=16 or '' in kits:
        raise ValueError('Select exactly 16 distinct named kits')
    available = grouped(rows,'performance')
    training = {p for p,v in available.items() if v[0]['split']=='train'}
    for r in selected:
        refs = set(r['reference_ids'].split('|'))
        if not r['rationale'].strip() or len(refs)!=3 or not refs <= training:
            raise ValueError('Each kit needs a rationale and three training reference IDs')
    if any(not kits <= {r['kit_name'] for r in v} for v in available.values()):
        raise ValueError('Unknown or incomplete kit in selection')
    rounds = getattr(args,'train_rounds',None)
    if (args.smoke or rounds) and root.resolve()==(ROOT/'data/processed/egmd_peak10_v1').resolve():
        raise ValueError('Use separate --output-root for a smoke or reduced plan')
    old = {}
    if (root/'config.yaml').exists():
        old = yaml.safe_load((root/'config.yaml').read_text())
        if old['smoke'] != args.smoke or old.get('train_rounds') != rounds:
            raise ValueError('Never mix smoke and full plans')
    (root/'READY.json').unlink(missing_ok=True)
    (root/'SMOKE.json').unlink(missing_ok=True)
    settings = defaults()
    rev = revision()
    nrev = nmf_revision()
    rng = random.Random(args.seed)
    scanned = []
    for split in SPLITS:
        ids = [p for p,v in available.items() if v[0]['split']==split]
        if args.smoke:
            rng.shuffle(ids)
            ids = sorted(ids[:12 if split=='train' else 2])
        for i,p in enumerate(ids):
            group = [r for r in available[p] if r['kit_name'] in kits]
            stamp = []
            for r in group:
                for field in ('audio_filename','midi_filename'):
                    path = args.data_root/r[field]
                    stamp.append(digest(path) if path.is_file() else None)
            token = key(rev,group,stamp)
            file = root/'.scan'/f'{token}.json'
            if args.resume and not file.exists() and old.get('revision') and old.get('audio',{}).get('rate')==SR:
                previous = key(old['revision'],group,stamp)
                legacy = root/'.scan'/f'{previous}.json'
                if legacy.exists():
                    try:
                        entry = read(legacy)
                        if entry['checksum']==key(previous,entry['rows']):
                            write(file,dict(rows=entry['rows'],checksum=key(token,entry['rows'])))
                    except (ValueError,KeyError):
                        pass
            if args.resume and file.exists():
                try:
                    cached = read(file)
                    if cached['checksum']==key(token,cached['rows']):
                        scanned.extend(cached['rows'])
                        continue
                except (ValueError, KeyError):
                    pass
            result = scan(args.data_root,group)
            write(file,dict(rows=result, checksum=key(token,result)))
            scanned.extend(result)
            if i%25==0:
                print(split, i+1, '/',len(ids),flush=True)
    checks = alignment(scanned,args.seed,args.smoke)
    write(root/'reports/alignment.json',checks)
    pool = {}
    scanned_by_perf = grouped(scanned,'performance')
    for group in scanned_by_perf.values():
        pool.update(pairs(group))
    if rounds:
        groups = grouped([t for t,_ in pool.values() if t['split']=='train'],'performance')
        for perf,group in groups.items():
            random.Random(f'{args.seed}-{perf}').shuffle(group)
            for t in group[rounds:]:
                del pool[t['target']]
                for row in scanned_by_perf[perf]:
                    if row['recording']==t['recording']:
                        row.update(status='excluded',reason='reduced_plan')
    targets, jobs, report = [], {}, {}
    for split in SPLITS:
        candidates = [r for r in scanned if r['split']==split]
        valid = {k:v for k,v in pool.items() if v[0]['split']==split}
        all_pairs = [p for _,ps in valid.values() for p in ps]
        if split=='train':
            scheduled = all_pairs
            train = scheduled
        else:
            scheduled = heldout(valid,split,args.seed)
            save_table(root,split,scheduled)
        tids = sorted({p['target'] for p in scheduled})
        targets.extend(valid[i][0] for i in tids)
        for p in scheduled:
            jobs[p['h']] = dict(h=p['h'],source=p['source'],start=p['start'],
                                end=p['end'],fingerprint=key(nrev,p['h']),status='planned')
        starts = {p:sorted({r['start'] for r in v if r['status']=='pairable'})
                  for p,v in grouped(candidates,'performance').items()}
        n = len({p['h'] for p in scheduled})
        report[split] = dict(candidates=len(candidates), eligible=sum(r['onsets']>=3 and
            r['source_ok'] for r in candidates), pairable=len(valid), seconds=10*len(valid),
            unique_performances=sum(bool(v) for v in starts.values()), starts=starts,
            same=len(valid),cross=len(all_pairs)-len(valid),inventory_h=len({p['h'] for p in all_pairs}),
            scheduled_h=n,codec=len(tids),scheduled_seconds=10*len(tids),
            scheduled_performances=len({valid[i][0]['performance'] for i in tids}),
            repeated_windows=len(tids)-len({(valid[i][0]['performance'],valid[i][0]['start']) for i in tids}),
            bytes_h_codec=6000*n+15516*len(tids),examples=scheduled[:3],
            by_kit={k:dict(Counter(r['reason'] or r['status'] for r in v))
                    for k,v in grouped(candidates,'kit_name').items()},
            exclusions=Counter(r['reason'] for r in candidates if r['reason']))
    for name, data in [('recordings',scanned),('targets',targets),('train_sources',train),
                       ('nmf_jobs',[jobs[k] for k in sorted(jobs)])]:
        save_table(root,name,data)
    write(root/'reports/counts.json',report)
    summary = '\n'.join(f"{s}: {v['candidates']} candidates, {v['pairable']} pairable, "
        f"{v['codec']} scheduled targets, {v['scheduled_h']} H jobs, {v['exclusions']}\n"
        + '\n'.join(f'  {k}: {d}' for k,d in v['by_kit'].items()) for s,v in report.items())
    print(summary)
    write(root/'reports/counts.txt',summary)
    cfg = dict(seed=args.seed, smoke=args.smoke, revision=rev, kits=selected,
        dependencies=versions('numpy scipy soundfile soxr mido scikit-learn pyarrow'),
        audio=dict(rate=SR,samples=L,channels=1,resampler='soxr HQ',step=1,min_onsets=3),
        stft=STFT, mel=dict(MEL,power=1.0),
        nmf=NMF_OPTIONS,
        training=dict(rhythm_frames=500,cross=.8,templates=[settings['caption']['template_probabilities'][k] for k in TEMPLATES]),
        models=dict(codec=DAC_ID,qwen=QWEN),manifests=manifest_hashes(root),
        alignment=checks['passed'],fingerprints=dict(nmf=nrev))
    cfg.update(train_rounds=rounds, valid_plan=checks['passed'] and all(v['codec']>0 for v in report.values()),
               selection=dict(short='exclude',tie='earliest',heldout=256,generation=32),
               **settings,
               codec=dict(codebooks=9,frames=862,vocab=1024,rate=44100,hop=512),
               inventory_hash=key(scanned))
    cfg['plan'] = key({k:v for k,v in cfg.items() if k not in ('manifests','fingerprints')})
    if args.resume:
        for field in ('pins','gpu_dependencies','dac_metadata','text_dtype'):
            if field in old:
                cfg[field] = old[field]
        if 'pins' in cfg:
            cfg['pins'] = {k:v for k,v in cfg['pins'].items() if k in (QWEN,DAC_ID,cfg['text']['model'])}
        if 'codec' in old.get('fingerprints',{}) and old.get('codec')==cfg['codec']:
            cfg['fingerprints']['codec'] = old['fingerprints']['codec']
        if old.get('text')==cfg['text'] and 'text' in old.get('fingerprints',{}):
            from .models import fingerprint
            sha = cfg.get('pins',{}).get(cfg['text']['model'])
            if sha and old['fingerprints']['text']==fingerprint(cfg,'text',sha):
                cfg['fingerprints']['text'] = old['fingerprints']['text']
        if old.get('caption')==cfg['caption'] and 'captions' in old['fingerprints']:
            cfg['fingerprints']['captions'] = old['fingerprints']['captions']
    write(root/'config.yaml',yaml.safe_dump(cfg))
    if not cfg['valid_plan']:
        raise ValueError('Incomplete split or alignment. Inspect reports before proceeding.')
