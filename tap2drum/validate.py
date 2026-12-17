from collections import Counter
from datetime import datetime, timezone

import numpy as np
import soundfile as sf
import yaml

from .common import (Cache, L, DAC_ID, QWEN, SR, SPLITS, config, digest, key,
                     manifest_hashes, read, save_table, table, write)
from .models import fingerprint, T5, caption_table, checked_codes, roundtrip


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate(args):
    root = args.output_root
    for name in ('READY','SMOKE'):
        (root/f'{name}.json').unlink(missing_ok=True)
    cfg = config(args)
    check(cfg['alignment'],'alignment unresolved')
    fp = cfg['fingerprints']
    for stage in ('codec','text'):
        sha = cfg['pins'][T5 if stage=='text' else DAC_ID]
        check(fp[stage]==fingerprint(cfg,stage,sha),f'stale {stage}')
    caches = {s:Cache(root,s,fp[s]) for s in ('nmf','codec','text')}
    records = table(root,'recordings')
    rec = {r['recording']:r for r in records}
    targets = table(root,'targets')
    lines = caption_table(root,cfg,targets)
    check(lines==read(root/'text/strings.json'),'text table changed')
    ts = {t['target']:t for t in targets}
    check(len(ts)==len(targets)==len({t['recording'] for t in targets}),'duplicate targets')
    jobs = table(root,'nmf_jobs')
    hs = {j['h']:j for j in jobs}
    counts = read(root/'reports/counts.json')
    seen = set()
    outputs = {}
    for split in SPLITS:
        name = 'train_sources' if split=='train' else split
        pairs = outputs[name] = table(root,name)
        ids = {t['target'] for t in targets if t['split']==split}
        count = counts[split]
        subset = [r for r in records if r['split']==split]
        check(len(subset)==count['candidates']==count['pairable']+sum(count['exclusions'].values()),
              'candidate reconciliation')
        check(len(ids)==count['codec']>0 and {p['target'] for p in pairs}==ids,'target coverage')
        check(len({p['h'] for p in pairs})==count['scheduled_h'],'H count')
        if split=='train':
            check(Counter(p['target'] for p in pairs if p['self_pair'])==Counter(list(ids))
                  and {p['target'] for p in pairs if not p['self_pair']}==ids,'training choices')
        else:
            check(len(ids)==len(pairs)<=256 and not any(p['self_pair'] for p in pairs),'held-out choices')
        for p in pairs:
            t,r,j = ts[p['target']],rec[p['source']],hs[p['h']]
            check(r['split']==t['split']==split and r['performance']==t['performance'] and
                  r['kit_name']==p['source_kit'] and
                  p['self_pair']==(r['kit_name']==t['kit_name']) and
                  j['start']==p['start']==t['start'] and j['source']==p['source'] and
                  p['start'] in r['valid_starts'] and j['end']==p['end']==t['start']+L and
                  p['self_pair']==(p['source']==t['recording']),'misaligned pair')
            seen.add(p['h'])
            if split!='train':
                p['caption_id'] = t['caption_id']
    check(seen==set(hs),'orphan H jobs')
    warnings = 0
    for j in jobs:
        check(j['fingerprint']==key(fp['nmf'],j['h']),'stale H job')
        h,m = caches['nmf'].get(j['h'])
        check(h.shape==(3,500) and h.dtype==np.float32 and np.isfinite(h).all()
              and h.min()>=0 and not m['zero'],'invalid H '+j['h'])
        warnings += bool(m['warnings'])
        j['status'] = 'complete'
    for t in targets:
        codes,meta = caches['codec'].get(t['codec'])
        check(codes.dtype==np.int16,'wrong codes dtype')
        checked_codes(codes[None])
        check((meta['start'],meta['sha256'],meta['samples'])==(t['start'],t['sha256'],441000),'wrong DAC crop')
    examples = [t for t in targets if t['split']=='train'][:10]
    check(len(examples)==10,'need ten codec examples')
    for t in examples:
        x,rate = sf.read(root/'reports/reconstructions'/fp['codec']/(t['codec']+'.wav'))
        check(rate==44100,'roundtrip sample rate')
        roundtrip(x)
    for k,line in lines.items():
        states,m = caches['text'].get(k)
        check(m['caption']==line and states.ndim==2 and states.shape[1]==768
              and len(m['ids'])==len(m['mask'])<=len(states)<=64 and states.dtype==np.dtype(cfg.get('text_dtype',cfg['text']['dtype']))
              and np.isfinite(states).all() and 0<len(m['mask'])<=64 and all(m['mask']),
              'invalid text '+k)
    outputs.update(targets=targets,nmf_jobs=jobs)
    for name,rows in outputs.items():
        save_table(root,name,rows)
    cfg['manifests'] = manifest_hashes(root)
    write(root/'config.yaml',yaml.safe_dump(cfg))
    check(read(root/'codec/metadata.json')==cfg['dac_metadata'] and
          cfg['dac_metadata']['checkpoint_sha256']==cfg['pins'][DAC_ID],'DAC fingerprint')
    result = dict(dac=cfg['dac_metadata'],t5=cfg['pins'][T5],manifests=cfg['manifests'],fingerprints=fp,smoke=cfg['smoke'],train_rounds=cfg['train_rounds'],
                  targets=len(targets),h=len(jobs),texts=len(lines),warnings=warnings,
                  shapes=dict(h=[3,500],codes=[9,862],text=['L',768]),
                  candidates=digest(root/'captions/candidates.json'),
                  template_weights=cfg['training']['templates'],reviewed=digest(root/'captions/reviewed.json'),
                  completed=datetime.now(timezone.utc).isoformat())
    write(root/'reports/preprocessing_validation.json',result)
    write(root/'reports/validation.json',result)
    write(root/('SMOKE.json' if cfg['smoke'] else 'READY.json'),result)
    print('Validated',len(targets),'targets,',len(jobs),'H entries,',len(lines),'captions')
