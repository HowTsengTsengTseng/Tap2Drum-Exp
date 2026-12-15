import json
import re
import time
from collections import Counter

import numpy as np
import soundfile as sf
import soxr
import yaml

from .common import (Cache, L, MUSIC, QWEN, SR, atomic, crop, digest, key,
                     load_record, read, table, versions, write)

PROMPT = ('Describe only the drum sounds in this clip. In one short English sentence '
          'describe the kick attack and weight, snare resonance, cymbal brightness and '
          'room decay. Omit tempo, rhythm, genre, brand and model numbers. Skip any '
          'attribute you cannot hear.')


def references(targets, kits):
    train = [t for t in targets if t['split']=='train']
    counts = Counter(t['performance'] for t in train if t['active'])
    preferred = sorted(counts,key=lambda p:(-counts[p],p))[:3]
    result = {}
    for kit in sorted(kits):
        options = [t for t in train if t['kit_name']==kit and t['active']]
        options.sort(key=lambda t:(t['performance'] not in preferred,-t['onsets'],t['target']))
        if len(options)<3:
            raise ValueError(f'Need three active training references for {kit}')
        result[kit] = options[:3]
    return result,preferred


def descriptions(entry):
    values = entry['phrases']
    if entry.get('approved') is not True or len(values)!=3 or not entry.get('reviewer','').strip():
        raise ValueError('Review all three clips and approve three phrases per kit')
    clean = [' '.join(v.split()).rstrip(' .!?') for v in values]
    if not all(clean) or len(set(clean))<3 or not all(v.isascii() for v in clean):
        raise ValueError('Need three distinct nonempty English descriptions')
    return [v+'.' for v in clean]


def strings(t, phrases):
    genre = t['genre']
    kit = t['kit_name']
    if not kit or '\n' in kit or '\r' in kit:
        raise ValueError('invalid kit')
    suffix = kit if re.search(r'\bkit$',kit,re.I) else kit+' kit'
    base = 'Solo '+(genre+' ' if genre else '')+'drums'
    result = []
    for d in phrases:
        if re.search(r'(?<!\w)'+re.escape(kit)+r'(?!\w)',d,re.I):
            raise ValueError('Remove kit name from reviewed description')
        result.extend([f'{base}, {suffix}. {d}', f'{base}. {d}', f'Solo drums. {d}'])
    return result+[f'Solo drums, {suffix}. {phrases[0]}','']


def caption_table(root, cfg, targets):
    review = read(root/'captions/reviewed.json')
    if (review['fingerprint']!=cfg['fingerprints']['captions'] or
            review['raw_hash']!=digest(root/'captions/raw.jsonl')):
        raise ValueError('Stale review')
    refs,_ = references(targets,[r['kit_name'] for r in cfg['kits']])
    approved = {}
    for kit,group in refs.items():
        entry = review['kits'][kit]
        ids = [t['target'] for t in group]
        if entry['references'] != ids or len(set(entry['supported_by']) & set(ids))<2:
            raise ValueError(f'Confirm supporting clips for {kit}')
        approved[kit] = descriptions(entry)
    unique = {}
    for t in targets:
        lines = strings(t,approved[t['kit_name']])
        ids = [key(line) for line in lines]
        unique.update(zip(ids,lines))
        t.update(caption=lines[0],caption_id=ids[0],text_ids=ids[:9],avp_id=ids[9],empty_id=ids[10])
    return unique


def qwen(device, sha):
    import torch
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
    processor = AutoProcessor.from_pretrained(QWEN,revision=sha)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        QWEN,revision=sha,torch_dtype=torch.float16 if device.startswith('cuda') else torch.float32
    ).eval().requires_grad_(False).to(device)
    rate = processor.feature_extractor.sampling_rate
    chat = [{'role':'user','content':[{'type':'audio','audio_url':'clip.wav'},
                                      {'type':'text','text':PROMPT}]}]
    prompt = processor.apply_chat_template(chat,add_generation_prompt=True,tokenize=False)

    @torch.inference_mode()
    def query(x):
        batch = processor(text=prompt,audios=[soxr.resample(x,SR,rate,quality='HQ')],
                          sampling_rate=rate,return_tensors='pt',padding=True).to(device)
        output = model.generate(**batch,do_sample=False,max_new_tokens=80)
        return processor.batch_decode(output[:,batch.input_ids.shape[1]:],skip_special_tokens=True)[0]
    return query


def captions(args,cfg,targets,sha,fp):
    folder = args.output_root/'captions'
    raw,review = folder/'raw.jsonl',folder/'reviewed.json'
    refs,preferred = references(targets,[r['kit_name'] for r in cfg['kits']])
    entries = {}
    if args.resume and raw.exists():
        for line in raw.read_text().splitlines():
            try:
                item = json.loads(line)
                checksum = item.pop('checksum')
                if item['fingerprint']==fp and key(item)==checksum:
                    entries[item['target']] = dict(item,checksum=checksum)
            except (ValueError,KeyError):
                pass
    query = None
    kits = {}
    for kit,group in refs.items():
        ids = [r['target'] for r in group]
        for r in group:
            i = r['target']
            if i in entries:
                continue
            query = query or qwen(args.device,sha)
            answer = query(crop(load_record(args.data_root,r),r['start']))
            item = dict(target=i,kit=kit,performance=r['performance'],prompt=PROMPT,
                answer=answer,revision=sha,fingerprint=fp,substitution=r['performance'] not in preferred)
            entries[i] = dict(item,checksum=key(item))
            write(raw,''.join(json.dumps(entries[k])+'\n' for k in sorted(entries)))
            print('Qwen',len(entries),'/ 48',flush=True)
        answers = [entries[i]['answer'] for i in ids]
        words = ' '.join(answers).lower()
        flags = ['generic'] if any(len(a.split())<6 for a in answers) else []
        flags.extend(f'{a}/{b}' for a,b in [('bright','dark'),('dry','roomy'),('short','long')]
                     if a in words and b in words)
        kits[kit] = dict(references=ids,answers=answers,flags=flags,approved=False,
                         reviewer='',supported_by=[],phrases=['','',''])
    if review.exists():
        old = read(review)
        if old['fingerprint']==fp and old['raw_hash']==digest(raw):
            return
        write(folder/f'reviewed-{digest(review)[:12]}.json',old)
    write(review,dict(fingerprint=fp,raw_hash=digest(raw),preferred=preferred,kits=kits))


def checked_codes(a):
    if (a.ndim!=4 or a.shape[0]!=1 or a.shape[2:]!=(4,500) or a.dtype.kind not in 'iu'
            or a.min()<0 or a.max()>=2048):
        raise ValueError('invalid EnCodec chunks, codes or dimensions')
    return a[0].astype(np.int16)


def roundtrip(x):
    if x.shape!=(L,) or not np.isfinite(x).all() or not x.any():
        raise ValueError('bad reconstruction')


def music(sha,device,stage):
    from transformers import MusicgenForConditionalGeneration
    model = MusicgenForConditionalGeneration.from_pretrained(MUSIC,revision=sha)
    if stage=='codec':
        ac = model.audio_encoder
        c = ac.config
        if (c.sampling_rate,c.audio_channels,c.frame_rate,c.codebook_size,
            model.config.decoder.num_codebooks,c.normalize)!=(SR,1,50,2048,4,False):
            raise ValueError('unexpected MusicGen codec')
        return ac.eval().requires_grad_(False).to(device)
    return model.text_encoder.eval().requires_grad_(False).to(device)


def codec(args,targets,sha,cache):
    import torch
    pending = [t for t in targets if t['codec'] not in cache.index]
    examples = [t for t in targets if t['split']=='train'][:10]
    folder = args.output_root/'reports/reconstructions'/cache.path.name
    model = None
    buffered, arrays = [], []
    with torch.inference_mode():
        for i in range(0,len(pending),args.batch_size):
            model = model or music(sha,args.device,'codec')
            group = pending[i:i+args.batch_size]
            batch = np.stack([crop(load_record(args.data_root,t),t['start']) for t in group])
            enc = model.encode(torch.from_numpy(batch[:,None]).to(args.device))
            if any(s is not None for s in enc.audio_scales):
                raise ValueError('unexpected codec scale')
            codes = checked_codes(enc.audio_codes.cpu().numpy())
            buffered.extend(dict(key=t['codec'],scale=None) for t in group)
            arrays.extend(codes)
            if len(buffered)>=128 or i+len(group)==len(pending):
                cache.put(buffered,arrays)
                buffered,arrays = [],[]
            if i%100==0:
                print('codec',i,'/',len(pending),flush=True)
        for t in examples:
            path = folder/(t['codec']+'.wav')
            if args.resume and path.exists():
                try:
                    x,rate = sf.read(path)
                    roundtrip(x)
                    if rate==SR:
                        continue
                except (ValueError,sf.LibsndfileError):
                    pass
            model = model or music(sha,args.device,'codec')
            codes = torch.from_numpy(cache.get(t['codec'])[0]).long().to(args.device)
            y = model.decode(codes[None,None],[None]).audio_values[0,0].cpu().numpy()
            roundtrip(y)
            with atomic(path) as tmp:
                sf.write(tmp,y,SR,format='WAV',subtype='FLOAT')


def text(args,lines,sha,cache):
    import torch
    from transformers import AutoTokenizer
    pending = sorted(k for k in lines if k not in cache.index)
    if not pending:
        return
    tokenizer = AutoTokenizer.from_pretrained(MUSIC,revision=sha)
    lengths = tokenizer([lines[k] for k in pending],truncation=False)['input_ids']
    overflow = [lines[k] for k,v in zip(pending,lengths) if len(v)>64]
    if overflow:
        write(args.output_root/'reports/overflow.json',overflow)
        raise ValueError('Review overlong captions in reports/overflow.json')
    model = music(sha,args.device,'text')
    with torch.inference_mode():
        for i in range(0,len(pending),args.batch_size):
            keys = pending[i:i+args.batch_size]
            batch = tokenizer([lines[k] for k in keys],return_tensors='pt',padding='max_length',
                              max_length=64,truncation=False).to(args.device)
            states = model(**batch).last_hidden_state.float().cpu().numpy()
            masks = batch.attention_mask.cpu().tolist()
            cache.put([dict(key=k,caption=lines[k],mask=m[:sum(m)]) for k,m in zip(keys,masks)],states)


def fingerprint(cfg,stage,sha):
    return key(cfg['plan'],stage,sha,versions('torch transformers sentencepiece tokenizers'))


def gpu(args):
    from huggingface_hub import model_info
    from .common import config
    cfg = config(args)
    root,stage = args.output_root,args.stage
    targets = table(root,'targets')
    name = QWEN if stage=='captions' else MUSIC
    pins = cfg.setdefault('pins',{})
    sha = args.revision or pins.get(name) or model_info(name).sha
    if not re.fullmatch('[0-9a-f]{40}',sha):
        raise ValueError('Supply a full HF commit SHA')
    if pins.get(name,sha)!=sha:
        for other in (['captions'] if name==QWEN else ['codec','text']):
            cfg['fingerprints'].pop(other,None)
    pins[name] = sha
    fp = fingerprint(cfg,stage,sha)
    cfg['fingerprints'][stage] = fp
    cfg['gpu_dependencies'] = versions('torch transformers sentencepiece tokenizers')
    (root/'READY.json').unlink(missing_ok=True)
    (root/'SMOKE.json').unlink(missing_ok=True)
    write(root/'config.yaml',yaml.safe_dump(cfg))
    start = time.monotonic()
    try:
        if stage=='captions':
            captions(args,cfg,targets,sha,fp)
        else:
            cache = Cache(root,stage,fp,args.resume)
            if stage=='codec':
                codec(args,targets,sha,cache)
            else:
                lines = caption_table(root,cfg,targets)
                text(args,lines,sha,cache)
                write(root/'text/strings.json',lines)
    finally:
        write(root/f'reports/{stage}-{time.time_ns()}.json',
              dict(seconds=time.monotonic()-start,device=args.device,revision=sha))
