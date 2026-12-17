import re
import time

import numpy as np
import soundfile as sf
import soxr
import yaml

from .common import (Cache, L, MUSIC, QWEN, SR, atomic, crop, key,
                     load_record, read, table, versions, write)

from .captions import PROMPT, captions, caption_table
from .common import ROOT, T5, config, stage_lock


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
        output = model.generate(**batch,do_sample=False,max_new_tokens=160)
        return processor.batch_decode(output[:,batch.input_ids.shape[1]:],skip_special_tokens=True)[0]
    return query


def checked_codes(a):
    if (a.ndim!=4 or a.shape[0]!=1 or a.shape[2:]!=(4,500) or a.dtype.kind not in 'iu'
            or a.min()<0 or a.max()>=2048):
        raise ValueError('invalid EnCodec chunks, codes or dimensions')
    return a[0].astype(np.int16)


def roundtrip(x):
    if x.shape!=(L,) or not np.isfinite(x).all() or not x.any():
        raise ValueError('bad reconstruction')


def audio_encoder(sha,device):
    from transformers import MusicgenForConditionalGeneration
    model = MusicgenForConditionalGeneration.from_pretrained(MUSIC,revision=sha)
    ac = model.audio_encoder
    c = ac.config
    if (c.sampling_rate,c.audio_channels,c.frame_rate,c.codebook_size,
        model.config.decoder.num_codebooks,c.normalize)!=(SR,1,50,2048,4,False):
        raise ValueError('unexpected MusicGen codec')
    return ac.eval().requires_grad_(False).to(device)


def codec(args,targets,sha,cache):
    import torch
    pending = [t for t in targets if t['codec'] not in cache.index]
    examples = [t for t in targets if t['split']=='train'][:10]
    folder = args.output_root/'reports/reconstructions'/cache.path.name
    model = None
    buffered, arrays = [], []
    with torch.inference_mode():
        for i in range(0,len(pending),args.batch_size):
            model = model or audio_encoder(sha,args.device)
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
            model = model or audio_encoder(sha,args.device)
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
    tokenizer = AutoTokenizer.from_pretrained(T5,revision=sha)
    lengths = tokenizer([lines[k] for k in pending],truncation=False)['input_ids']
    overflow = [lines[k] for k,v in zip(pending,lengths) if len(v)>64]
    if overflow:
        write(args.output_root/'reports/overflow.json',overflow)
        raise ValueError('Review overlong captions in reports/overflow.json')
    from transformers import T5EncoderModel
    model = T5EncoderModel.from_pretrained(T5,revision=sha).eval().requires_grad_(False).to(args.device)
    pending = [k for _,k in sorted(zip(map(len,lengths),pending))]
    with torch.inference_mode():
        for i in range(0,len(pending),args.batch_size):
            keys = pending[i:i+args.batch_size]
            batch = tokenizer([lines[k] for k in keys],return_tensors='pt',padding=True,truncation=False).to(args.device)
            states = model(**batch).last_hidden_state.float().cpu().numpy().astype(args.dtype,copy=False)
            masks = batch.attention_mask.cpu().tolist()
            cache.put([dict(key=k,caption=lines[k],mask=m[:sum(m)]) for k,m in zip(keys,masks)],states)



def fingerprint(cfg,stage,sha):
    if stage=='codec':
        return key(cfg.get('codec_origin','codec-v1'),stage,sha,cfg['gpu_dependencies'])
    return key(T5,sha,'token-states-v1',cfg.get('text_dtype',cfg['text']['dtype']))


def gpu(args):
    with stage_lock(args.output_root,'models'):
        run_stage(args)


def run_stage(args):
    cfg = config(args)
    if (ROOT/'.env').is_file():
        from dotenv import load_dotenv
        load_dotenv(ROOT/'.env',override=False)
    root,stage = args.output_root,args.stage
    targets = table(root,'targets')
    name = {'captions':QWEN,'text':T5,'codec':MUSIC}[stage]
    pins = cfg.setdefault('pins',{})
    sha = args.revision or pins.get(name)
    offline = stage=='captions' and args.through=='references'
    if not offline:
        if not sha:
            if args.review_only:
                raise ValueError('No saved annotation revision')
            from huggingface_hub import model_info
            sha = model_info(name).sha
        if not re.fullmatch('[0-9a-f]{40}',sha):
            raise ValueError('Supply a full HF commit SHA')
        pins[name] = sha
    if stage=='codec':
        cfg['gpu_dependencies'] = versions('torch transformers sentencepiece tokenizers')
    if stage=='text':
        args.dtype = cfg['text_dtype'] = args.dtype or cfg['text']['dtype']
    fp = cfg['fingerprints']
    fp.pop(stage,None)
    for marker in ('READY.json','SMOKE.json'):
        (root/marker).unlink(missing_ok=True)
    write(root/'config.yaml',yaml.safe_dump(cfg))
    start = time.monotonic()
    try:
        if stage=='captions':
            stamp = captions(args,cfg,targets,sha)
            if stamp:
                fp[stage] = stamp
        else:
            stamp = fingerprint(cfg,stage,sha)
            cache = Cache(root,stage,stamp,args.resume)
            if stage=='codec':
                codec(args,targets,sha,cache)
            else:
                lines = caption_table(root,cfg,targets)
                text(args,lines,sha,cache)
                write(root/'text/strings.json',lines)
                report = root/'reports/caption_diversity.json'
                stats = read(report)
                stats['text'] = dict(model=T5,model_revision=sha,tokenizer_revision=sha,
                    revision=stamp,dtype=args.dtype,unique=len(lines),
                    estimated_bytes=sum(len(cache.index[k][2]['mask']) for k in lines)
                                    *768*np.dtype(args.dtype).itemsize,
                    actual_bytes=sum(p.stat().st_size for p in cache.path.glob('*') if p.is_file()))
                write(report,stats)
            fp[stage] = stamp
        write(root/'config.yaml',yaml.safe_dump(cfg))
    finally:
        write(root/f'reports/{stage}-{time.time_ns()}.json',
              dict(seconds=time.monotonic()-start,device=args.device,revision=sha))
