"""Fixed E-GMD validation and standalone checkpoint comparison."""
import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

import soundfile as sf
import torch
import yaml

from tap2drum.codec import decode,load_dac,metadata,target_audio,RATE
from tap2drum.common import write
from .model import ScaledTRIA,objective,generate
from .data import Data,collate,move
from .metrics import Transcriber,reference,scores,summary


def amp(cfg):
    t = cfg['training']
    return torch.autocast('cuda',dtype=torch.bfloat16,
                          enabled=t['device'].startswith('cuda') and t['precision']=='bf16')


@contextmanager
def evaluating(model):
    mode = model.training
    model.eval()
    try:
        with torch.inference_mode(),torch.random.fork_rng(devices=[torch.cuda.current_device()]
                                                            if next(model.parameters()).is_cuda else []):
            yield
    finally:
        model.train(mode)


def ce_validation(model,data,limit=None):
    cfg = data.cfg
    t = cfg['training']
    n = t['micro_batch_size']
    pairs = data.pairs['ce'][:limit]
    rows,full,meta = [],[],[]
    with evaluating(model),amp(cfg):
        for i in range(0,len(pairs),n):
            b = move(collate([data.validation(p) for p in pairs[i:i+n]]),t['device'])
            rows.append(objective(model,b)[1])
            meta.extend(b['meta'])
            b.update(levels=torch.zeros_like(b['levels']),mask=b['valid'])
            full.append(objective(model,b)[1][:,0])
    return dict(**summary(torch.cat(rows),meta),val_ce_cb0_full_mask=torch.cat(full).mean().item())


def decoder_info(data):
    info = data.cache.ready['dac']
    path = data.cfg['codec']['checkpoint_path']
    resolved = metadata(path or (info['path'] if Path(info['path']).exists() else None))
    if dict(info,path=resolved['path'])!=resolved:
        raise ValueError('DAC implementation or weights changed. Rebuild cache.')
    return resolved


def verify(data):
    cfg = data.cfg
    path = cfg['validation']['transcriber']
    if not path:
        return dict(mode='ce',reason='No ADTOF ONNX file configured')
    detector = Transcriber(path)
    root = cfg['data']['root']
    clips = []
    for p in data.pairs['generation'][:16]:
        t = data.cache.rows[p['target']]
        clips.append((reference(root,t),detector(target_audio(root,t))))
    result = scores(clips)
    reliable = all(result[k]['f1']>=cfg['validation']['verification_min_f1']
                   for k in ('kick','snare','hihat'))
    return dict(mode='macro_f1_30ms' if reliable else 'ce',real_audio=result,detector=detector.info)


def generation_validation(model,data,count,folder,verification):
    cfg = data.cfg
    device = cfg['training']['device']
    g = cfg['generation']
    clips = []
    detector = None
    if 'detector' in verification:
        detector = Transcriber(cfg['validation']['transcriber'])
        if detector.info!=verification['detector']:
            raise ValueError('Transcription protocol changed')
    folder.mkdir(exist_ok=True,parents=True)
    with evaluating(model):
        codec = load_dac(decoder_info(data),device,decoder_only=True)
        for i,p in enumerate(data.pairs['generation'][:count]):
            b = move(collate([data.validation(p,with_codes=False)]),device)
            with amp(cfg):
                codes = generate(model,b['h'],b['states'],b['text_mask'],p['length'],
                                 p['generation_seed'],g['iterations'],g['temperature'])
            x = decode(codec,codes)[0,0].cpu().numpy()
            sf.write(folder/f"{i:02d}-{p['target']}.wav",x,RATE,subtype='FLOAT')
            if detector:
                t = data.cache.rows[p['target']]
                clips.append((reference(cfg['data']['root'],t),detector(x)))
    return dict(generated=count,**(scores(clips) if clips else {}))


def protocol(total,ce_seconds,four_seconds,remaining,cfg):
    v = cfg['validation']
    for n,interval in [(v['generation_num_pairs'],v['generation_interval']),(16,10000),(16,20000)]:
        ng = math.ceil(total/interval)
        nc = math.ceil(total/v['ce_interval'])
        estimate = nc*ce_seconds+ng*n*four_seconds/4
        if estimate*1.1 <= remaining:
            return dict(count=n,interval=interval,estimate=estimate,ce_seconds=ce_seconds,
                        generation_seconds=n*four_seconds/4)
    raise RuntimeError('Even 16 clips every 20k updates exceed validation budget. Training paused.')


def benchmark(model,data,out,total,verification,remaining):
    start = monotonic()
    ce_validation(model,data)
    mid = monotonic()
    generation_validation(model,data,4,out/'samples/calibration',verification)
    end = monotonic()
    return protocol(total,mid-start,end-mid,remaining-(end-start),data.cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',default='configs/scaled_tria.yaml')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--ce-only',action='store_true')
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    state = torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    out = Path(cfg['experiment']['output_dir'])
    data = Data(cfg,out)
    if state['manifest_fingerprints']!=data.fingerprint or cfg['model']!=state['config']['model']:
        raise ValueError('Checkpoint and validation inputs differ')
    model = ScaledTRIA(state['config'])
    model.load_state_dict(state['model'])
    model.to(cfg['training']['device'])
    results = ce_validation(model,data)
    folder = out/'standalone'/str(state['global_step'])
    if not args.ce_only:
        if not state['validation_protocol']:
            raise ValueError('Generation protocol not calibrated yet. Use --ce-only.')
        if cfg['generation']!=state['config']['generation']:
            raise ValueError('Generation settings changed')
        results.update(generation_validation(model,data,state['validation_protocol']['count'],
                                             folder,state['verification']))
    write(folder/('ce.json' if args.ce_only else 'metrics.json'),results)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
