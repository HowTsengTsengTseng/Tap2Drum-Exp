"""Single-device Scaled TRIA training. All intervals count optimizer steps."""
import argparse
import json
import random
import signal
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import yaml

from tap2drum.common import write
from .data import Data,batches
from .metrics import selection,summary
from .model import ScaledTRIA
from .runtime import best,checkpoint,memory,optimizer,restore,schedule,update
from .smoke import smoke
from .validation import benchmark,ce_validation,decoder_info,generation_validation,verify


def log(out,name,step,metrics):
    line = json.dumps(dict(metrics,global_step=step),allow_nan=False)
    with (out/f'{name}_metrics.jsonl').open('a') as f:
        f.write(line+'\n')
    print(line,flush=True)


def run(cfg,args):
    start = monotonic()
    t,v,budget = cfg['training'],cfg['validation'],cfg['budget']
    out = Path(cfg['experiment']['output_dir'])
    session = (args.session_hours or t['session_hours'])*3600
    interrupted = False
    def stop(*_):
        nonlocal interrupted
        interrupted = True
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,stop)
    data = Data(cfg,out)
    decoder_info(data)
    files = sorted((out/'checkpoints').glob('step_*.pt'))
    if files and not args.resume:
        raise ValueError('Existing run. Use --resume latest or a new output_dir.')
    model = ScaledTRIA(cfg).to(t['device'])
    print(model.counts(),flush=True)
    opt = optimizer(model,t)
    if args.resume:
        if args.resume=='latest' and not files:
            raise FileNotFoundError('No checkpoints to resume')
        path = files[-1] if args.resume=='latest' else Path(args.resume)
        s = restore(path,model,opt,cfg,data.fingerprint)
    else:
        s = dict(config=cfg,global_step=0,total_updates=t['target_updates'],best_metric=None,
                 best_step=None,manifest_fingerprints=data.fingerprint,calibration=None,
                 validation_protocol=None,elapsed_gpu_seconds=0.,optimization=0.,validation=0.,
                 timings=Counter(),steady=0.,pending=False)
        before = monotonic()
        s['verification'] = verify(data)
        s['validation'] += monotonic()-before
    verification = s['verification']
    write(out/'config.yaml',yaml.safe_dump(dict(cfg,selection_mode=verification['mode'])))
    write(out/'reports/transcriber.json',verification)
    print('Selection:',verification,flush=True)
    previous = s['elapsed_gpu_seconds']
    # Include time spent serializing the last checkpoint and previous sessions.
    ledger = out/'runtime.json'
    if args.resume and ledger.exists():
        previous = max(previous,json.loads(ledger.read_text())['elapsed_gpu_seconds'])
    def elapsed():
        return previous+monotonic()-start
    def available():
        return min(session-(monotonic()-start),budget['total_gpu_hours']*3600-elapsed())-120
    def persist():
        s['elapsed_gpu_seconds'] = elapsed()
        path = checkpoint(out,model,opt,s)
        write(ledger,dict(elapsed_gpu_seconds=elapsed()))
        print('Saved',path,flush=True)
    def validate():
        step = s['global_step']
        protocol = s['validation_protocol']
        gen = step%protocol['interval']==0 or step==s['total_updates']
        estimate = protocol['ce_seconds']+(protocol['generation_seconds'] if gen else 0.)
        if available()<estimate*1.1 or s['validation']+estimate>budget['validation_hours']*3600:
            return False
        before = monotonic()
        results = ce_validation(model,data)
        if gen:
            results.update(generation_validation(model,data,protocol['count'],
                                                  out/'samples'/f'step_{step:06d}',verification))
        results['seconds'] = monotonic()-before
        s['validation'] += results['seconds']
        log(out,'validation',step,results)
        rank = selection(results,verification['mode'],step)
        s['pending'] = False
        if rank is not None and (s['best_metric'] is None or rank>s['best_metric']):
            s.update(best_metric=rank,best_step=step,elapsed_gpu_seconds=elapsed())
            best(out,model,s,results)
        return True

    loader = None
    stats,meta = [],[]
    window = Counter()
    while True:
        step = s['global_step']
        if interrupted or available()<=0:
            print('Interrupted or runtime limit approaching')
            break
        if step>=t['calibration_updates'] and s['validation_protocol'] is None:
            if not s['calibration']:
                mean = s['steady']/(step-100)
                try:
                    s['total_updates'] = schedule(s['optimization'],mean,cfg)
                except RuntimeError:
                    persist()
                    raise
                s['calibration'] = dict(total_updates=s['total_updates'],seconds_per_update=mean,
                                        timings=dict(s['timings']),memory=memory(t['device']))
                write(out/'calibration.json',s['calibration'])
                persist()
            if s['validation']>=budget['validation_hours']*3600:
                print('Validation budget exhausted before protocol selection')
                break
            if available()<300:
                print('Reserve five minutes for validation calibration. Resume next session.')
                break
            before = monotonic()
            try:
                s['validation_protocol'] = benchmark(model,data,out,s['total_updates'],verification,
                                                      budget['validation_hours']*3600-s['validation'])
            except Exception:
                s['validation'] += monotonic()-before
                persist()
                raise
            s['validation'] += monotonic()-before
            write(out/'validation_protocol.json',s['validation_protocol'])
            persist()
            continue
        if s['pending']:
            if not validate():
                print('Insufficient session or validation budget. Pending validation saved.')
                break
            persist()
            continue
        if step>=s['total_updates']:
            print('Training completed')
            return
        mean = s['optimization']/max(1,step)
        reserve = 0.
        if s['validation_protocol']:
            protocol = s['validation_protocol']
            reserve = 1.1*(protocol['ce_seconds']+protocol['generation_seconds'])
        if (s['optimization']+mean>budget['optimization_hours']*3600 or available()<mean or
                elapsed()+mean+reserve+120>budget['total_gpu_hours']*3600):
            print('Optimization or session budget reached')
            break
        if loader is None:
            loader = batches(data,cfg,step)
        step += 1
        rows,info,metrics,times = update(model,opt,loader,cfg,step,s['total_updates'])
        s['global_step'] = step
        s['optimization'] += times['total']
        if not s['calibration']:
            s['timings'].update(times)
            if step>100:
                s['steady'] += times['total']
        stats.append(rows)
        meta.extend(info)
        window.update(times)
        if step%t['log_interval']==0 or step==s['total_updates']:
            sec = window['total']/len(stats)
            log(out,'train',step,dict(**summary(torch.cat(stats),meta),**metrics,
                 seconds_per_update=sec,examples_per_second=48/sec,memory=memory(t['device']),
                 elapsed_hours=elapsed()/3600,remaining_optimization_hours=(s['total_updates']-step)*sec/3600))
            stats.clear()
            meta.clear()
            window.clear()
        protocol = s['validation_protocol']
        s['pending'] = bool(protocol and (step%v['ce_interval']==0 or
                            step%protocol['interval']==0 or step==s['total_updates']))
        if step%t['checkpoint_interval']==0:
            persist()
    persist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',default='configs/scaled_tria.yaml')
    p.add_argument('--resume')
    p.add_argument('--session-hours',type=float)
    p.add_argument('--micro-batch',type=int,choices=(6,8,12))
    p.add_argument('--device')
    p.add_argument('--processed-root')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--inspect-model',action='store_true')
    mode.add_argument('--check-data',action='store_true')
    mode.add_argument('--smoke-test',choices=('synthetic','real'))
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    t = cfg['training']
    if args.micro_batch:
        t.update(micro_batch_size=args.micro_batch,gradient_accumulation_steps=48//args.micro_batch)
    if args.device:
        t['device'] = args.device
    if args.processed_root:
        cfg['data']['processed_root'] = args.processed_root
    seed = cfg['experiment']['seed']
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if args.inspect_model:
        print(ScaledTRIA(cfg).counts())
    elif args.check_data:
        data = Data(cfg,Path(cfg['experiment']['output_dir']))
        print(data.fingerprint,decoder_info(data),len(data.pairs['ce']),len(data.pairs['generation']))
    elif args.smoke_test:
        smoke(cfg,args.smoke_test=='real')
    else:
        run(cfg,args)


if __name__=='__main__':
    main()
