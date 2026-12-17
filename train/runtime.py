"""Update-based schedule, timing and atomic resume state."""
import math
import random
from collections import Counter
from time import monotonic

import numpy as np
import torch
import yaml

from tap2drum.common import atomic,write
from .model import objective
from .validation import amp
from .data import move


def rate(t,step,total):
    warm = t['warmup_updates']
    peak,low = t['learning_rate'],t['min_learning_rate']
    if step<=warm:
        return peak*step/warm
    p = min(1.,(step-warm)/(total-warm))
    return low+(peak-low)*.5*(1+math.cos(math.pi*p))


def schedule(elapsed,mean,cfg):
    t = cfg['training']
    budget = t['calibration_updates']+math.floor((cfg['budget']['optimization_hours']*3600-elapsed)/mean)
    total = next((n for n in (150000,120000,100000) if budget>=n),budget//1000*1000)
    total = min(total,t['max_updates'])
    if total<t['warmup_updates']+1000:
        raise RuntimeError(f'Only {budget} updates fit. Insufficient warm-up and decay budget.')
    return total


def memory(device):
    if not device.startswith('cuda'):
        return dict(allocated=0,reserved=0)
    return dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device))


def optimizer(model,t):
    if t['micro_batch_size']*t['gradient_accumulation_steps']!=48 or t['effective_batch_size']!=48:
        raise ValueError('Effective batch size must equal 48')
    return torch.optim.AdamW(model.parameters(),lr=t['learning_rate'],betas=tuple(t['betas']),
                             eps=t['eps'],weight_decay=t['weight_decay'])


def update(model,opt,loader,cfg,step,total,inspect_heads=False):
    t = cfg['training']
    device = t['device']
    def now():
        if device.startswith('cuda'):
            torch.cuda.synchronize(device)
        return monotonic()
    start = now()
    lr = rate(t,step,total)
    for group in opt.param_groups:
        group['lr'] = lr
    model.train()
    opt.zero_grad(set_to_none=True)
    times = Counter()
    stats,meta = [],[]
    n = t['gradient_accumulation_steps']
    for i in range(n):
        a = now()
        b = move(next(loader),device)
        if inspect_heads:
            b['levels'] = (torch.arange(len(b['levels']),device=device)+i*t['micro_batch_size'])%9
        loaded = now()
        with amp(cfg):
            loss,rows = objective(model,b)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at update {step}')
        forward = now()
        (loss/n).backward()
        end = now()
        times.update(data=loaded-a,forward=forward-loaded,backward=end-forward)
        stats.append(rows)
        meta.extend(b['meta'])
    if inspect_heads and not all(h.weight.grad is not None and h.weight.grad.abs().sum()>0
                                 for h in model.output_heads):
        raise RuntimeError('Missing output head gradients')
    times['accumulation'] = now()-start
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),t['gradient_clip_norm'],error_if_nonfinite=True)
    opt.step()
    times['total'] = now()-start
    times['optimizer'] = times['total']-times['accumulation']
    return torch.cat(stats),meta,dict(lr=lr,gradient_norm=norm.item()),times


def save(path,payload):
    with atomic(path) as tmp:
        torch.save(payload,tmp)


def snapshot(model,opt,state):
    return dict(state,model=model.state_dict(),optimizer=opt.state_dict(),
                scheduler=dict(step=state['global_step'],total=state['total_updates']),
                sampler_state=state['global_step']*48,python_rng_state=random.getstate(),
                numpy_rng_state=np.random.get_state(),torch_rng_state=torch.get_rng_state(),
                cuda_rng_state=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [])


def restore(path,model,opt,cfg,fingerprint):
    state = torch.load(path,map_location='cpu',weights_only=False)
    if state['manifest_fingerprints']!=fingerprint:
        raise ValueError('Preprocessing artifacts differ from checkpoint')
    if state['config']!=cfg:
        raise ValueError('Resume configuration differs. Use CLI --session-hours for session limits.')
    step = state['global_step']
    if state.pop('scheduler')!=dict(step=step,total=state['total_updates']) or state.pop('sampler_state')!=step*48:
        raise ValueError('Schedule or sampler inconsistent')
    model.load_state_dict(state.pop('model'))
    opt.load_state_dict(state.pop('optimizer'))
    random.setstate(state.pop('python_rng_state'))
    np.random.set_state(state.pop('numpy_rng_state'))
    torch.set_rng_state(state.pop('torch_rng_state'))
    cuda = state.pop('cuda_rng_state')
    if cuda:
        torch.cuda.set_rng_state_all(cuda)
    return state


def checkpoint(out,model,opt,state):
    folder = out/'checkpoints'
    path = folder/f"step_{state['global_step']:06d}.pt"
    save(path,snapshot(model,opt,state))
    for old in sorted(folder.glob('step_*.pt'))[:-state['config']['checkpoint']['keep_last']]:
        if old!=path:
            old.unlink()
    return path


def best(out,model,state,metrics):
    folder = out/'best'
    save(folder/'model.pt',dict(state,model=model.state_dict()))
    write(folder/'config.yaml',yaml.safe_dump(state['config']))
    write(folder/'metrics.json',metrics)
