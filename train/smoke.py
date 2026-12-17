from copy import deepcopy
from pathlib import Path

import torch
from time import monotonic
from .data import Data,batches
from .model import ScaledTRIA,generate
from .runtime import optimizer,update,checkpoint,restore,memory
from .validation import generation_validation,ce_validation,decoder_info


def tiny(cfg):
    cfg = deepcopy(cfg)
    cfg['model'].update(d_model=32,num_layers=2,num_heads=4,head_dim=8,ffn_dim=64)
    cfg['training'].update(device='cpu',precision='fp32')
    return cfg


def synthetic_batches(n):
    while True:
        yield dict(h=torch.rand(n,3,12),states=torch.randn(n,4,768),
                   codes=torch.randint(1024,(n,9,20)),levels=torch.randint(9,(n,)),
                   text_mask=torch.ones(n,4,dtype=torch.bool),valid=torch.ones(n,20,dtype=torch.bool),
                   mask=torch.rand(n,20)<.7,meta=[dict(kind='random',cross=False,template=3,fallback=False)]*n)


def smoke(cfg,real=False):
    started = monotonic()
    out = Path(cfg['experiment']['output_dir'])/'smoke'/('real' if real else 'synthetic')
    if real:
        data = Data(cfg,out,smoke=True)
        decoder_info(data)
        loader = batches(data,cfg,0)
        fingerprint = data.fingerprint
    else:
        torch.set_num_threads(2)
        cfg = tiny(cfg)
        loader = synthetic_batches(cfg['training']['micro_batch_size'])
        fingerprint = 'synthetic'
    t = cfg['training']
    model = ScaledTRIA(cfg).to(t['device'])
    opt = optimizer(model,t)
    print(model.counts())
    for step in (1,2):
        rows,_,metrics,_ = update(model,opt,loader,cfg,step,120000,inspect_heads=True)
        print(step,rows[:,0].mean().item(),metrics)
    state = dict(global_step=2,total_updates=120000,config=cfg,manifest_fingerprints=fingerprint,
                 elapsed_gpu_seconds=monotonic()-started,smoke=True)
    path = checkpoint(out,model,opt,state)
    expected = torch.rand(3)
    restored = restore(path,model,opt,cfg,fingerprint)
    assert restored==state and torch.equal(expected,torch.rand(3))
    if real:
        print(ce_validation(model,data,4))
        print(generation_validation(model,data,1,out/'samples',{}))
    else:
        b = next(loader)
        codes = generate(model,b['h'][:1],b['states'][:1],b['text_mask'][:1],20,42)
        assert codes.shape==(1,9,20)
    print('Peak memory (bytes)',memory(t['device']))
    print('Smoke test passed:',out)
