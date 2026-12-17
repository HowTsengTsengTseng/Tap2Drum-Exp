"""Bidirectional hierarchical masked DAC predictor."""
import math
from collections import Counter

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def align(h, frames):
    # Centered STFT at sample 0. Each DAC frame covers a 512-sample bin.
    t = (torch.arange(frames, device=h.device) * 512 + 255.5) * (50 / 44100)
    t = t.clamp(max=h.size(-1)-1)
    return torch.lerp(h.index_select(-1, t.long()), h.index_select(-1, t.ceil().long()), t.frac())


def rotate(x, rope):
    cos, sin = rope
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*cos-b*sin, b*cos+a*sin), dim=-1)


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.query = nn.Linear(d,d)
        self.kv = nn.Linear(d,2*d)
        self.out = nn.Linear(d,d)

    def forward(self, x, memory, valid, rope=None):
        def split(t):
            return t.unflatten(-1, (self.heads,-1)).transpose(1,2)
        q = split(self.query(x))
        k,v = map(split,self.kv(memory).chunk(2,-1))
        if rope is not None:
            q,k = rotate(q,rope),rotate(k,rope)
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:],
                                            dropout_p=self.dropout if self.training else 0.)
        return self.out(y.transpose(1,2).flatten(2))


class Block(nn.Module):
    def __init__(self, d, heads, ffn, drop):
        super().__init__()
        self.self_attention = Attention(d,heads,drop)
        self.cross_attention = Attention(d,heads,drop)
        self.ffn = nn.Sequential(nn.Linear(d,ffn),nn.GELU(),nn.Dropout(drop),nn.Linear(ffn,d))
        self.norm1,self.norm2,self.norm3 = (nn.LayerNorm(d) for _ in range(3))
        self.dropout = nn.Dropout(drop)

    def forward(self, x, text, valid, text_mask, rope):
        z = self.norm1(x)
        x = x + self.dropout(self.self_attention(z,z,valid,rope))
        x = x + self.dropout(self.cross_attention(self.norm2(x),text,text_mask))
        return x + self.dropout(self.ffn(self.norm3(x)))


class ScaledTRIA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m,r = cfg['model'],cfg['rhythm']
        d = m['d_model']
        head = d//m['num_heads']
        if (head%2 or head*m['num_heads'] != d or head!=m['head_dim'] or
                m['causal'] or m['cross_attention_every'] != 1 or m['positional_encoding']!='rope'
                or m['tie_input_output_embeddings'] or not m['shared_mask_embedding']
                or not m['pre_norm'] or m['norm']!='layernorm' or m['activation']!='gelu'):
            raise ValueError("Invalid Scaled TRIA configuration")
        self.register_buffer("freq", 10000.**(-torch.arange(0,head,2).float()/head),persistent=False)
        self.token_embeddings = nn.ModuleList(nn.Embedding(1024,d) for _ in range(9))
        self.mask_embedding = nn.Parameter(torch.randn(d))
        self.level_embedding = nn.Embedding(9,d)
        self.text_projection = nn.Linear(768,d)
        self.rhythm_encoder = nn.Sequential()
        cin = 3
        for cout,k in zip(r['conv_channels'],r['kernel_sizes'],strict=True):
            self.rhythm_encoder.extend([nn.Conv1d(cin,cout,k,padding=k//2),nn.GELU()])
            cin = cout
        self.rhythm_projection = nn.Sequential(nn.Linear(cin,d),nn.LayerNorm(d),nn.Dropout(r['dropout']))
        self.condition_dropout = r['condition_dropout']
        self.blocks = nn.ModuleList(Block(d,m['num_heads'],m['ffn_dim'],m['dropout'])
                                    for _ in range(m['num_layers']))
        self.final_norm = nn.LayerNorm(d)
        self.output_heads = nn.ModuleList(nn.Linear(d,1024) for _ in range(9))
        self.checkpointing = cfg['training']['gradient_checkpointing']

    def counts(self):
        groups = Counter()
        for name,p in self.named_parameters():
            parts = name.split('.')
            groups[parts[2] if parts[0]=='blocks' else parts[0]] += p.numel()
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return dict(total=groups.total(),trainable=trainable,frozen=groups.total()-trainable,
                    modules=dict(groups))

    def inputs(self, codes, levels, mask, h, valid):
        x = 0
        for i,emb in enumerate(self.token_embeddings):
            visible = valid & ((levels[:,None]>i) | ((levels[:,None]==i) & ~mask))
            token = codes[:,i].masked_fill(~visible,0)
            x = x + emb(token)*visible.unsqueeze(-1)
        x = (x + self.mask_embedding*mask.unsqueeze(-1)) / (levels+1).sqrt()[:,None,None]
        x = x + self.level_embedding(levels)[:,None]
        rhythm = align(h,codes.size(-1))
        for layer in self.rhythm_encoder:
            rhythm = layer(rhythm*valid[:,None])
        rhythm = self.rhythm_projection(rhythm.transpose(1,2))
        drop = torch.zeros(len(x),device=x.device,dtype=torch.bool)
        if self.training:
            drop = torch.rand(len(x),device=x.device) < self.condition_dropout
        return x + rhythm*(mask & ~drop[:,None]).unsqueeze(-1), drop

    def forward(self, codes, levels, mask, h, states, text_mask, valid):
        x,drop = self.inputs(codes,levels,mask & valid,h,valid)
        text = self.text_projection(states)
        theta = torch.outer(torch.arange(x.size(1),device=x.device).float(),self.freq)
        rope = (theta.cos().to(text.dtype),theta.sin().to(text.dtype))
        for block in self.blocks:
            args = (x,text,valid,text_mask,rope)
            x = checkpoint(block,*args,use_reentrant=False) if self.checkpointing and self.training else block(*args)
        x = self.final_norm(x)
        # Project only the selected head per row, then restore batch order.
        groups = {}
        for j,c in enumerate(levels.tolist()):
            groups.setdefault(c,[]).append(j)
        if len(groups)==1:
            return self.output_heads[next(iter(groups))](x),drop
        rows = torch.tensor([i for g in groups.values() for i in g],device=x.device)
        chunks = x.index_select(0,rows).split([len(g) for g in groups.values()])
        logits = torch.cat([self.output_heads[c](z) for c,z in zip(groups,chunks)])
        return logits.index_select(0,rows.argsort()),drop


def masks(length, rng, cfg):
    kind = rng.choices(['full','random','span'],
                       weights=[cfg[k+'_mask_probability'] for k in ('full','random','span')])[0]
    if kind=='full':
        return kind,[True]*length
    if kind=='random':
        n = max(1,round(length*math.cos(math.pi*rng.random()/2)))
        indices = rng.sample(range(length),n)
    else:
        n = max(1,round(length*rng.uniform(cfg['span_min_ratio'],cfg['span_max_ratio'])))
        start = rng.randrange(length-n+1)
        indices = range(start,start+n)
    mask = [False]*length
    for i in indices:
        mask[i] = True
    return kind,mask


def objective(model,b):
    mask = b['mask'] & b['valid']
    logits,drop = model(b['codes'],b['levels'],mask,b['h'],b['states'],b['text_mask'],b['valid'])
    y = b['codes'][torch.arange(len(mask),device=mask.device),b['levels']].masked_fill(~mask,-100)
    ce = F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction='none').view_as(y)
    n = mask.sum(1)
    loss = ce.sum(1)/n
    correct = (logits.detach().argmax(-1)==y).sum(1)
    return loss.mean(),torch.stack([loss.detach(),correct,n,b['valid'].sum(1),drop,b['levels']],1)


@torch.inference_mode()
def generate(model,h,states,text_mask,frames,seed,iterations=(8,8,8,8,8,4,4,4,4),temperature=1.):
    if len(iterations)!=9 or min(iterations)<1 or temperature<=0 or frames<1:
        raise ValueError('Invalid generation settings')
    device = h.device
    rng = torch.Generator(device=device).manual_seed(seed)
    codes = torch.full((len(h),9,frames),-1,device=device,dtype=torch.long)
    valid = torch.ones_like(codes[:,0],dtype=torch.bool)
    mode = model.training
    model.eval()
    try:
        for c,steps in enumerate(iterations):
            levels = torch.full((len(h),),c,device=device,dtype=torch.long)
            mask = valid.clone()
            for j in range(1,steps+1):
                logits,_ = model(codes,levels,mask,h,states,text_mask,valid)
                p = (logits.float()/temperature).softmax(-1)
                sample = torch.multinomial(p.flatten(0,1),1,generator=rng).view_as(mask)
                confidence = p.gather(-1,sample.unsqueeze(-1)).squeeze(-1)
                remaining = int(frames*math.cos(math.pi*j/(2*steps))) if j<steps else 0
                low = confidence.masked_fill(~mask,2.).topk(remaining,largest=False).indices
                pending = torch.zeros_like(mask).scatter_(1,low,True)
                codes[:,c] = torch.where(mask & ~pending,sample,codes[:,c])
                mask = pending
        if codes.min()<0 or codes.max()>=1024:
            raise ValueError("Unresolved DAC token")
        return codes
    finally:
        model.train(mode)
