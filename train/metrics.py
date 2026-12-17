"""Training diagnostics and clip-level E-GMD rhythm scoring."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from tap2drum.common import SR, digest

DRUMS = {'kick':(0,.22,{35,36}),'snare':(1,.24,{37,38,40}),'hihat':(3,.22,{42,44,46})}


def summary(stats,meta):
    levels,kinds = defaultdict(list),defaultdict(list)
    rows = stats.cpu().tolist()
    for row,m in zip(rows,meta,strict=True):
        levels[int(row[-1])].append(row)
        kinds[m['kind']].append(row)
    def metrics(group):
        return dict(ce=sum(r[0] for r in group)/len(group),
                    accuracy=sum(r[1] for r in group)/sum(r[2] for r in group),
                    frequency=len(group)/len(rows))
    return dict(**metrics(rows),codebooks={k:metrics(v) for k,v in levels.items()},
                strategies={k:metrics(v) for k,v in kinds.items()},
                mask_ratio=sum(r[2] for r in rows)/sum(r[3] for r in rows),
                rhythm_dropout=sum(r[4] for r in rows)/len(rows),
                cross_kit=sum(m['cross'] for m in meta)/len(rows),
                fallback=sum(m['fallback'] for m in meta)/len(rows),
                templates={k:n/len(rows) for k,n in Counter(m['template'] for m in meta).items()})


def reference(root,t):
    from tap2drum.plan import notes,window
    events = window(notes(Path(root)/t['midi_filename']),t['start'])
    return {label:[(s-t['start'])/SR for s,n,_ in events if n in pitches]
            for label,(_,_,pitches) in DRUMS.items()}


def counts(gt,pred,tolerance=.03):
    # Earliest compatible events can always be paired without reducing cardinality.
    gt,pred = sorted(gt),sorted(pred)
    i = j = tp = 0
    while i<len(gt) and j<len(pred):
        if pred[j]<gt[i]-tolerance-1e-12:
            j += 1
        elif pred[j]>gt[i]+tolerance+1e-12:
            i += 1
        else:
            tp += 1
            i += 1
            j += 1
    return tp,len(pred)-tp,len(gt)-tp


def scores(clips):
    result = {}
    for label in DRUMS:
        tp,fp,fn = map(int,np.sum([counts(gt[label],pred[label]) for gt,pred in clips],axis=0))
        result[label] = dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                             f1=2*tp/max(1,2*tp+fp+fn))
    result['macro_f1_30ms'] = sum(v['f1'] for v in result.values())/3
    return result


class Transcriber:
    """ADTOF ONNX and peak picking used by the local TRIA evaluation."""
    def __init__(self,path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
        self.info = dict(sha256=digest(Path(path)),runtime=ort.__version__,sample_rate=44100,
                         frame_ms=10,local_window=3,baseline_window=11,min_gap_ms=20,
                         classes={k:[i,v] for k,(i,v,_) in DRUMS.items()})

    def __call__(self,audio):
        values = self.session.run(['activations'],{'waveform':audio[None].astype(np.float32)})[0][0]
        result = {}
        for label,(col,threshold,_) in DRUMS.items():
            v = values[:,col]
            peaks = np.flatnonzero((v>=threshold)&(v>=maximum_filter1d(v,3))&(v>=uniform_filter1d(v,11)))
            hits = []
            for i in peaks:
                if not hits or i-hits[-1]>=2:
                    hits.append(i)
                elif v[i]>v[hits[-1]]:
                    hits[-1] = i
            result[label] = [i*.01 for i in hits]
        return result


def selection(metrics,mode,step):
    if mode=='macro_f1_30ms' and mode not in metrics:
        return None
    primary = metrics[mode] if mode=='macro_f1_30ms' else -metrics['ce']
    return primary,-metrics['val_ce_cb0_full_mask'],-step
