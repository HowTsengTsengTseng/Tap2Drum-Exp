import warnings
import numpy as np
from scipy.signal import get_window
from sklearn.decomposition import NMF

from .common import SR, crop, load_record


def magnitude(x, seconds):
    if len(x) != seconds*SR:
        raise ValueError('unexpected crop length')
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x,1024),2048)[::640][:-1]
    v = abs(np.fft.rfft(windows*get_window('hann',2048),axis=1)).T
    return v/(v.max()+1e-8)


def rhythm(x, seconds=10):
    v = magnitude(x,seconds)
    model = NMF(n_components=3,init='nndsvda',solver='cd',beta_loss='frobenius',
                max_iter=500,tol=1e-4,random_state=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        w = model.fit_transform(v)
    a = w.sum(axis=0)
    h = model.components_*a[:,None]
    w /= np.maximum(a,1e-8)
    centers = np.fft.rfftfreq(2048,1/SR) @ w
    centers[a==0] = np.inf
    order = np.argsort(centers,kind='stable')
    w,h = w[:,order],h[order]
    q = np.percentile(h,99)
    if q < 1e-8:
        q = h.max()
    if q:
        h = np.log1p(10*np.clip(h/q,0,2))
    if not np.isfinite(h).all() or h.shape != (3,50*seconds):
        raise ValueError('invalid NMF')
    return h.astype('float32'),dict(warnings=[str(m.message) for m in caught],
        iterations=int(model.n_iter_),error=float(model.reconstruction_err_),zero=not bool(q),
        centers=[float(c) if np.isfinite(c) else None for c in centers[order]])


def process(task):
    data, rec, jobs = task
    results = []
    try:
        x = load_record(data,rec)
    except Exception as exc:
        return [(j['h'],None,str(exc)) for j in jobs]
    for job in jobs:
        try:
            h,info = rhythm(crop(x,job['start']))
            results.append((job['h'],h,info))
        except Exception as exc:
            results.append((job['h'],None,str(exc)))
    return results
