import warnings
import time
from sklearn.exceptions import ConvergenceWarning
import numpy as np
from scipy.signal import get_window
from sklearn.decomposition import NMF

from .common import SR, NMF_OPTIONS, crop, load_record


def magnitude(x, seconds):
    if len(x) != seconds*SR:
        raise ValueError('unexpected crop length')
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x,1024),2048)[::640][:-1]
    v = abs(np.fft.rfft(windows*get_window('hann',2048),axis=1)).T
    return v/(v.max()+1e-8)


def rhythm(x, seconds=10):
    v = magnitude(x,seconds)
    if not v.any():
        return np.zeros((3,50*seconds),dtype='float32'), dict(
            warnings=[],convergence_warning=False,iterations=0,error=0.,zero=True,
            centers=[None]*3)
    model = NMF(**NMF_OPTIONS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        w = model.fit_transform(v)
    w,h,centers = compensate(w,model.components_)
    q = np.percentile(h,99)
    if q < 1e-8:
        q = h.max()
    if q:
        h = np.log1p(10*np.clip(h/q,0,2))
    if not np.isfinite(h).all() or h.min()<0 or h.shape != (3,50*seconds):
        raise ValueError('invalid NMF')
    return h.astype('float32'),dict(warnings=[str(m.message) for m in caught],
        convergence_warning=any(issubclass(m.category,ConvergenceWarning) for m in caught),
        iterations=int(model.n_iter_),error=float(model.reconstruction_err_),zero=not bool(q),
        centers=[float(c) if np.isfinite(c) else None for c in centers])


def process(task):
    data, rec, jobs = task
    results = []
    started = time.monotonic()
    try:
        x = load_record(data,rec)
    except Exception as exc:
        return [(j['h'],None,str(exc)) for j in jobs]
    decode = (time.monotonic()-started)/len(jobs)
    for job in jobs:
        started = time.monotonic()
        try:
            h,info = rhythm(crop(x,job['start']))
            info['seconds'] = time.monotonic()-started+decode
            results.append((job['h'],h,info))
        except Exception as exc:
            results.append((job['h'],None,str(exc)))
    return results


def compensate(w,h):
    a = w.sum(axis=0)
    h = h*a[:,None]
    w = w.copy()
    w /= np.maximum(a,1e-8)
    centers = np.fft.rfftfreq(2048,1/SR) @ w
    centers[a==0] = np.inf
    order = np.argsort(centers,kind='stable')
    return w[:,order],h[order],centers[order]
