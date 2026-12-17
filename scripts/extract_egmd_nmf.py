import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import multiprocessing as mp
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tap2drum.common import stage_lock, Cache, config, parser, table, write
from tap2drum.rhythm import process


def run(args):
    root = args.output_root
    with stage_lock(root,'nmf'):
        extract(args,root)


def extract(args,root):
    cfg = config(args)
    cache = Cache(root,'nmf',cfg['fingerprints']['nmf'],args.resume)
    jobs = table(root,'nmf_jobs')
    pending = [j for j in jobs if j['h'] not in cache.index]
    total = len(pending)
    if not total:
        if not args.benchmark and not (root/'reports/nmf_diagnostics.json').exists():
            write(root/'reports/nmf_diagnostics.json',dict(planned=len(jobs),cached=len(jobs),
                  done=0,remaining_seconds=0,failed={},invalid=0,
                  silent=sum(cache.index[j['h']][2]['zero'] for j in jobs),
                  convergence_warnings=sum(cache.index[j['h']][2]['convergence_warning'] for j in jobs)))
        print('All H entries verified.')
        return
    (root/'READY.json').unlink(missing_ok=True)
    (root/'SMOKE.json').unlink(missing_ok=True)
    rec = {r['recording']:r for r in table(root,'recordings')}
    groups = defaultdict(list)
    for j in pending[:args.benchmark]:
        groups[j['source']].append(j)
    tasks = [(args.data_root,rec[k],v) for k,v in groups.items()]
    cpus = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    workers = min(args.workers,cpus,int(os.getenv('SLURM_CPUS_PER_TASK',cpus)))
    started = time.monotonic()
    rows, arrays, failed = [], [], {}
    done = warnings = 0
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as executor:
        for i in range(0,len(tasks),workers*2):
            for group in executor.map(process,tasks[i:i+workers*2]):
                for k,h,info in group:
                    if h is None:
                        failed[k] = info
                        continue
                    rows.append(dict(key=k,**info))
                    arrays.append(h)
                    done += 1
                    warnings += info['convergence_warning']
                if len(rows)>=128:
                    cache.put(rows,arrays)
                    rows,arrays = [],[]
                    print(done,'/',total,flush=True)
    if rows:
        cache.put(rows,arrays)
    elapsed = time.monotonic()-started
    stats = dict(planned=len(jobs),cached=len(jobs)-total,
        silent=sum(cache.index[j['h']][2]['zero'] for j in jobs if j['h'] in cache.index),
        total_convergence_warnings=sum(cache.index[j['h']][2]['convergence_warning']
                                       for j in jobs if j['h'] in cache.index),
        invalid=sum(msg=='invalid NMF' for msg in failed.values()),
        convergence_warnings=warnings,done=done,seconds=elapsed,clips_per_second=done/elapsed,
        warning_rate=warnings/max(1,done),failed=failed,workers=workers,
        remaining_seconds=(total-done)*elapsed/done if done else None)
    print(stats)
    write(root/'reports'/('benchmark.json' if args.benchmark else 'nmf.json'),stats)
    write(root/'reports'/('nmf_benchmark.json' if args.benchmark else 'nmf_diagnostics.json'),stats)
    if failed:
        raise RuntimeError('Failed NMF jobs. See reports.')


if __name__=='__main__':
    p = parser()
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--benchmark',type=int,choices=range(1,101),metavar='1..100')
    args = p.parse_args()
    if args.workers<1:
        p.error('workers must be positive')
    run(args)
