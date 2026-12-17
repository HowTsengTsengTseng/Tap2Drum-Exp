"""Small setup steps used by run_all.sh before the existing pipeline."""
import argparse
import csv
import io
import os
import shutil
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
import yaml

from tap2drum.common import ROOT, atomic, audio, write


def ensure_dac(path=None):
    from tap2drum.codec import NAME, metadata
    try:
        return metadata(path)['path']
    except FileNotFoundError:
        if path or os.environ.get('DAC_CHECKPOINT'):
            raise
    dest = ROOT/'pretrained'/NAME
    # This Git LFS pointer has the same SHA-256 as the previous TRIA experiment.
    base = 'https://media.githubusercontent.com/media/interactiveaudiolab/tria'
    rev = 'ad9dfc99dc92b64b977aa2f573e1a1fd8dd0693a'
    for ref in (rev, 'main'):
        url = f'{base}/{ref}/pretrained/tokenizer/dac/{NAME}'
        try:
            print('Downloading TRIA DAC from',url,file=sys.stderr)
            with atomic(dest) as tmp:
                with urllib.request.urlopen(url,timeout=120) as src, tmp.open('wb') as out:
                    shutil.copyfileobj(src,out,1024*1024)
                metadata(tmp)  # Never publish partial or unexpected weights.
            return str(dest)
        except (OSError,ValueError) as exc:
            print(exc,file=sys.stderr)
    raise RuntimeError(f'Could not fetch {NAME}. Set DAC_CHECKPOINT to a verified local file.')


def spectrum(path):
    """Relative energy across logarithmic bands of the shared training references."""
    x = audio(path)[:32000*30]
    frames = x[:len(x)//1024*1024].reshape(-1,1024)
    if not len(frames) or not np.isfinite(x).all() or not x.any():
        raise ValueError(f'Unusable reference {path}')
    power = np.abs(np.fft.rfft(frames*np.hanning(1024)))**2
    edges = np.unique(np.geomspace(1,513,25).round().astype(int))
    bands = np.add.reduceat(power.mean(0),edges[:-1])
    return np.log10(bands/bands.sum()+1e-8)


def select_kits(data,inventory,dest):
    if dest.exists():
        return
    with inventory.open(encoding='utf-8-sig') as f:
        candidates = sorted((r for r in csv.DictReader(f) if r['complete']=='True'),
                            key=lambda r:r['kit_name'])
    features,rows = [],[]
    for row in candidates:
        refs = row['audition_wavs'].split('|')
        if len(refs)!=3:
            continue
        try:
            features.append(np.mean([spectrum(data/p) for p in refs],axis=0))
        except (OSError,RuntimeError,ValueError) as exc:
            print('Skipping kit',row['kit_name'],exc,file=sys.stderr)
            continue
        rows.append(row)
    if len(rows)<16:
        raise ValueError('Need 16 complete kits with three valid training references each')
    x = np.stack(features)
    # Start near the center and maximize distance to the nearest chosen kit.
    chosen = [int(np.argmin(np.linalg.norm(x-x.mean(0),axis=1)))]
    while len(chosen)<16:
        distances = np.linalg.norm(x[:,None]-x[chosen],axis=2).min(1)
        distances[chosen] = -1
        chosen.append(int(distances.argmax()))
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    for i in chosen:
        writer.writerow(dict(rows[i],rationale='Automatic spectral diversity on three training references'))
    write(dest,buf.getvalue())
    print('Selected kits:',[rows[i]['kit_name'] for i in chosen])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['setup','kits'])
    p.add_argument('data',type=Path)
    p.add_argument('root',type=Path)
    args = p.parse_args()
    root = args.root
    if args.action=='kits':
        select_kits(args.data,root/'reports/kits.csv',root/'auto_kits.csv')
        return
    import torch
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    for option in ('WORKERS','DAC_BATCH'):
        if int(os.getenv(option,'1'))<1:
            raise ValueError(f'{option} must be positive')
    if os.getenv('MICRO_BATCH','12') not in ('6','8','12'):
        raise ValueError('MICRO_BATCH must be 6, 8 or 12')
    hours = float(os.getenv('SESSION_HOURS','48'))
    if not math.isfinite(hours) or hours<=0:
        raise ValueError('SESSION_HOURS must be positive')
    cfg = yaml.safe_load((ROOT/'configs/scaled_tria.yaml').read_text())
    device = os.getenv('DEVICE',cfg['training']['device'])
    if device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Check PyTorch, driver and CUDA_VISIBLE_DEVICES.')
        if cfg['training']['precision']=='bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Training requires CUDA BF16 support')
    cfg['training']['device'] = device
    cfg['data'].update(root=str(args.data.resolve()),processed_root=str(root.resolve()))
    cfg['experiment']['output_dir'] = os.getenv('RUN_DIR',cfg['experiment']['output_dir'])
    cfg['codec']['checkpoint_path'] = ensure_dac(cfg['codec']['checkpoint_path'])
    if os.getenv('ADTOF_PATH'):
        cfg['validation']['transcriber'] = str(Path(os.environ['ADTOF_PATH']).resolve(strict=True))
    path = root/'pipeline.yaml'
    if path.exists() and yaml.safe_load(path.read_text())!=cfg:
        raise ValueError('Pipeline settings changed. Use a separate PROCESSED_ROOT and RUN_DIR.')
    write(path,yaml.safe_dump(cfg))
    print(cfg['codec']['checkpoint_path'])
    print(cfg['experiment']['output_dir'])
    print(device)


if __name__=='__main__':
    main()
