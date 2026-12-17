"""Frozen TRIA DAC. All crop coordinates in the manifests are 32 kHz samples."""
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from .common import ROOT, SR, digest, key

RATE = 44100
SAMPLES = RATE * 10
SHA = "9ffa16e9cd52d67dadef026823403481930942f3fead32f44b75c4b60627246a"
NAME = "dac_44.1kHz_7.7kbps.pt"
PARAMS = dict(sample_rate=RATE, encoder_dim=64, encoder_rates=[2,4,8,8],
              decoder_dim=1536, decoder_rates=[8,8,4,2], n_codebooks=9,
              codebook_size=1024, codebook_dim=8, quantizer_dropout=0.0)


def metadata(path=None):
    path = path or os.getenv("DAC_CHECKPOINT")
    if not path:
        choices = [ROOT/"pretrained"/NAME] + [
            ROOT.parent/"NMF_tests"/repo/"pretrained/tokenizer/dac"/NAME
            for repo in ("tria", "tria_nmf_test")]
        path = next((p for p in choices if p.is_file()), choices[0])
    path = Path(path).expanduser().resolve()
    if digest(path) != SHA:
        raise ValueError("Expected the original TRIA 44.1 kHz 7.7 kbps checkpoint")
    folder = ROOT/"tap2drum/tria_dac"
    version = key([digest(p) for p in sorted(folder.rglob("*.py"))])
    return dict(source="TRIA", path=str(path), checkpoint_sha256=SHA,
                implementation=version, config=PARAMS, hop_length=512,
                preprocessing="mono-soxrHQ-rms-16-pad-right-v1", channels=1)


def target_audio(data, row):
    path = Path(data)/row["audio_filename"]
    if digest(path) != row["sha256"]:
        raise ValueError(f"{path} changed, re-plan")
    with sf.SoundFile(path) as f:
        rate = f.samplerate
        f.seek(round(row["start"] * rate / SR))
        x = f.read(rate*10, dtype="float32", always_2d=True).mean(axis=1)
    if len(x) < rate*10 - 1 or not np.isfinite(x).all() or not x.any():
        raise ValueError("Invalid DAC crop")
    if rate != RATE:
        x = soxr.resample(x, rate, RATE, quality="HQ")
    return np.pad(x[:SAMPLES], (0, max(0, SAMPLES-len(x))))


def load_dac(info, device="cpu", decoder_only=False):
    from .tria_dac import DAC
    if metadata(info["path"]) != info:
        raise ValueError("DAC metadata mismatch")
    model = DAC(**PARAMS)
    model.load_state_dict(torch.load(info["path"], map_location="cpu", weights_only=True))
    if (model.sample_rate, model.n_codebooks, model.codebook_size, model.hop_length) != (RATE,9,1024,512):
        raise ValueError("Unexpected DAC configuration")
    if decoder_only:
        del model.encoder
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode(model, x):
    if x.ndim != 3 or x.size(1) != 1:
        raise ValueError("Expected mono [B,1,S]")
    rms = torch.sqrt((x*x).mean((1,2)) + 1e-12)
    db = 20.0 * torch.log10(rms.clamp_min(1e-12))
    gain = torch.pow(x.new_tensor(10.), (-16.0-db)[:,None,None]/20.)
    codes = model.encode(F.pad(x*gain, (0, -x.size(-1) % 512)))[0]
    if codes.shape != (len(x),9,(x.size(-1)+511)//512):
        raise ValueError(f"Unexpected DAC output {codes.shape}")
    return codes


@torch.inference_mode()
def decode(model, codes, samples=SAMPLES):
    if (codes.shape[1:] != (9,(samples+511)//512) or codes.min()<0 or codes.max()>=1024):
        raise ValueError("Invalid DAC codes")
    latent = model.quantizer.from_codes(codes.long())
    x = model.decoder(latent)[...,:samples]
    if x.shape != (len(codes),1,samples) or not torch.isfinite(x).all():
        raise ValueError("Bad DAC reconstruction")
    return x
