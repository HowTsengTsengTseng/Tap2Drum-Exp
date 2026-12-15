# Tap2Drum with MusicGen Small

This experiment pairs a rhythm extracted from one drum kit with audio tokens and a timbre caption from a target kit playing the same performance. The repository implements E-GMD preprocessing, cache validation, and online sampling. The MusicGen fine-tuning loop is still pending.

## Repository layout

| Path | Purpose |
| --- | --- |
| `configs/` | Store the 16 selected kits, audition references, and selection rationale in `egmd_kits.csv`. |
| `data/e-gmd-v1.0.0/` | Extract the original [E-GMD dataset](https://magenta.withgoogle.com/datasets/e-gmd) here. The scripts read the files in place. |
| `data/processed/` | Keep generated plans, features, and reports separate from the source data. |
| `scripts/` | Run the preprocessing stages through `preprocess_egmd.py` and the independent CPU worker pool through `extract_egmd_nmf.py`. |
| `tap2drum/` | Reusable implementation. `common.py` handles audio and storage, `plan.py` builds pairs, `rhythm.py` computes NMF, `models.py` runs frozen models, and `validate.py` checks outputs. |
| `test/` | Synthetic unit and integration tests plus an opt-in test for the real dataset. |
| `train/` | Reserved for the fine-tuning loop and training entry points. |
| `dataset.py` | Sample aligned features from validated caches and compute codebook delay indices. |
| `utils.py` | Empty placeholder for future shared utilities. |
| `pyproject.toml` | Python requirements, CPU dependencies, and the optional GPU dependency group. |

## How genres and examples are selected

**The sampler chooses a performance first. Genre comes from the target recording's metadata.** There is no genre allowlist, quota, or class balancing. The 16 manually selected labels are drum kits.

The planner takes the part of `style` before the first slash, trims and collapses whitespace, and preserves case. For example, `funk/groove` becomes `funk`, while `jazz` stays `jazz`. If the primary field is empty, the row gets `missing_genre=True` and the caption omits genre. Qwen describes the sound of the kit only.

The default plan keeps all pairable training targets from the selected kits. Each call to `TrainingCache.sample()` draws the following independently where applicable.

1. Choose a training performance uniformly, then one of its eligible target recordings uniformly.
2. With probability 0.8, choose a different valid source kit uniformly. Otherwise, use the target itself.
3. Choose one of the target kit's three approved descriptions uniformly, then draw a caption template.

| Template | Probability | Example using illustrative metadata |
| --- | ---: | --- |
| Full | 50% | Solo funk drums, Studio kit. A dry kick sits under bright hats. |
| Genre and description | 30% | Solo funk drums. A dry kick sits under bright hats. |
| Description only | 20% | Solo drums. A dry kick sits under bright hats. |

For a target with a genre label, 80% of training captions include it. This probability is independent of the 80% cross-kit rate. If all renderings of a performance share a genre, its genre's expected sampling share equals its share of eligible performances. A performance with more eligible kits gets no extra weight.

Validation and test use the official splits and separate seeded draws. Each split gets up to 256 distinct targets with one cross-kit source each. Selection prioritizes unused performance/start windows, then less frequent performances, then less frequent target kits. Up to 64 validation pairs are flagged for generation. Held-out pairs always use the canonical full target caption.

## Run preprocessing

### 1. Install dependencies and inspect the dataset

Run the commands from the repository root. Use Python 3.11 and a CUDA-capable PyTorch setup for the model stages. For CPU-only planning and NMF, omit `--extra gpu`.

```bash
uv sync --python 3.11 --extra gpu
source .venv/bin/activate
python scripts/preprocess_egmd.py inventory
```

The scripts do not download E-GMD. The planner prefers `e-gmd-v1.0.0.csv` and otherwise searches for one CSV with the following columns.

```csv
id,drummer,session,style,split,kit_name,midi_filename,audio_filename
```

Use `--metadata /path/to/file.csv` for both inventory and plan if the match is ambiguous. WAV and MIDI paths are relative to the dataset root. The planner groups performances by drummer, session, and shared ID. When IDs are unique to each recording, it uses the leading performance number in the MIDI filename. It rejects duplicate WAVs, duplicate performance/kit combinations, and split leakage. MIDI onset samples, pitches, and velocities must match the majority version for the performance.

Both scripts accept `--data-root`, `--output-root`, `--seed` (default 42), and `--resume`. Defaults resolve from the repository root. Explicit relative paths resolve from the current working directory. Keep these options consistent across stages.

### 2. Choose kits and freeze the plan

Open `data/processed/egmd_peak10_v1/reports/kits.csv`. Listen to the shared training performances listed in `audition_wavs`. Choose exactly 16 distinct kits with complete metadata coverage, spanning acoustic and electronic sounds, room ambience, brightness, and decay.

Save the selected rows as `configs/egmd_kits.csv`. Preserve the header and exact kit names. Each row needs a nonempty `rationale` and three distinct training performance IDs separated by `|` in `reference_ids`. Supply missing audition IDs manually. The caption stage selects its own references after eligibility checks.

```bash
python scripts/preprocess_egmd.py plan --kits configs/egmd_kits.csv --resume
```

The planner averages channels, resamples to 32 kHz using soxr HQ, and scans all 320,000-sample windows using float64 sums of squared samples. It keeps the earliest maximum. Short, silent, or invalid recordings cannot become targets. The winning interval must contain at least three positive-velocity MIDI note-ons, including the start and excluding the end.

**For A → B, both crops start at B's maximum-energy window.** A must cover the whole interval and contain audible signal there. Every retained target needs at least one valid cross-kit source. The planner stores sample indices and leaves recordings unshifted.

Inspect `reports/counts.txt`, `reports/counts.json`, and `reports/alignment.json` before feature extraction. The alignment check compares 1 ms RMS rises within 100 ms of training MIDI onsets. A median offset above 20 ms in either direction excludes the kit and blocks a full plan. Investigate the recordings or select another kit. Use training data only to investigate offsets.

To inspect the actual training genre distribution after planning, run this from the project root. The last column accounts for both stages of target sampling, even if a performance has inconsistent labels across kits.

```python
from collections import Counter
from pathlib import Path
from tap2drum.common import table

root = Path("data/processed/egmd_peak10_v1")
rows = [r for r in table(root, "targets") if r["split"] == "train"]
sizes = Counter(r["performance"] for r in rows)
counts, shares = Counter(), Counter()
for row in rows:
    genre = row["genre"] or "(missing)"
    counts[genre] += 1
    shares[genre] += 1 / (len(sizes) * sizes[row["performance"]])

print("Genre | Target WAVs | Expected share of training draws")
for genre, share in shares.most_common():
    print(f"{genre} | {counts[genre]} | {share:.2%}")
```

### 3. Extract rhythm features on CPU

```bash
python scripts/extract_egmd_nmf.py --workers 8 --benchmark 100 --resume
python scripts/extract_egmd_nmf.py --workers 8 --resume
```

The benchmark saves up to 100 pending results. Check `reports/benchmark.json` for throughput and estimated remaining time. The full run reuses verified results. Each shard index records convergence warnings, iteration counts, and reconstruction errors.

If time is limited, run plan with `--train-rounds 1 --output-root data/reduced` to retain one seeded target per training performance and its complete set of sources. Use that separate output root for all later stages.

Once the plan is frozen, NMF can run alongside the GPU stages. Run GPU stages sequentially. Avoid concurrent writers for the same stage and wait for all extraction jobs to finish before validation.

### 4. Generate and review kit descriptions

```bash
python scripts/preprocess_egmd.py captions --device cuda --resume
python scripts/preprocess_egmd.py codec --device cuda --batch-size 8 --resume
```

The first model run resolves a Hugging Face commit and stores it in `config.yaml`. To pin a revision explicitly, use `--revision` with a full 40-character commit SHA. Use the same MusicGen revision for codec and text.

Qwen2-Audio-7B-Instruct processes three training clips per kit. It favors shared performances with kick, snare, and hi-hat activity. Review the raw answers in `captions/raw.jsonl` and edit `captions/reviewed.json` for each kit.

1. Match each reference ID to `target` in `manifests/targets.parquet`. Listen to ten seconds from `start` at 32 kHz after downmixing and resampling.
2. Keep attributes supported by at least two clips. List their target IDs in `supported_by`.
3. Enter three distinct, equivalent English descriptions in `phrases`. Use plain ASCII, omit kit names, and put the canonical phrasing first.
4. Fill in `reviewer` and set `approved` to `true`. Check generic or contradictory answers by ear.

The codec stage can run while review is pending. Listen to the ten decoded training examples in `reports/reconstructions/<fingerprint>/`. The automated checks cover length, finite samples, and non-silence.

### 5. Encode text and validate

```bash
python scripts/preprocess_egmd.py text --device cuda --resume
python scripts/preprocess_egmd.py validate
```

Text extraction requires approved descriptions. If a caption exceeds 64 tokens, inspect `reports/overflow.json`, shorten and review the description, then rerun text. The frozen T5 encoder keeps token-level states. Empty diagnostic prompts retain the tokenizer's EOS token.

## Generated files

All paths below are relative to `data/processed/egmd_peak10_v1/` unless you override the output root.

| Path | Contents |
| --- | --- |
| `config.yaml` | Resolved plan settings, software versions, model revisions, and fingerprints. |
| `.scan/` | Per-performance scan results for resuming the plan. |
| `manifests/` | Parquet tables for recordings, targets, training sources, NMF jobs, and fixed validation/test pairs. |
| `captions/` | Raw Qwen answers and the human-reviewed kit descriptions. |
| `nmf/` | Rhythm activations keyed by source recording and aligned crop start. |
| `codec/` | Undelayed MusicGen EnCodec tokens for each scheduled target. |
| `text/` | Unique caption strings, token states, and attention masks. |
| `reports/` | Inventory, counts, exclusions, alignment checks, timings, failures, reconstructions, and validation results. |
| `READY.json` or `SMOKE.json` | Validation result for a normal or smoke plan, respectively. Check `train_rounds` to identify a reduced training plan. |

Feature arrays use checksummed NumPy shards with JSON indexes. After input, code, or dependency changes, rerun plan with `--resume` and repeat the relevant stages. After editing reviewed captions, rerun text and validate.

## Load a training example

```python
from dataset import TrainingCache, delay_indices

cache = TrainingCache("data/processed/egmd_peak10_v1", seed=42)
sample = cache.sample()
indices, valid = delay_indices(sample["codes"].shape[-1])
print(sample["caption"])
print(sample["h"].shape, sample["codes"].shape, sample["states"].shape)
print(cache.stats)
```

Use a distinct seed for each worker. The sampler tracks template, caption, and target counts. It reads cached features without decoding waveforms or fitting NMF.

| Feature | Shape | Representation |
| --- | --- | --- |
| Rhythm H | `[3, 500]` | float32, ordered by spectral centroid |
| Target codes | `[4, 500]` | int16 on disk, int64 when loaded |
| T5 states | `[L, 768]` | float32, padded to 64 on disk and trimmed at load time |
| Attention mask | `[L]` | Valid text tokens |

For codebook k at prediction position s, the frame index is `t = s - k`. A ten-second example has 503 prediction positions and 2,000 valid labels. The trainer must handle BOS, masking, text projection, and rhythm injection. For six-second AVP clips, use `tap2drum.rhythm.rhythm(x, seconds=6)` for 300 frames and 303 prediction positions.

## Tests

```bash
python -m unittest discover -v
EGMD_REAL=./data/e-gmd-v1.0.0 python -m unittest test.test_pipeline.Pipeline.test_real
```

The default tests use synthetic WAV/MIDI fixtures and mocked model outputs. If PyArrow is unavailable, the integration test substitutes temporary JSON tables. Production commands require PyArrow. The opt-in real-data test needs the selected kit CSV and runs inventory, planning, and up to 100 NMF jobs in a temporary directory.

For a persistent end-to-end smoke run, use a separate output root. The smoke plan samples up to 12 training, two validation, and two test performances. If too few eligible clips remain, choose another seed and use it consistently across stages.

```bash
out=data/processed/egmd_smoke
python scripts/preprocess_egmd.py plan --smoke --output-root "$out" --resume
python scripts/extract_egmd_nmf.py --output-root "$out" --benchmark 100 --resume
python scripts/extract_egmd_nmf.py --output-root "$out" --resume
python scripts/preprocess_egmd.py captions --output-root "$out" --resume
python scripts/preprocess_egmd.py codec --output-root "$out" --resume
# Review and approve the descriptions under "$out/captions/" before continuing.
python scripts/preprocess_egmd.py text --output-root "$out" --resume
python scripts/preprocess_egmd.py validate --output-root "$out"
```
