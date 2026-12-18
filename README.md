# Tap2Drum with Scaled TRIA

The MusicGen fine-tuning plan has been replaced by a randomly initialized bidirectional masked Transformer. The default model has 104,401,408 trainable parameters. Only the offline DAC and standalone T5 encoders use pretrained weights. Generation uses the matching frozen DAC quantizer and decoder.

```mermaid
flowchart TD
  A[Source A at target crop] --> H[32 kHz 80-bin Mel KL-NMF H]
  H --> C[Time alignment and CNN]
  B[Target B at 44.1 kHz] --> D[Frozen DAC]
  D --> M[Masked hierarchy during training]
  M --> G[14 bidirectional Transformer blocks]
  C -->|Masked positions| G
  T[Target caption] --> E[Frozen T5-base]
  E -->|Projection and cross-attention| G
  G --> O[Selected DAC head]
  O -->|Nine completed levels| W[DAC quantizer and decoder]
```

Training samples one codebook per example. Coarser codes are visible, the current level uses full, random or contiguous masking (35%, 45%, 20%), and finer levels are excluded. Loss is FP32 masked cross-entropy averaged per example. Only H enters the rhythm CNN. The model drops that branch for 10% of training examples. Generation starts with empty codes and confirms high-confidence samples over 56 passes, eight per level for levels 0–4 and four for levels 5–8. No target tokens are needed for generation.

## One-command run from raw E-GMD

Use Bash, uv, an NVIDIA GPU with BF16 support and internet access for dependencies and weights. Run from the repository root. The optional argument points to the extracted directory containing the metadata CSV, MIDI files and WAVs.

```bash
bash scripts/run_all.sh /path/to/e-gmd-v1.0.0
```

With no argument the default is `data/e-gmd-v1.0.0`. The launcher syncs the GPU environment, verifies or downloads TRIA DAC, builds the inventory and plan, overlaps CPU NMF with sequential Qwen, DAC and T5 stages, validates the cache, then starts training. Linux logs go to `data/processed/egmd_peak10_v1/pipeline.log`. Set `HF_HOME` to a large disk if needed. Hugging Face credentials can be supplied via `HF_TOKEN` or the project's `.env`.

**Automatic selection changes the review procedure.** An existing `configs/egmd_kits.csv` takes priority. Otherwise the launcher chooses 16 complete kits by spectral diversity across three common training references and saves `auto_kits.csv` under the processed root. It retains cleaned captions that fit all applicable T5 templates, prefers an existing approved standard and otherwise uses the first eligible description per kit. Automatic choices are recorded in `reports/review.json` and do not set human approval flags. Empty pools stop the run. Use `MANUAL=1` for the original listening and caption review steps, which pause for input. Keep different experiments in separate `PROCESSED_ROOT` and `RUN_DIR` directories.

Run the same command again after interruption. Completed preprocessing with `READY.json` is checked and reused. Otherwise the stages resume from individual caches. Training resumes from the latest step checkpoint. `pipeline.yaml` under the processed root records the resolved paths. For standalone validation pass that file to `--config`. The launcher allows 48 training hours per invocation by default, subject to the trainer's cumulative budget. On quota-limited machines set `SESSION_HOURS` to remaining training time after allowing for preprocessing. Rerun after quota reset. Use `ADTOF_PATH` for a local ONNX transcriber or the default CE selection mode applies.

```bash
WORKERS=8 DAC_BATCH=4 MICRO_BATCH=12 SESSION_HOURS=20 bash scripts/run_all.sh
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `configs/` | Store the 16 selected kits, audition references, and selection rationale in `egmd_kits.csv`. |
| `data/e-gmd-v1.0.0/` | Extract the original [E-GMD dataset](https://magenta.withgoogle.com/datasets/e-gmd) here. The scripts read the files in place. |
| `data/processed/` | Keep generated plans, features, and reports separate from the source data. |
| `scripts/` | Run the preprocessing stages through `preprocess_egmd.py` and the independent CPU worker pool through `extract_egmd_nmf.py`. |
| `tap2drum/` | Reusable implementation. `common.py` handles audio and storage, `plan.py` builds pairs, `rhythm.py` computes NMF, `models.py` runs frozen models, and `validate.py` checks outputs. |
| `test/` | Synthetic unit and integration tests plus an opt-in test for the real dataset. |
| `train/` | Model, data loader, training, generation, metrics, checkpointing and validation. |
| `dataset.py` | Sample aligned features from validated caches. |
| `utils.py` | Empty placeholder for future shared utilities. |
| `pyproject.toml` | Python requirements, CPU dependencies, and the optional GPU dependency group. |

## How genres and examples are selected

**The sampler chooses a performance first. Genre comes from the target recording's metadata.** There is no genre allowlist, quota, or class balancing. The 16 manually selected labels are drum kits.

The planner takes the part of `style` before the first slash, trims and collapses whitespace, and preserves case. For example, `funk/groove` becomes `funk`, while `jazz` stays `jazz`. If the primary field is empty, the row gets `missing_genre=True` and the caption omits genre. Qwen describes the sound of the kit only.

The default plan keeps all pairable training targets from the selected kits. Each call to `TrainingCache.sample()` draws the following independently where applicable.

1. Choose a training performance uniformly, then one of its eligible target recordings uniformly.
2. With probability 0.8, choose a different valid source kit uniformly. Otherwise, use the target itself.
3. Draw one description uniformly from the target kit's shared pool, then sample a template independently.

| Template ID | Probability | Example |
| --- | ---: | --- |
| genre_kit_timbre | 30% | Solo funk drums on the Studio kit. A deep kick and bright hi-hats. |
| kit_timbre | 20% | Solo drums on the Studio kit. A deep kick and bright hi-hats. |
| genre_timbre | 20% | Solo funk drums. A deep kick and bright hi-hats. |
| timbre_only | 30% | A deep kick and bright hi-hats. |

Both genre (when available) and kit name appear in 50% of samples. If genre is missing, two templates can share a text ID. Keep both template probabilities. The sampler first selects a performance uniformly, then a target uniformly within that performance.

Validation and test use the official splits and separate seeded draws. Each split gets up to 256 distinct targets with one cross-kit source each. Selection prioritizes unused performance/start windows, then less frequent performances, then less frequent target kits. Training builds a separate kit-balanced generation subset of 32 pairs from the validation manifest. Every held-out pair uses the same reviewed timbre-only description for its target kit. No held-out audio is analyzed for captions.

## Run preprocessing

### DAC checkpoint

Use the plain state dictionary from [TRIA](https://github.com/interactiveaudiolab/tria) at `pretrained/tokenizer/dac/dac_44.1kHz_7.7kbps.pt` inside the TRIA repository. The SHA-256 must be `9ffa16e9cd52d67dadef026823403481930942f3fead32f44b75c4b60627246a`. This repository includes the compatible tokenizer network under `tap2drum/tria_dac/` with the TRIA and Descript licenses. Weights are external. Set `DAC_CHECKPOINT` to the file, use `codec --dac-checkpoint PATH`, or place it in this project's `pretrained/` directory. Local discovery also checks sibling `NMF_tests/{tria,tria_nmf_test}` repositories. On another machine set `codec.checkpoint_path` in the training YAML if the original path is unavailable.

The target crop begins at the nearest original sample to the planned 32 kHz start time. Read B directly, fold to mono, resample to 44,100 Hz, normalize to −16 dB RMS as in TRIA and zero-pad on the right to a multiple of 512. The original unpadded implementation drops the last partial frame. Padding gives 862 frames for 10 s and 517 for 6 s. Trim decoded output to 441,000 or 264,600 samples. DAC frame centers use (512t + 255.5) / 44100 seconds from the strided convolution geometry. The centered STFT uses 640t / 32000. Interpolate H by these timestamps with endpoint clamping.

### 1. Install dependencies and inspect the dataset

Run the commands from the repository root. Use Python 3.11 and a CUDA-capable PyTorch setup for the model stages. For CPU-only planning and NMF, omit `--extra gpu`.

```bash
uv sync --python 3.11 --extra gpu
source .venv/bin/activate
python scripts/preprocess_egmd.py inventory
```

If the dataset and selected kit CSV already exist, skip inventory and audition. Use the existing CSV unchanged. For a fresh setup, place the WAVs, MIDI files and metadata in `data/e-gmd-v1.0.0/`. The scripts do not download E-GMD. The planner prefers `e-gmd-v1.0.0.csv` and otherwise searches for one CSV with the following columns.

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

Run the following in a second terminal with the same environment while NMF runs, after planning finishes.

```bash
uv run --extra gpu python scripts/preprocess_egmd.py captions --device cuda --resume
```

KL-NMF uses scikit-learn with three components, `init=nndsvda`, `solver=mu`, `beta_loss=kullback-leibler`, 500 iterations, tolerance 0.0001 and random state 42. The centered Hann STFT uses 2048 samples, hop 640 and zero padding. Drop the endpoint frame and project the STFT magnitude (power 1.0) through 80 area-normalized Slaney Mel filters spanning 0–16 kHz. Divide by the global maximum of the Mel magnitude plus 1e-8. KL-NMF operates on [80, 500] for 10 s or [80, 300] for 6 s, without log compression. Compensate W column sums in H, sort by ascending spectral centroid using Mel filter centers in Hz (empty last), divide H by its global 99th percentile with a maximum fallback, clip to [0,2] and apply log1p(10x). A silent waveform returns zeros in the shared helper. Planning excludes silent crops.

After switching from linear bins to Mel, rerun plan with `--resume`, extract NMF and validate. The launcher checks the NMF fingerprint before reusing READY.json. Compatible DAC, caption and T5 caches can be reused. Use a fresh RUN_DIR for a new training experiment.

The benchmark saves up to 100 pending results. Check `reports/benchmark.json` for throughput and estimated remaining time. The full run reuses verified results. See `reports/nmf_benchmark.json` and `reports/nmf_diagnostics.json` for actual job counts, throughput, remaining seconds, failures and warnings. Per-clip times include a share of WAV decoding. A convergence warning alone retains a valid result. Each shard index records convergence warnings, iteration counts, and reconstruction errors.

If time is limited, run plan with `--train-rounds 1 --output-root data/reduced` to retain one seeded target per training performance and its complete set of sources. Use that separate output root for all later stages.

Once the plan is frozen, NMF can run alongside the GPU stages. Run GPU stages sequentially. Avoid concurrent writers for the same stage and wait for all extraction jobs to finish before validation.

### 4. Generate and review captions

Set `HF_TOKEN` in the environment or a local `.env` if needed. The first online run resolves model and processor commits. For offline runs, cache the weights first, set `HF_HUB_OFFLINE=1`, and use a pinned config or pass `--revision` with the full commit SHA for each model. Model stages share a writer lock. Run them sequentially.

```bash
uv run --extra gpu python scripts/preprocess_egmd.py captions --device cuda --resume
uv run --extra gpu python scripts/preprocess_egmd.py codec --device cuda --resume
```

If captions already ran alongside NMF, go directly to review. To stop early, use `--through references`, `--through annotate`, `--through review` or `--through candidates` (default). Reference selection works on CPU without model access. The codec command can be skipped when compatible tokens and reconstruction examples are already present.

#### Reference selection and description pools

The caption stage uses the existing maximum-energy ten-second training crops. The planner records whether each crop contains kick (35, 36), snare (37, 38, 40) and hi-hat (42, 44, 46) MIDI notes. With seed 42 the script shuffles distinct performances for each kit in stable input order. It takes up to 32, preferring complete sets and filling any remaining slots from other eligible performances. See `reports/references.json` for shortages. The audition IDs in the kit CSV serve a separate purpose.

Qwen2-Audio-7B-Instruct receives only the target crop and the prompt in `tap2drum/captions.py`. It returns a single English sentence using greedy decoding with at most 160 new tokens. Each inference is reserved in `captions/raw.jsonl` before generation. Keep this ledger across runs. The budget is 512 primary calls and 128 retries, 640 total per output root. Interrupted calls count. Rejected or duplicate sentences can trigger retries on other eligible performances. Completed calls are reused.

Cleaning normalizes whitespace, quoting and terminal punctuation. The filter rejects generic, malformed, repetitive and unrelated responses and common rhythm, genre and brand claims. It allows partial descriptions. Duplicate detection compares cleaned sentences case-insensitively within each kit. Every training target of a kit shares its entire pool, even when a specific drum is absent from that target. Each pool holds 1–32 descriptions. Each target can access up to 128 combinations.

#### Manual review

1. Inspect `reports/review.json` for pending IDs and empty pools. The script samples four unique accepted sentences per kit, or all if fewer are available. Listen to the clips listed in `captions/review_samples.jsonl`. Paths are relative to the E-GMD root. Start and end are sample indices in the 32 kHz mono recording, with the end excluded.
2. In `captions/reviewed.json`, edit the corresponding reference IDs under `entries`. Set `"approved": true` after listening. Keep `"correction": null` to accept the cleaned sentence, enter a replacement sentence to correct it, or use an empty string to discard it. An empty pool can be repaired by correcting a rejected response after listening. Leave fingerprints unchanged.
3. Set `"standard": true` on one approved sentence per kit to select it for validation and test. By default the first approved, usable sentence in reference order becomes the standard. Empty pools, missing standards and pending required reviews block finalization.
4. Import the edits without model inference and check the review report again.

```bash
uv run --extra gpu python scripts/preprocess_egmd.py captions --review-only --resume
```

Inspect ten codec reconstructions under `reports/reconstructions/<fingerprint>/`. Compatible existing codec shards are reusable. Validation still checks codec coverage.

### 5. Encode text and validate

```bash
uv run --extra gpu python scripts/preprocess_egmd.py text --device cuda --batch-size 8 --dtype float32 --resume
uv run --extra gpu python scripts/preprocess_egmd.py validate
```

The frozen `google-t5/t5-base` encoder embeds globally deduplicated strings, including the 16 standard descriptions used for held-out pairs. Token states retain their attention masks. Batches are sorted by length and padded to the longest sequence in each batch. Use `--dtype float16` for smaller shards. Captions over 64 tokens are reported in `reports/overflow.json` and block extraction until corrected. There is no silent truncation.

### Cache migration and reports

For an existing reviewed kit-pool plan, keep the original seed, roots, kit CSV and any reduced-plan options. The following migration reuses compatible scans, crops, pairs, KL-NMF shards, reviewed strings and caption pools. It skips Qwen inference. EnCodec caches are incompatible. The old T5 cache lacks input token IDs for equivalence checks, so v2 regenerates token states and stores IDs with masks. The checkpoint, implementation digest and audio settings are recorded under `codec/metadata.json`. Old shards can stay on disk.

```bash
uv sync --python 3.11 --extra gpu
source .venv/bin/activate
export DAC_CHECKPOINT=/path/to/dac_44.1kHz_7.7kbps.pt
python scripts/preprocess_egmd.py plan --resume
python scripts/extract_egmd_nmf.py --resume
python scripts/preprocess_egmd.py codec --resume
python scripts/preprocess_egmd.py text --resume
python scripts/preprocess_egmd.py validate
```

If the review signature or candidate mapping has changed, run `python scripts/preprocess_egmd.py captions --review-only --resume` before text extraction. For a fresh dataset follow the full steps above.

Under `captions/`, inspect `references.jsonl`, `raw.jsonl`, `cleaned.jsonl`, `review_samples.jsonl`, `reviewed.json`, `kit_caption_pool.json`, `provenance.json`, `standard_descriptions.json` and `candidates.json`. The last file contains one mapping per (target kit, genre). Each training manifest row points to its mapping by `caption_group`. Within the mapping, the text ID offset is four times the zero-based pool index plus the template index in the table above. Held-out rows store a single fixed timbre-only ID.

`reports/caption_diversity.json` reports calls, rejections, duplicates, review corrections, pool sizes and candidate counts per kit. Duplicate rate is one minus the unique valid fraction before manual edits. Expected reuse is training targets divided by final pool size for one pass over the manifest. For example, 819 targets and 32 sentences yield about 25.6 uses per sentence. Empty pools are reported separately. Lexical uniqueness does not guarantee distinct meanings. The text stage adds the number of reachable T5 embeddings and cache bytes. Check `reports/preprocessing_validation.json` after validation.

## Generated files

All paths below are relative to `data/processed/egmd_peak10_v1/` unless you override the output root.

| Path | Contents |
| --- | --- |
| `config.yaml` | Resolved plan settings, software versions, model revisions, and fingerprints. |
| `.scan/` | Per-performance scan results for resuming the plan. |
| `manifests/` | Parquet tables for recordings, targets, training sources, NMF jobs, and fixed validation/test pairs. |
| `captions/` | Raw Qwen answers and the human-reviewed kit descriptions. |
| `nmf/` | Rhythm activations keyed by source recording and aligned crop start. |
| `codec/` | Nine discrete DAC codebooks for each scheduled target. |
| `text/` | Unique caption strings, token states, and attention masks. |
| `reports/` | Inventory, counts, exclusions, alignment checks, timings, failures, reconstructions, and validation results. |
| `READY.json` or `SMOKE.json` | Validation result for a normal or smoke plan, respectively. Check `train_rounds` to identify a reduced training plan. |

Feature arrays use checksummed NumPy shards with JSON indexes. After input, code, or dependency changes, rerun plan with `--resume` and repeat the relevant stages. After edits, rerun captions with `--review-only --resume`, then text and validate.

## Load a training example

```python
from dataset import TrainingCache

cache = TrainingCache("data/processed/egmd_peak10_v1", seed=42)
sample = cache.sample()
print(sample["caption"])
print(sample["h"].shape, sample["codes"].shape, sample["states"].shape)
print(cache.stats)
```

Use a distinct seed for each worker. The sampler tracks template, caption, and target counts. It reads cached features without decoding waveforms or fitting NMF.

| Feature | Shape | Representation |
| --- | --- | --- |
| Rhythm H | `[3, 500]` | float32, ordered by spectral centroid |
| Target codes | `[9, 862]` | int16 on disk, int64 when loaded |
| T5 states | `[L, 768]` | float32 or float16, batch padding trimmed at load time |
| Attention mask | `[L]` | Valid text tokens |
| Audio validity | `[862]` | Boolean, one per valid DAC frame |

## Training and validation

Run from the repository root. Edit `configs/scaled_tria.yaml` to set paths and validation options **before** starting a run. Use the GPU extra for ADTOF and preprocessing. The synthetic command runs on CPU with a reduced model and needs no dataset or pretrained weights.

```bash
uv run --extra gpu python -m train.train --inspect-model
uv run --extra gpu python -m train.train --smoke-test synthetic
uv run --extra gpu python -m train.train --check-data
uv run --extra gpu python -m train.train --smoke-test real
uv run --extra gpu python -m train.train --config configs/scaled_tria.yaml --session-hours 23.5
# Continue in the next allocation, or replace latest with a trusted step checkpoint.
uv run --extra gpu python -m train.train --resume latest --session-hours 23.5
uv run --extra gpu python -m train.validation --config configs/scaled_tria.yaml --checkpoint outputs/scaled_tria_nmf_k3_kl/best/model.pt
```

Use `--processed-root data/processed/egmd_smoke` with the real smoke command for a separate SMOKE plan. It tests two effective batches, all heads, fixed CE and one full generation. Smoke outputs are isolated under `smoke/`. Production requires READY. Standalone validation supports `--ce-only`. Only load trusted checkpoints because full resume state includes Python and NumPy objects.

### Validation policy

The experiment stores immutable validation pairs, masks, codebooks, timbre-only IDs and seeds in `validation_pairs.json`. Every 2,000 updates it measures mixed-mask CE and first-codebook full-mask CE on up to 256 E-GMD validation pairs. Generation uses two examples per kit every 10,000 updates and at the final step. Test and AVP do not participate.

To enable F1 selection, set `validation.transcriber` to a local `adtof_frame_rnn.onnx` from `thebluescreen/adtof-drums-onnx`. The CPU ONNX adapter follows the prior TRIA evaluation with mono 44.1 kHz audio, 10 ms frames and kick/snare/hi-hat thresholds of 0.22/0.24/0.22. It records the file digest, settings and a real-recording check on one validation clip per kit. The configurable reliability floor defaults to 0.30 F1 for **each** class. This is a project heuristic. Missing configuration or a failed score check selects mixed CE before optimization. An invalid configured path raises an error.

For F1, match MIDI note-ons within the crop to predictions one-to-one within ±30 ms per clip and class. Kick uses pitches 35/36, snare 37/38/40 and hi-hat 42/44/46. Sum counts across clips first, use zero for undefined ratios, then average the three F1 scores. Only complete generations qualify. Ties in either selection mode favor lower full-mask CE and then the earlier step. Generation still runs and saves WAV files in CE mode.

### Runtime and recovery

- Use BF16 on CUDA, AdamW and 48 examples per optimizer step. Measure memory in real smoke first. For OOM, try `--micro-batch 8` or `--micro-batch 6` instead of 12, or enable `training.gradient_checkpointing`. Accumulation adjusts to 6 or 8. Keep the resolved settings consistent when resuming.
- The 48-hour training allocation reserves 40 hours for optimization, five for validation and three for overhead. Update 500 locks the schedule using updates 101–500 and the elapsed optimization time. It selects 150k, 120k, 100k or a lower multiple of 1,000. Warm-up lasts 5,000 updates, followed by cosine decay. A four-clip generation benchmark and timed CE pass choose 32 clips every 10k, 16 every 10k or 16 every 20k. If none fit, inspect the budget diagnostic before continuing.
- Adjust `--session-hours` to remaining workstation quota. The trainer tracks elapsed wall time across sessions and allows two minutes for shutdown. SIGINT/SIGTERM request a boundary save. External hard kills and unexpectedly slow I/O can lose progress since the last checkpoint. Each sample depends on its global index and seed, so worker prefetch does not change the resumed sequence.
- `outputs/scaled_tria_nmf_k3_kl/` contains config, calibration and protocol JSON, training and validation JSONL, generated WAVs in `samples/`, two latest atomic step checkpoints and `best/model.pt` with metrics. Use a new output directory for changed validation inputs. For missing shards rerun the affected extraction with `--resume`, then validate before training.

## Tests

```bash
uv run pytest -q
# Set DAC_CHECKPOINT for the optional real codec test.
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
python scripts/preprocess_egmd.py captions --review-only --output-root "$out" --resume
python scripts/preprocess_egmd.py text --output-root "$out" --resume
python scripts/preprocess_egmd.py validate --output-root "$out"
```
