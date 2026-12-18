#!/usr/bin/env bash
# Usage: bash scripts/run_all.sh [E-GMD directory]
set -Eeuo pipefail
if [[ ${1:-} == --help || ${1:-} == -h || $# -gt 1 ]]; then
    echo "Usage: bash scripts/run_all.sh [E-GMD directory]"
    echo "Options via environment: WORKERS, DEVICE, MICRO_BATCH, SESSION_HOURS, DAC_CHECKPOINT, ADTOF_PATH, PROCESSED_ROOT, RUN_DIR, MANUAL"
    if [[ $# -gt 1 ]]; then exit 2; fi
    exit 0
fi
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
data=$(cd "${1:-$project/data/e-gmd-v1.0.0}" && pwd)
cd "$project"
root=${PROCESSED_ROOT:-data/processed/egmd_peak10_v1}
cfg="$root/pipeline.yaml"
manual=${MANUAL:-0}
[[ $manual == 0 || $manual == 1 ]] || { echo 'MANUAL must be 0 or 1' >&2; exit 2; }
[[ -n $(find "$data" -iname '*.csv' -print -quit) ]] || { echo "Missing E-GMD CSV in $data" >&2; exit 1; }
command -v uv >/dev/null || { echo 'Install uv before running this script.' >&2; exit 1; }
export PYTHONUNBUFFERED=1
mkdir -p "$root"
if [[ $OSTYPE == linux* ]]; then
    exec > >(tee -a "$root/pipeline.log") 2>&1
fi
stage=setup
trap 'echo "Failed during $stage (line $LINENO)." >&2' ERR
echo "=== $(date) | $data ==="
uv sync --python 3.11 --extra gpu
py="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
settings=$("$py" -m scripts.pipeline_setup setup "$data" "$root")
{
    IFS= read -r dac
    IFS= read -r run
    IFS= read -r device
} <<< "$settings"
common=(--data-root "$data" --output-root "$root" --resume)
train=(--config "$cfg")
if [[ -n ${MICRO_BATCH:-} ]]; then train+=(--micro-batch "$MICRO_BATCH"); fi
preprocess() {
    stage=$1
    echo "=== $stage ==="
    "$py" scripts/preprocess_egmd.py "$@" "${common[@]}"
}
if [[ $manual == 1 && -f "$root/READY.json" && -f "$root/reports/review.json" ]] &&
   grep -Eq '"mode":[[:space:]]*"automatic"' "$root/reports/review.json"; then
    echo 'Automatic cache found. Use separate PROCESSED_ROOT and RUN_DIR for manual mode.' >&2
    exit 2
fi
if [[ ! -f "$root/READY.json" ]] || ! "$py" -c '
import sys, json
from tap2drum.common import nmf_revision
with open(sys.argv[1]) as f:
    sys.exit(json.load(f)["fingerprints"]["nmf"] != nmf_revision())
' "$root/READY.json"; then
    preprocess inventory
    kits=configs/egmd_kits.csv
    if [[ ! -f "$kits" ]]; then
        if [[ $manual == 1 ]]; then
            echo "Select 16 kits in $root/reports/kits.csv, save as $kits and rerun." >&2
            exit 2
        fi
        stage=kit-selection
        "$py" -m scripts.pipeline_setup kits "$data" "$root"
        kits="$root/auto_kits.csv"
    fi
    preprocess plan --kits "$kits"
    # CPU feature extraction overlaps the GPU stages. Never validate incomplete shards.
    "$py" scripts/extract_egmd_nmf.py "${common[@]}" --workers "${WORKERS:-8}" &
    nmf=$!
    cleanup_nmf() {
        kill "$nmf" 2>/dev/null || :
        wait "$nmf" 2>/dev/null || :
    }
    trap cleanup_nmf EXIT
    if [[ $manual == 1 ]]; then
        preprocess captions --device "$device"
        if ! "$py" -c 'import sys,yaml; sys.exit("captions" not in yaml.safe_load(open(sys.argv[1]))["fingerprints"])' "$root/config.yaml"; then
            echo "Review $root/captions/reviewed.json and rerun with MANUAL=1." >&2
            exit 2
        fi
    else
        preprocess captions --device "$device" --auto-select
    fi
    preprocess codec --device "$device" --dac-checkpoint "$dac" --batch-size "${DAC_BATCH:-4}"
    preprocess text --device "$device"
    stage=NMF
    wait "$nmf"
    trap - EXIT
    preprocess validate
else
    echo 'Found READY.json. Checking validated data before training.'
fi
stage=cache-check
"$py" -m train.train "${train[@]}" --check-data
if compgen -G "$run/checkpoints/step_*.pt" >/dev/null; then
    train+=(--resume latest)
    echo 'Resuming latest checkpoint.'
fi
stage=training
echo "=== Training | $run ==="
exec "$py" -m train.train "${train[@]}" --session-hours "${SESSION_HOURS:-48}"
