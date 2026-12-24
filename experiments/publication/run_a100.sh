#!/usr/bin/env bash
# Run the A100 experiments of the paper on four A100 GPUs.
# Reuses the scaling, text, VLM and SGLang-overhead workloads written by the H100 run.
# The recovery stage (not run by default) runs Setup 3's MMIRAGE conditions on the A100s.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO_ROOT"
DRY_RUN=0; STAGES="scaling text vlm overhead"
while [[ $# -gt 0 ]]; do case "$1" in
  --dry-run) DRY_RUN=1; shift ;;
  --stages) STAGES="${2//,/ }"; shift 2 ;;  # e.g. --stages text,vlm
  *) echo "usage: bash experiments/publication/run_a100.sh [--dry-run] [--stages scaling,text,vlm,overhead,recovery]" >&2; exit 2 ;;
esac; done
for st in $STAGES; do case "$st" in scaling|text|vlm|overhead|recovery) ;; *) echo "unknown stage: $st" >&2; exit 2 ;; esac; done
want() { [[ " $STAGES " == *" $1 "* ]]; }
echo "A100 stages: $STAGES"
export SETUPTOOLS_USE_DISTUTILS=local TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
DATATROVE_PYTHON="${MMIRAGE_DATATROVE_PYTHON:-$REPO_ROOT/.venv-datatrove/bin/python}"; NEMO_PYTHON="${MMIRAGE_NEMO_CURATOR_PYTHON:-$REPO_ROOT/.venv-nemo_curator/bin/python}"
if [[ -z "${HF_TOKEN:-}" ]]; then if [[ -f "$HOME/keys/hf_key.txt" ]]; then export HF_TOKEN="$(<"$HOME/keys/hf_key.txt")"; else echo "FATAL: HF_TOKEN unavailable." >&2; exit 1; fi; fi
python -c 'import mmirage, sglang, transformers, huggingface_hub, yaml' >/dev/null 2>&1 || { echo "FATAL: main Python imports failed." >&2; exit 1; }
if want scaling || want text || want vlm; then
  [[ -x "$DATATROVE_PYTHON" ]] && "$DATATROVE_PYTHON" -c 'import datatrove, vllm' >/dev/null 2>&1 || { echo "FATAL: DataTrove environment not ready." >&2; exit 1; }
  [[ -x "$NEMO_PYTHON" ]] && "$NEMO_PYTHON" -c 'import nemo_curator, vllm' >/dev/null 2>&1 || { echo "FATAL: NeMo environment not ready." >&2; exit 1; }
fi
GPU_INFO="$(nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader 2>&1)" || { echo "FATAL: nvidia-smi failed." >&2; exit 1; }; echo "$GPU_INFO"
GPU_COUNT="$(printf '%s\n' "$GPU_INFO" | sed '/^[[:space:]]*$/d' | wc -l)"; [[ "$GPU_COUNT" -eq 4 ]] || { echo "FATAL: expected exactly 4 GPUs, found $GPU_COUNT." >&2; exit 1; }
BAD_GPUS="$(printf '%s\n' "$GPU_INFO" | grep -iv 'A100' || true)"; [[ -z "$BAD_GPUS" ]] || { echo "FATAL: not all GPUs are A100:" >&2; echo "$BAD_GPUS" >&2; exit 1; }

SCALING_WORKLOAD="$REPO_ROOT/experiments/scaling/workload"; OVERHEAD_WORKLOAD="$REPO_ROOT/experiments/sglang_overhead/workload"
TEXT_WORKLOAD="$REPO_ROOT/experiments/text_shortening/workload"; VLM_WORKLOAD="$REPO_ROOT/experiments/vlm_enrichment/workload"
# Only the workloads of the selected stages must be present and match the H100 manifest.
NEEDED=("$SCALING_WORKLOAD/model_revisions.json" "$SCALING_WORKLOAD/publication_manifest.json")
{ want scaling || want recovery; } && NEEDED+=("$SCALING_WORKLOAD/workload.jsonl" "$SCALING_WORKLOAD/metadata.json")
want overhead && NEEDED+=("$OVERHEAD_WORKLOAD/prompts.jsonl" "$OVERHEAD_WORKLOAD/warmup_prompts.jsonl" "$OVERHEAD_WORKLOAD/metadata.json")
want text && NEEDED+=("$TEXT_WORKLOAD/workload.jsonl")
want vlm && NEEDED+=("$VLM_WORKLOAD/rows.jsonl")
for f in "${NEEDED[@]}"; do [[ -f "$f" ]] || { echo "FATAL: missing H100-produced artifact: $f" >&2; exit 1; }; done
A100_STAGES="$STAGES" python - <<'PY'
import hashlib,json,os,subprocess
from pathlib import Path
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()
s=Path('experiments/scaling/workload'); o=Path('experiments/sglang_overhead/workload'); t=Path('experiments/text_shortening/workload'); v=Path('experiments/vlm_enrichment/workload'); m=json.loads((s/'publication_manifest.json').read_text()); commit=(subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() or 'no-git')
if commit!=m['git_commit']: raise SystemExit(f"FATAL: code commit differs from H100: A100={commit}, H100={m['git_commit']}")
stages=os.environ['A100_STAGES'].split()
for stage,label,path,key in [('scaling','scaling',s/'workload.jsonl','scaling_workload_sha256'),('overhead','overhead prompts',o/'prompts.jsonl','overhead_prompts_sha256'),('overhead','overhead warmup',o/'warmup_prompts.jsonl','overhead_warmup_sha256'),('text','text',t/'workload.jsonl','text_workload_sha256'),('vlm','vlm rows',v/'rows.jsonl','vlm_rows_sha256')]:
 if stage not in stages and not (stage=='scaling' and 'recovery' in stages): continue
 actual=sha(path); expected=m.get(key)
 if actual!=expected: raise SystemExit(f'FATAL: {label} SHA mismatch: {actual} != {expected}')
 print(f'{label} hash PASS: {actual}')
print('git commit PASS:',commit); print('expected text model revision:',m['models']['Qwen/Qwen3-4B'])
PY

WRAPPER_DIR="$(mktemp -d)"; trap 'rm -rf "$WRAPPER_DIR"' EXIT
make_python_wrapper() { local actual="$1" dest="$2"; cat >"$dest" <<EOF
#!/usr/bin/env bash
export PATH="$(dirname "$actual"):\${PATH:-}"
exec "$actual" "\$@"
EOF
chmod +x "$dest"; }
make_python_wrapper "$DATATROVE_PYTHON" "$WRAPPER_DIR/datatrove-python"; make_python_wrapper "$NEMO_PYTHON" "$WRAPPER_DIR/nemo-python"
export MMIRAGE_DATATROVE_PYTHON="$WRAPPER_DIR/datatrove-python" MMIRAGE_NEMO_CURATOR_PYTHON="$WRAPPER_DIR/nemo-python"
ORCH="$REPO_ROOT/experiments/publication/orchestrate.py"; OVERHEAD_RUN="$REPO_ROOT/experiments/sglang_overhead/scripts/run.py"
if [[ "$DRY_RUN" -eq 1 ]]; then for st in scaling text vlm; do want $st && python "$ORCH" --stage $st --hardware a100 --repetitions 3 --overwrite --dry-run; done; want recovery && python "$ORCH" --stage recovery --hardware a100 --repetitions 3 --overwrite --mmirage-only --dry-run; want overhead && echo "overhead-plan: raw_sglang + mmirage_sglang, 3 reps, GPU0, concurrency64, max_tokens1024"; exit 0; fi
python "$REPO_ROOT/experiments/publication/prefetch_models.py" --models Qwen/Qwen3-4B Qwen/Qwen3-VL-4B-Instruct --expected-json "$SCALING_WORKLOAD/model_revisions.json" --output-json "$SCALING_WORKLOAD/a100_model_prefetch.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
want scaling && [[ "${PUBLICATION_RESUME:-0}" != 1 ]] && rm -rf "$REPO_ROOT/experiments/scaling/results/a100"
want text && [[ "${PUBLICATION_RESUME:-0}" != 1 ]] && rm -rf "$REPO_ROOT/experiments/text_shortening/results_a100"
want vlm && [[ "${PUBLICATION_RESUME:-0}" != 1 ]] && rm -rf "$REPO_ROOT/experiments/vlm_enrichment/results_a100"
want overhead && [[ "${PUBLICATION_RESUME:-0}" != 1 ]] && rm -rf "$REPO_ROOT/experiments/sglang_overhead/results/a100" "$REPO_ROOT/experiments/sglang_overhead/results/a100_n250" "$REPO_ROOT/experiments/sglang_overhead/results/a100_n500"
if want scaling; then python "$ORCH" --stage scaling --hardware a100 --repetitions 3 --overwrite; fi
if want text; then python "$ORCH" --stage text --hardware a100 --repetitions 3 --overwrite; fi
if want vlm; then python "$ORCH" --stage vlm --hardware a100 --repetitions 3 --overwrite; fi
TEXT_MODEL_REV="$(python -c 'import json; print(json.load(open("experiments/scaling/workload/model_revisions.json"))["Qwen/Qwen3-4B"])')"
if want overhead; then
  python "$OVERHEAD_RUN" --workload-dir "$OVERHEAD_WORKLOAD" --output-dir "$REPO_ROOT/experiments/sglang_overhead/results/a100" --frameworks raw_sglang,mmirage_sglang --repetitions 3 --gpu-index 0 --concurrency 64 --max-tokens 1024 --temperature 0.0 --model-revision "$TEXT_MODEL_REV"
  for n in 250 500; do python "$OVERHEAD_RUN" --workload-dir "$REPO_ROOT/experiments/sglang_overhead/workload_n$n" --output-dir "$REPO_ROOT/experiments/sglang_overhead/results/a100_n$n" --frameworks raw_sglang,mmirage_sglang --repetitions 3 --gpu-index 0 --concurrency 64 --max-tokens 1024 --temperature 0.0 --model-revision "$TEXT_MODEL_REV"; done
fi
if want recovery; then
  export MMIRAGE_RECOVERY_ROOT="${MMIRAGE_RECOVERY_ROOT:-/workspace/mmirage-recovery}"
  # Rebuild the recovery input (the first 4,000 scaling rows) under the shared root, and check
  # that the rebuilt scaling workload is the one this node already holds (checked above).
  PREP_DIR="$(mktemp -d)"
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python "$REPO_ROOT/experiments/scaling/scripts/prepare_workload.py" --output-dir "$PREP_DIR" --shared-root "$MMIRAGE_RECOVERY_ROOT"
  cmp -s "$PREP_DIR/workload.jsonl" "$SCALING_WORKLOAD/workload.jsonl" || { echo "FATAL: rebuilt scaling workload differs from the H100 one." >&2; exit 1; }
  rm -rf "$PREP_DIR"
  if [[ "${PUBLICATION_RESUME:-0}" != 1 ]]; then
    rm -rf "$REPO_ROOT/experiments/recovery/results"
    for d in "$MMIRAGE_RECOVERY_ROOT/runs" "$MMIRAGE_RECOVERY_ROOT/results"; do [[ -d "$d" ]] && rm -rf "$d"; done
  fi
  python "$ORCH" --stage recovery --hardware a100 --repetitions 3 --overwrite --mmirage-only
  python "$ORCH" --stage recovery_extract --hardware a100 --repetitions 3
  python - <<'PY'
import os, shutil
from pathlib import Path
repo=Path('.').resolve(); shared=Path(os.environ['MMIRAGE_RECOVERY_ROOT']); dest=repo/'experiments/recovery/results'; dest.mkdir(parents=True,exist_ok=True)
if (shared/'results').exists():
    for src in (shared/'results').iterdir():
        if src.is_file(): shutil.copy2(src,dest/src.name)
for src in (shared/'runs').rglob('*.json'):
    target=dest/'evidence'/src.relative_to(shared); target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,target)
print(f'Persisted recovery JSON evidence under {dest}')
PY
fi
echo "=== A100 publication suite complete ==="
