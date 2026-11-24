#!/usr/bin/env bash
# Final repo (sliuliu/citation-integrity; labels ACCURATE / NOT_ACCURATE / IRRELEVANT). Replaces the
# Slurm .sbatch files with plain loops, so it works without Slurm. Resumable like citeaudit_run.sh.
#
#   bash final_repo_run.sh setup      clone + venv (pinned torch 2.0.1 / transformers 4.26.1, as the repo needs)
#   bash final_repo_run.sh data       get data/ and checkpoints/ (copy from CARC; see RUNBOOK.md)
#   bash final_repo_run.sh multivers  the repo's MultiVerS runs: oracle, top-5/20, PubMedBERT-20 (3 seeds)
#   bash final_repo_run.sh nli        DeBERTa NLI (3 seeds) and the other backbones on the same data
#   bash final_repo_run.sh llm        gpt-oss-20b three-class run on test (needs a 48 GB GPU; optional)
#
# Knobs: CUDA=cu118 (the pin needs a cu117/cu118 wheel), SEEDS="76 1 2", ONLY="roberta bart", WORK=$HOME/citeproject
# CARC=user@discovery.usc.edu:/path/to/project  (where data/ and checkpoints/ already exist)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HOME/citeproject}; CUDA=${CUDA:-cu118}; SEEDS=${SEEDS:-"76 1 2"}
REPO=$WORK/citation-integrity; PY=$REPO/.venv/bin/python
say() { echo; echo "=== $(date +%H:%M) $*"; }

setup() {
  mkdir -p "$WORK" && cd "$WORK"
  [ -d citation-integrity/.git ] || git clone https://github.com/sliuliu/citation-integrity.git
  cd citation-integrity
  git apply --check "$HERE/final_repo_fresh_head.patch" 2>/dev/null && git apply "$HERE/final_repo_fresh_head.patch" && echo "applied --fresh-head patch"
  command -v uv >/dev/null || pip install --user -q uv; export PATH="$HOME/.local/bin:$PATH"
  uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python torch==2.0.1 --index-url https://download.pytorch.org/whl/$CUDA
  uv pip install --python .venv/bin/python "transformers==4.26.1" "pytorch-lightning==1.9.5" "numpy<1.25" \
      pandas scikit-learn tqdm "setuptools<70" sentencepiece "protobuf<4"
  mkdir -p upstream external
  [ -d upstream/Citation-Integrity ] || git clone https://github.com/ScienceNLP-Lab/Citation-Integrity.git upstream/Citation-Integrity
  git -C upstream/Citation-Integrity checkout -q e9823957b
  [ -d upstream/multivers ] || git clone https://github.com/dwadden/multivers.git upstream/multivers
  git -C upstream/multivers checkout -q a6ce033
  [ -d external/team-toolkit ] || git clone https://github.com/liuruida200-liu/CSCI544_Group23_Weeks1_2_Reproduction_Toolkit.git external/team-toolkit
  git -C external/team-toolkit checkout -q 0ee9a36
  $PY -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"
}

data() {
  cd "$REPO" || exit 1
  if [ -n "${CARC:-}" ]; then
    rsync -av --progress "$CARC/data" "$CARC/checkpoints" ./
  fi
  [ -d data/topk/top20 ] && [ -f checkpoints/multivers/healthver-state.ckpt ] \
    && echo "data and checkpoints present" \
    || echo "MISSING data/ or checkpoints/multivers/healthver-state.ckpt: copy them from CARC (set CARC=...) -- see RUNBOOK.md, section 'final repo data'"
}

tsv_rows() { grep -v '^#' "$1"; }

multivers() {
  cd "$REPO" || exit 1; export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=0 OMP_NUM_THREADS=4
  for tsv in carc/experiments.tsv carc/topk.tsv carc/pubmedbert.tsv; do
    tsv_rows $tsv | while IFS=$'\t' read -r NAME DATA TRAIN SELECT; do
      for SEED in $SEEDS; do
        TAG=$NAME; [ "$SEED" != 76 ] && TAG="$NAME-s$SEED"
        [ -d runs/$TAG-local ] && { echo "$TAG: done"; continue; }   # runs/<tag>-<jobid> are the committed CARC results; ours end in -local
        say "$TAG"
        ( cd scripts && $PY train_multivers.py --data-dir ../data/$DATA \
            --init ../checkpoints/multivers/healthver-state.ckpt \
            --train-splits $TRAIN --eval-splits dev,test --select-on $SELECT \
            --seed $SEED --save none --out-dir ../runs/$TAG-local ) || echo "!! $TAG FAILED"
      done
    done
  done
  $PY scripts/aggregate_seeds.py 2>&1 | tail -30
}

# tag | model | flags. Same data, split protocol and seeds as the repo's committed DeBERTa NLI runs
# (runs/nli-top20-*), which are the reference row, so they are not re-run here.
NLI=(
  "roberta|roberta-large-mnli|"
  "bart|facebook/bart-large-mnli|"
  "xenc|cross-encoder/nli-deberta-v3-large|"
  "debfresh|microsoft/deberta-v3-large|--fresh-head --lr 2e-5"
  "biobase|microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext|--fresh-head --lr 3e-5"
  "biolink|michiyasunaga/BioLinkBERT-large|--fresh-head --lr 2e-5"
)
nli() {
  cd "$REPO" || exit 1; export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
  for row in "${NLI[@]}"; do
    IFS='|' read -r tag model flags <<<"$row"
    [ -n "${ONLY:-}" ] && ! grep -qw "$tag" <<<"$ONLY" && continue
    tsv_rows carc/nli.tsv | while IFS=$'\t' read -r NAME DATA TRAIN SELECT; do
      for SEED in $SEEDS; do
        TAG=$NAME-$tag; [ "$SEED" != 76 ] && TAG="$TAG-s$SEED"
        [ -d runs/$TAG-local ] && { echo "$TAG: done"; continue; }
        say "$TAG ($model)"
        ( cd scripts && $PY train_nli.py --data-dir ../data/$DATA --model $model $flags \
            --train-splits $TRAIN --eval-splits dev,test --select-on $SELECT \
            --seed $SEED --save none --out-dir ../runs/$TAG-local ) || echo "!! $TAG FAILED"
      done
    done
  done
}

llm() {  # optional: needs ~48 GB GPU memory and the model weights (about 40 GB) downloaded once
  cd "$REPO" || exit 1
  [ -d .venv-gptoss ] || bash carc/setup_gptoss_env.sh
  cd scripts && ../.venv-gptoss/bin/python llm_threeclass.py --prompt improved --evidence topk/top20 --split test
}

case "${1:-}" in setup) setup;; data) data;; multivers) multivers;; nli) nli;; llm) llm;; *) sed -n 2,12p "$0";; esac
