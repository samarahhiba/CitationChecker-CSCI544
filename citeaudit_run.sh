#!/usr/bin/env bash
# CiteAudit (Sapnil's repo; labels ACCURATE / NOT_ACCURATE / NOT ENOUGH INFO). Resumable: every step
# skips work whose output already exists, so after a crash or a logout just run the same command again.
#
#   bash citeaudit_run.sh setup        clone, venv, torch, checkpoint, overlay of our changes
#   bash citeaudit_run.sh backbones    CV (3 folds) + 3 seeds on test for every backbone
#   bash citeaudit_run.sh multivers    MultiVerS fine-tuned on paper / ours / gold evidence
#   bash citeaudit_run.sh reranker     rerank depth 60 vs 100, plus the frozen-encoder probe
#   bash citeaudit_run.sh summary      tables
#   bash citeaudit_run.sh all          setup, backbones, multivers, reranker, summary
#
# Knobs (environment): CUDA=cu121 (cu118, cu124 ...), BATCH=2 ACCUM=4 (raise BATCH on 24+ GB GPUs),
# GC=1 adds gradient checkpointing if a large backbone runs out of memory,
# ONLY="nli_bart bio_base" to run a subset, SEEDS="0 1 2", WORK=$HOME/citeproject
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HOME/citeproject}; CUDA=${CUDA:-cu121}
BATCH=${BATCH:-2}; ACCUM=${ACCUM:-4}; SEEDS=${SEEDS:-"0 1 2"}
REPO=$WORK/CiteAudit; V=results/classification/v10; T=data_train/target

# tag | model | extra flags.   First three keep the NLI head; the rest learn a new head, hence --fresh-head.
BACKBONES=(
  "nli_roberta|roberta-large-mnli|"
  "nli_bart|facebook/bart-large-mnli|"
  "nli_xenc|cross-encoder/nli-deberta-v3-large|"
  "deb_fresh|microsoft/deberta-v3-large|--fresh-head --lr 2e-5"
  "bio_base|microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext|--fresh-head --lr 3e-5"
  "bio_large|microsoft/BiomedNLP-BiomedBERT-large-uncased-abstract|--fresh-head --lr 2e-5"
  "biolink|michiyasunaga/BioLinkBERT-large|--fresh-head --lr 2e-5"
  "scibert|allenai/scibert_scivocab_uncased|--fresh-head --lr 3e-5"
)
say() { echo; echo "=== $(date +%H:%M) $*"; }
act() { [ -d "$WORK/venv" ] && source "$WORK/venv/bin/activate"; cd "$REPO" || exit 1; }

setup() {
  mkdir -p "$WORK" && cd "$WORK"
  [ -d CiteAudit/.git ] || git clone https://github.com/SapnilPatel/CiteAudit.git
  python3 -m venv venv && source venv/bin/activate
  pip install -q -U pip
  pip install -q torch --index-url https://download.pytorch.org/whl/$CUDA
  cd CiteAudit
  pip install -q -r requirements-ml.txt gdown scikit-learn pandas
  cp -r "$HERE/citeaudit_overlay/." .          # our changes: train_nli.py (--fresh-head), train_reranker.py (--freeze-encoder), stack_features.py
  bash bootstrap.sh                             # clones the authors' Citation-Integrity and MultiVerS code + data
  mkdir -p upstream/annotations_extracted && unzip -q -o upstream/Citation-Integrity/Data/annotations.zip -d upstream/annotations_extracted
  mkdir -p checkpoints
  [ -f checkpoints/bestModel.ckpt ] || gdown -q 1fnNiY_ECuOgDt561S6pmc8hzI4rnjn5Y -O checkpoints/bestModel.ckpt
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU on login node'))"
  python -m pytest -q tests 2>&1 | tail -2
}

one_nli() {  # tag seed extra...   -> train_nli.py with the sweep's fixed settings
  local out=$1; shift
  [ -f "$V/$out/config.json" ] && { echo "$out: done"; return; }
  python scripts/train_nli.py --epochs 3 --batch "$BATCH" --accum "$ACCUM" --amp ${GC:+--grad-ckpt} \
      --out checkpoints/$out --pred-dir "$V/$out.part" "$@" && rm -rf checkpoints/$out && mv "$V/$out.part" "$V/$out" \
      || echo "!! $out FAILED (see above); continuing"
}

backbones() {
  act; mkdir -p "$V"
  for row in "${BACKBONES[@]}"; do
    IFS='|' read -r tag model flags <<<"$row"
    [ -n "${ONLY:-}" ] && ! grep -qw "$tag" <<<"$ONLY" && continue
    say "$tag  ($model)"
    for k in 0 1 2; do
      one_nli cv_${tag}_f$k --train $T/ours_20r_train_cv --dev $T/ours_20r --seed 0 --folds 3 --fold $k --model "$model" $flags
    done
    for s in $SEEDS; do
      one_nli final_${tag}_s$s --train $T/ours_20r_train_cv --dev $T/ours_20r --seed $s --model "$model" $flags \
          --predict test=$T/ours_20r_test
    done
  done
}

multivers() {
  act; mkdir -p results/multivers_arms
  # arm | train export | dev export | test export.  Same recipe, only the training evidence changes.
  for arm in "paper|paper_20_train|paper_20|paper_20_test" "ours|ours_20_train_cv|ours_20|ours_20_test" "gold|oracle_20_train|oracle_20|oracle_20_test"; do
    IFS='|' read -r name tr dv te <<<"$arm"
    for s in $SEEDS; do
      out=results/multivers_arms/${name}_s$s
      [ -f "$out/done" ] && { echo "$out: done"; continue; }
      say "MultiVerS $name seed $s"
      python scripts/finetune_multivers.py --checkpoint checkpoints/bestModel.ckpt \
        --train $T/$tr --dev $T/$dv --predict test=$T/$te --pred-dir $out \
        --epochs 2 --seed $s --grad-checkpointing --amp && touch $out/done || echo "!! $out FAILED"
    done
  done
}

reranker() {
  act; R=results/retrieval/v10; mkdir -p $R
  BASE="--epochs 1 --negatives 4 --groups-per-batch 8 --amp --seed 0"
  run_rr() {  # name, extra flags
    local n=$1; shift
    [ -f $R/test_$n.jsonl ] && { echo "$n: done"; return; }
    say "reranker $n"
    python scripts/train_reranker.py $BASE "$@" --out checkpoints/rr_$n --predict dev --rankings-out $R/dev_$n.jsonl &&
    python scripts/train_reranker.py --no-train --init-from checkpoints/rr_$n "$@" --predict test --rankings-out $R/test_$n.jsonl
    for sp in dev test; do
      python scripts/retrieval_harness.py --split $sp --ranker file --rankings-in $R/${sp}_$n.jsonl \
        --metrics-out $R/${sp}_$n.metrics.json 2>&1 | tail -6
    done
  }
  run_rr d60  --depth 60
  run_rr d100 --depth 100
  # Frozen encoder: only the scoring head trains, so it needs a much larger learning rate.
  run_rr frozen --depth 60 --freeze-encoder --lr 1e-3
}

summary() { act; python "$HERE/summarize_backbones.py" $V results/classification/v5; python scripts/stack_features.py | tail -12; }

case "${1:-}" in
  setup) setup;; backbones) backbones;; multivers) multivers;; reranker) reranker;; summary) summary;;
  all) setup; backbones; multivers; reranker; summary;;
  *) sed -n 2,13p "$0";;
esac
