#!/usr/bin/env bash
# Submit the CiteAudit experiments to USC CARC with Slurm (account xiangren_1987). Run from the login node
# AFTER:  WORK=/project2/xiangren_1987/$USER/citeproject CUDA=cu121 bash citeaudit_run.sh setup
#   bash carc_submit.sh            submit everything (one job per backbone, plus multivers, plus reranker)
#   bash carc_submit.sh nli_bart   submit just that backbone (tags are in citeaudit_run.sh)
# Jobs are resumable: if one hits the time limit, submit the same line again and it continues.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
export WORK=${WORK:-/project2/xiangren_1987/$USER/citeproject}
export HF_HOME=$WORK/hf-cache            # models go to project storage, not the small home quota
mkdir -p "$WORK/logs" "$HF_HOME"
ACCT=xiangren_1987; GPU=${GPU:-a40:1}; TIME=${TIME:-12:00:00}
sub() {  # name, then the command to run
  local name=$1; shift
  sbatch --parsable --account=$ACCT --partition=gpu --gres=gpu:$GPU --cpus-per-task=4 --mem=48G \
         --time=$TIME --job-name=$name --output=$WORK/logs/%x-%j.out --mail-type=END,FAIL \
         --export=ALL,WORK,HF_HOME,BATCH=${BATCH:-4},ACCUM=${ACCUM:-2} \
         --wrap ". $WORK/venv/bin/activate; $*"
}
if [ $# -ge 1 ]; then
  sub "ca-$1" "ONLY=$1 bash $HERE/citeaudit_run.sh backbones"
else
  for t in nli_roberta nli_bart nli_xenc deb_fresh bio_base bio_large biolink scibert; do
    sub "ca-$t" "ONLY=$t bash $HERE/citeaudit_run.sh backbones"
  done
  sub ca-reranker  "bash $HERE/citeaudit_run.sh reranker"
  sub ca-multivers "bash $HERE/citeaudit_run.sh multivers"
fi
echo "queued. Watch: squeue --me     Logs: $WORK/logs     Budget: myaccount (or the CARC portal)"
