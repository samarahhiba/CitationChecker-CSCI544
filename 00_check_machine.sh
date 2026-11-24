#!/usr/bin/env bash
# Run first on the school machine. Prints what you have and what is missing.
echo "== GPU";    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>&1 | head -3
echo "== CUDA toolkit (driver's max CUDA is in the nvidia-smi banner)"; nvidia-smi 2>/dev/null | grep -o "CUDA Version: [0-9.]*"
echo "== CPU/RAM/disk"; nproc; free -g | sed -n 2p; df -h . | tail -1
echo "== tools";  for t in python3 git java tmux zip unzip curl; do printf "%-8s" $t; (command -v $t >/dev/null && ($t --version 2>&1 | head -1)) || echo MISSING; done
python3 -c "import sys; print('python', sys.version.split()[0])"
echo "== Slurm?"; command -v sbatch >/dev/null && echo "yes: you can use sbatch" || echo "no: use tmux + the run_*.sh scripts"
echo "== Hugging Face reachable? model IDs used by the sweep"
for m in roberta-large-mnli facebook/bart-large-mnli cross-encoder/nli-deberta-v3-large \
         microsoft/deberta-v3-large microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
         microsoft/BiomedNLP-BiomedBERT-large-uncased-abstract michiyasunaga/BioLinkBERT-large \
         allenai/scibert_scivocab_uncased MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli \
         castorini/monot5-base-med-msmarco; do
  printf "%-80s" $m; curl -s -m 15 -o /dev/null -w "%{http_code}\n" https://huggingface.co/api/models/$m
done
echo "(200 = exists. 000 = no network from this machine. 404 = wrong ID: edit the BACKBONES list in citeaudit_run.sh)"
