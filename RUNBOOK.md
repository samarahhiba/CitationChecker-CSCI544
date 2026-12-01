# Running both repos on the school Linux machine

Two repos, two scripts. Everything is resumable: if it crashes or you log out, run the same command again and finished steps are skipped.

| Repo | Labels | Script | What it does |
|---|---|---|---|
| CiteAudit (Sapnil) | ACCURATE / NOT_ACCURATE / NOT ENOUGH INFO | `citeaudit_run.sh` | 8 classifier backbones (CV + 3 test seeds), MultiVerS on 3 evidence sources, reranker depth 60 vs 100, frozen-encoder probe |
| citation-integrity (final repo) | ACCURATE / NOT_ACCURATE / IRRELEVANT | `final_repo_run.sh` | its MultiVerS runs (3 seeds), plus 6 more NLI backbones on its data |

**Labels.** All the new fine-tuning of "as many models as possible" is in CiteAudit, so it uses Sapnil's labels. The final repo keeps its own third class (IRRELEVANT), so its numbers are only comparable within that repo.

## 0. Before you start (5 minutes)

1. Copy this whole folder to the school machine (`scp -r school_runbook user@machine:~/`).
2. `bash 00_check_machine.sh`. You need an NVIDIA GPU and to see `200` next to every model ID.
   - **GPU memory decides what runs.** 16 GB: everything runs with the defaults, slowly. 24 GB or more: set `BATCH=4 ACCUM=2`. Under 16 GB: the large backbones and MultiVerS (Longformer-large) may fail; set `GC=1` and `ONLY=...` to the base-sized ones.
   - `000` means the machine has no internet. Download models on a connected machine first (`huggingface-cli download <id>`) and copy `~/.cache/huggingface` over.
   - `404` means that model ID is wrong. Edit the `BACKBONES` list in the script. I could not check these IDs from my sandbox.
3. Use `tmux` so jobs survive logout: `tmux new -s run`, detach with Ctrl-b d, return with `tmux attach -t run`. Log everything: `bash citeaudit_run.sh all 2>&1 | tee -a citeaudit.log`.

## 1. CiteAudit

```bash
export CUDA=cu121          # match "CUDA Version" in nvidia-smi: cu118, cu121 or cu124
bash citeaudit_run.sh setup
```
Setup checks that torch sees the GPU and runs the unit tests. If it prints `cuda False`, the CUDA wheel does not match the driver: change `CUDA` and delete `~/citeproject/venv`.

Then, in the order I would run them (most informative first):

```bash
bash citeaudit_run.sh backbones   # 8 backbones x (3 CV folds + 3 seeds) = 48 fine-tunes
bash citeaudit_run.sh reranker    # d60, d100, frozen head
bash citeaudit_run.sh multivers   # 3 evidence arms x 3 seeds = 9 runs of 2 epochs
bash citeaudit_run.sh summary
```
Backbones is the long one. To get a first answer quickly: `ONLY="nli_roberta nli_bart nli_xenc" SEEDS="0" bash citeaudit_run.sh backbones`, then fill in the rest later.

The 8 backbones: roberta-large-mnli, bart-large-mnli, cross-encoder/nli-deberta-v3-large (these three keep an NLI head), and DeBERTa-v3-large, BiomedBERT base and large, BioLinkBERT-large, SciBERT (these learn a new head, `--fresh-head`). The reference, MoritzLaurer DeBERTa-v3-large, is already in `results/classification/v5` (CV macro-F1 0.570) and is not re-run.

**Reading the result.** `summary` prints a CV table and a test table. A backbone passes the gate we fixed in advance if CV macro-F1 >= 0.580 and NOT_ACCURATE F1 >= 0.513. One seed is noisy by about ±0.015, so a pass is a lead, not a result. Fresh-head models usually score lower than NLI-pretrained ones on only ~2,000 citations; that is a finding, not a bug.

## 2. Final repo (citation-integrity)

```bash
export CUDA=cu118          # the repo pins torch 2.0.1, which only has cu117/cu118 wheels
bash final_repo_run.sh setup
```
**Data (the one manual step).** The repo does not commit `data/` or `checkpoints/`; they were built on USC CARC. Copy them rather than rebuilding:
```bash
CARC=youruser@discovery.usc.edu:/path/to/your/project bash final_repo_run.sh data
```
You need `data/` (with `topk/`, `oracle/`, `author_scifact_10/`) and `checkpoints/multivers/healthver-state.ckpt`. If you no longer have CARC access, you must rebuild: BM25 (Pyserini 0.24, Java 11) -> `monot5_rerank.py` -> `build_topk_data.py` and `build_oracle_data.py`; each script's docstring has its command. The repo does not say where `data/author_scifact_10` comes from; ask your teammates (the CARC copy is the safest source). I could not test this path.

```bash
bash final_repo_run.sh multivers   # oracle, top-5/20, PubMedBERT-20 x 3 seeds (12 configurations x 3 seeds = 36 runs)
bash final_repo_run.sh nli         # 6 more backbones x 2 protocols x 3 seeds = 36 runs
bash final_repo_run.sh llm         # optional: gpt-oss-20b on test, needs about 48 GB GPU memory
```
Committed results in `runs/` stay untouched; your reruns go in `runs/<name>-local`. Compare them with `scripts/aggregate_seeds.py`. For a fast pass: `SEEDS=76`. Skip `multivers` entirely if you only need the new backbones: the committed numbers already reproduce the paper.

## 2b. On CARC with Slurm (your account `xiangren_1987`)

CARC login nodes have internet; compute nodes usually do not, so install and download on the login node, then submit.

```bash
ssh youruser@discovery.usc.edu
df -h /project2/xiangren_1987; du -sh /project2/xiangren_1987/$USER      # storage is at 80%: see below
export WORK=/project2/xiangren_1987/$USER/citeproject HF_HOME=$WORK/hf-cache CUDA=cu121
module load gcc cuda 2>/dev/null; bash citeaudit_run.sh setup
# download every model once on the login node so jobs do not need internet:
source $WORK/venv/bin/activate
for m in roberta-large-mnli facebook/bart-large-mnli cross-encoder/nli-deberta-v3-large microsoft/deberta-v3-large \
  microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext microsoft/BiomedNLP-BiomedBERT-large-uncased-abstract \
  michiyasunaga/BioLinkBERT-large allenai/scibert_scivocab_uncased MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli \
  castorini/monot5-base-med-msmarco; do python -c "from huggingface_hub import snapshot_download as d; d('$m')"; done
export HF_HUB_OFFLINE=1
bash carc_submit.sh        # 8 backbone jobs + reranker + multivers, A40 each, 12 h limit
squeue --me
```
For the final repo, change `--account=vsharan_1861` to `--account=xiangren_1987` in `carc/*.sbatch` (`sed -i 's/vsharan_1861/xiangren_1987/' carc/*.sbatch`) and submit them as before with `sbatch carc/train.sbatch`, `sbatch carc/train_nli.sbatch`. The old `data/` and `checkpoints/` may still be under the old project directory; copy them with `cp -r`.

**Storage at 80%.** The models total roughly 15 GB, the MultiVerS checkpoint about 5 GB, and each fine-tune writes a temporary checkpoint of 1 to 3 GB (deleted after the run). Check free space first (`df -h` shows the quota). If it is tight, delete old `runs/*/best` checkpoints and `.hf-cache` folders from earlier projects, or set `WORK` to `/scratch1/$USER` for the temporary files and copy only the small result files back to project storage.

## 3. Bring the results back

```bash
cd ~/citeproject/CiteAudit && zip -qr ~/citeaudit_results.zip results/classification/v10 results/multivers_arms results/retrieval/v10
cd ../citation-integrity && zip -qr ~/final_repo_results.zip runs/*-local
```
Then compile everything into this repository's `results/` folder:
```bash
unzip -o ~/citeaudit_results.zip -d ~/citeproject/CiteAudit
unzip -o ~/final_repo_results.zip -d ~/citeproject/citation-integrity
python compile_outputs.py --citeaudit ~/citeproject/CiteAudit --final-repo ~/citeproject/citation-integrity
```
This rewrites `results/RESULTS.md`, `results/summary.json` and `results/figures/`; commit those.

## What I could not test

I have no GPU, so none of the training commands ran end to end. What I did check: the shell scripts parse, the summarizer reproduces your 0.570 CV baseline from the stored predictions, the final-repo patch applies to a clean clone, and every flag used exists in the scripts it calls. Expect to fix one or two things on the first real run, most likely a model ID, a CUDA wheel, or an out-of-memory error. Send me the error text.
