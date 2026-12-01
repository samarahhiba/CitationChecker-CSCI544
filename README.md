# Citation Checker

**Does this citation say what its source said?** Citation Checker labels a citing sentence as
**ACCURATE**, **NOT ACCURATE** or **NOT ENOUGH INFO** by retrieving evidence from the full text of the
cited biomedical paper and judging it with an NLI classifier.

USC CSCI 544 (Applied Natural Language Processing), Fall 2026, Group 23: *Where does citation
verification break: retrieval or reasoning?* Built on the Citation-Integrity benchmark of
[Sarol et al. (2024)](https://doi.org/10.1093/bioinformatics/btae420). The team's main code, models
and full write-ups live in [SapnilPatel/CiteAudit](https://github.com/SapnilPatel/CiteAudit). This
repository holds my runbook and scripts for running the extended experiments on a GPU machine or USC
CARC, and compiles all of the project's outputs into one place.

## Pipeline

```
citing sentence + full cited article (~239 sentences)
   -> BM25 keyword filter (top 60)
   -> PubMedBERT cross-encoder reranker (top 20)
   -> DeBERTa-v3-large NLI classifier
   -> ACCURATE / NOT ACCURATE / NOT ENOUGH INFO
```

## Results

Test split: 20 articles, 606 citations, unseen during development. Full tables:
[`results/RESULTS.md`](results/RESULTS.md) (machine-readable: [`results/summary.json`](results/summary.json)).

| Stage | Paper (reproduced) | Citation Checker |
|---|---|---|
| Retrieval, Recall@20 | 0.529 | **0.638** (+0.109) |
| Classification, accuracy | 0.584 | **0.668** (3-seed mean) |
| Classification, macro-F1 | 0.524 | **0.556** (3-seed mean, sd 0.015) |

![Test macro-F1 by system](results/figures/classification_test_macro_f1.png)

![Recall@k on test](results/figures/retrieval_recall_at_k.png)

**What the numbers say.** A fine-tuned biomedical reranker recovers much more of the evidence the
classifier needs, and an NLI-pretrained classifier beats the paper's MultiVerS model on accuracy.
NOT ACCURATE F1 stays around 0.42, about the same as the paper, so recognising a subtly
overstated or unsupported citation is still the open part of the problem: verification breaks
mostly at reasoning, not retrieval.

### Extended experiments (in progress)

These run from this repository's scripts and appear in `results/RESULTS.md` once their outputs are
added (see [Compile the outputs](#compile-the-outputs)):

| Experiment | Script | Status |
|---|---|---|
| 8 classifier backbones (RoBERTa, BART, DeBERTa cross-encoder, DeBERTa-v3 new head, BiomedBERT base/large, BioLinkBERT, SciBERT), 3-fold CV + 3 test seeds | `citeaudit_run.sh backbones` | pending |
| Reranker depth 60 vs 100, frozen-encoder probe | `citeaudit_run.sh reranker` | pending |
| MultiVerS trained on paper / our / gold evidence, 3 seeds | `citeaudit_run.sh multivers` | pending |
| Final-repo reruns (MultiVerS settings, 6 NLI backbones) | `final_repo_run.sh` | pending |

## Repository contents

| File | What it does |
|---|---|
| [`RUNBOOK.md`](RUNBOOK.md) | Step-by-step guide for a GPU machine or USC CARC (Slurm) |
| `00_check_machine.sh` | Checks the GPU, internet access and every model ID before a run |
| `citeaudit_run.sh` | Resumable runner for the CiteAudit experiments (setup, backbones, reranker, multivers, summary) |
| `final_repo_run.sh` | Resumable runner for the final repo's experiments, without Slurm |
| `carc_submit.sh` | Submits the CiteAudit jobs to CARC as Slurm jobs |
| `citeaudit_overlay/scripts/` | Changes applied on top of CiteAudit: `--fresh-head` for non-NLI backbones, `--freeze-encoder` reranker probe, stacked-feature analysis |
| `final_repo_fresh_head.patch` | The same `--fresh-head` option for the final repo |
| `summarize_backbones.py` | Quick CV and test tables for the backbone sweep |
| `compile_outputs.py` | Builds `results/` (tables, JSON, figures) from every stored prediction file |

## Run the experiments

See [`RUNBOOK.md`](RUNBOOK.md). In short:

```bash
bash 00_check_machine.sh
export CUDA=cu121
bash citeaudit_run.sh setup
bash citeaudit_run.sh backbones && bash citeaudit_run.sh reranker && bash citeaudit_run.sh multivers
```

## Compile the outputs

```bash
git clone https://github.com/SapnilPatel/CiteAudit.git
# optional: add the new runs
unzip citeaudit_results.zip -d CiteAudit
unzip final_repo_results.zip -d citation-integrity        # with a clone of the final repo

pip install matplotlib
python compile_outputs.py --citeaudit CiteAudit --final-repo citation-integrity
```

This rewrites `results/RESULTS.md`, `results/summary.json` and `results/figures/`. Each part that has
no outputs yet is marked *pending*. Classification scores are recomputed from the stored
predictions; the published paper targets and the baseline retrieval rows are taken from the
CiteAudit README.

## Credits

CSCI 544 Group 23 at the University of Southern California. Built on
[Citation-Integrity](https://github.com/ScienceNLP-Lab/Citation-Integrity) (ScienceNLP-Lab),
[MultiVerS](https://github.com/dwadden/multivers) (Wadden et al.), MonoT5 (Castorini), PubMedBERT
(Microsoft Research) and DeBERTa-v3-large-mnli-fever-anli-ling-wanli (Moritz Laurer).

```bibtex
@article{sarol2024citation,
  title   = {Assessing citation integrity in biomedical publications: corpus annotation and NLP models},
  author  = {Sarol, Maria Janina and Ming, Shufan and Radhakrishna, Shruthan and Schneider, Jodi and Kilicoglu, Halil},
  journal = {Bioinformatics}, volume = {40}, number = {7}, pages = {btae420}, year = {2024},
  doi     = {10.1093/bioinformatics/btae420}
}
```
