# Can AI Recognize You by Your Brainwaves?
### EEG-based person identification via metric learning (PA2, ZHAW BSc Applied Digital Life Sciences)

Code for the project thesis (PA2) of Sara Heini, ZHAW, December 2026.
Supervisor: Dr. Samuel Wehrli · Second reader: Dr. Stefan Glüge.

The project reproduces the 1DCNN-ALSTM network with triplet loss of Cui et al. (2022) on the public
MPI-LEMON resting-state EEG dataset and tests how well it generalises: across eye conditions
(eyes closed / eyes open), to persons not seen during training, and with a decision threshold.
It compares triplet loss with cross-entropy and a bandpower baseline, and tests a network without LSTM.

## Main results (rank-1 in %, triplet network, mean ± SD over 3 seeds)

| Protocol | Rank-1 | EER |
| --- | --- | --- |
| random split (as Cui et al.) | 99.8 ± 0.1 | 0.1 |
| eyes closed → eyes open | 69.9 ± 2.0 | 7.8 |
| eyes open → eyes closed | 62.9 ± 1.4 | 8.8 |
| 37 unseen persons (reference EC, probe EO) | 82.3 ± 0.7 | 7.1 |
| 37 unseen persons, network without LSTM | 90.3 ± 3.0 | 5.1 |

All tables and figures of the thesis are produced by the notebooks listed below.

## Repository structure

| File | Purpose |
| --- | --- |
| `preprocessing/lemon_download.py` | Downloads the preprocessed MPI-LEMON EEG data |
| `preprocessing/channel_tradeoff.py` | Analysis of missing channels (choice of the 30-channel set) |
| `data_prep.py` | Cuts all recordings into 1-s segments (30 channels, max. 150 per recording), saves one `.npz` file |
| `common.py` | Data splits and evaluation (centroids, rank-1, EER, AUC) |
| `baseline.py` | Bandpower baseline (Welch, 5 bands, 150 features) |
| `models.py` | 1DCNN-ALSTM network (optionally without LSTM) and triplet losses |
| `train.py` | Training with triplet loss or cross-entropy, evaluation, saving of results |
| `evaluate_by_condition.py` | Evaluation of the random split separately for EC and EO test segments |
| `summarize.py` | Collects all `results.json` files into a summary table |
| `run_*.sh` | Shell scripts that ran all experiments (seeds 1–3) |
| `PA2_results_overview.ipynb` | Main result tables (all protocols, with/without LSTM) |
| `PA2_threshold.ipynb` | Decision threshold (first version) |
| `PA2_embedding_space.ipynb` | UMAP, nearest neighbours, thresholds, sex and age |
| `PA2_unseen_persons.ipynb` | Separability and clustering of the 37 unseen persons |
| `results_full/` | `results.json` of every run (settings and metrics); trained models are not included |

## Installation

Tested on macOS (Apple silicon, PyTorch MPS backend). Two Python environments were used:

| Used for | Environment | Package list |
| --- | --- | --- |
| data preparation, training and evaluation (`*.py`, `run_*.sh`) | Python 3.13 (Homebrew) | `requirements.txt` |
| analysis notebooks (`*.ipynb`) | virtual environment | `requirements-notebooks.txt` |

```bash
python3 -m pip install -r requirements.txt              # scripts
python3 -m pip install -r requirements-notebooks.txt    # notebooks (in a separate virtual environment)
```
The versions differ only slightly (e.g. PyTorch 2.14 vs. 2.15); the notebooks only load the trained models and saved results.

## Reproducing the results

1. **Download the data** (about 30 GB, preprocessed EEG of the MPI-LEMON dataset, Babayan et al., 2019).
   Set `TARGET_DIR` at the top of `preprocessing/lemon_download.py`, then run
   ```bash
   python3 preprocessing/lemon_download.py
   ```
2. **Build the segment file** (`data/lemon_30ch_1s.npz`, about 840 MB):
   ```bash
   python3 data_prep.py --root "<folder with the sub-* folders>" --channels 30 --window 1.0 --max-seg 150
   ```
3. **Train and evaluate all models** (about 1–1.75 h per run on a MacBook Air; all runs together take several nights).
   The experiments were run with these scripts (finished runs are skipped, so a script can be restarted):
   ```bash
   caffeinate -i bash run_full.sh        # openset, ec2eo, random (triplet, cross-entropy, baseline)
   caffeinate -i bash run_eo2ec.sh       # eo2ec
   caffeinate -i bash run_remaining.sh   # ec2ec, eo2eo and the network without LSTM
   ```
   A single run, for example:
   ```bash
   python3 train.py --data data/lemon_30ch_1s.npz --split openset --loss triplet --epochs 40 --seed 1 --out results_full
   python3 train.py --data data/lemon_30ch_1s.npz --split openset --loss triplet --epochs 40 --seed 1 --no-lstm --out results_full
   python3 baseline.py --data data/lemon_30ch_1s.npz --split openset --seed 1 --out results_full
   ```
   Every run writes a folder with `results.json` (settings and metrics) and `best_model.pt`.
4. **Open the notebooks.** `PA2_results_overview.ipynb` only needs the `results.json` files (included).
   The other notebooks also need the data file and the trained models (`best_model.pt`).

Seeds 1, 2 and 3 determine the data split, the initialisation of the network and the batches.

## Data splits

| Split | Training | Test |
| --- | --- | --- |
| `random` | random 80 % of all segments | random 10 % (as Cui et al.) |
| `ec2ec` / `eo2eo` | 80 % of one condition | 10 % of the same condition |
| `ec2eo` / `eo2ec` | one condition | the other condition |
| `openset` | 149 subjects | 37 unseen subjects: reference EC, probe EO |

## Decisions and deviations from Cui et al. (2022)

- **Data:** MPI-LEMON instead of EEGMMIDB; 30 channels (complete for 188 subjects, 2 excluded because of 100 Hz), 186 subjects, 250 Hz. Missing channels were not interpolated.
- **Segments:** 1 s, at most 150 per recording, evenly spread; segments never span a gap from artefact removal.
- **Architecture:** as in the paper (5 convolutions 1024–64, 2-layer LSTM, attention, 512-dim output). Not specified in the paper and chosen here: ReLU, LSTM hidden size 160, additive attention, Adam with learning rate 0.001.
- **Triplet mining:** with batch-hard mining, the network collapsed in tests (all embeddings on one point, loss = margin). Batch-all mining (Hermans et al., 2017) is therefore the default; batch-hard remains available (`--mining hard`).
- **Embeddings** are L2-normalised, margin 0.2.
- **Evaluation:** every test segment is compared with the mean embedding (centroid) of each subject.

## Use of generative AI

Claude (Anthropic) was used to explain methods, to generate and debug code and to support the writing.
All experiments were run, checked and interpreted by the author. See Section "Use of generative AI" in the thesis.

## References

- Babayan, A. et al. (2019). A mind-brain-body dataset of MRI, EEG, cognition, emotion, and peripheral physiology in young and old adults. *Scientific Data*, 6, 180308.
- Cui, J. et al. (2022). EEG authentication based on deep learning of triplet loss. *Neural Network World*, 32(5), 269–283.
- Hermans, A., Beyer, L., & Leibe, B. (2017). In defense of the triplet loss for person re-identification. arXiv:1703.07737.
