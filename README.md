# tautauNN

Training pipeline of the multi-class classifier for the **non-resonant HH → bb𝛕𝛕 search at CMS with Run3 data**.

The network separates five classes: **HH** (ggHH), **TT**, **DY**, **single H** (ggH, VBF H) and **ttH**.
It combines continuous inputs, embedded categorical inputs and a Lorentz Boost Network (LBN), and is trained with
[law](https://github.com/riga/law) tasks on lxplus.


## Setup

On lxplus:

```shell
source setup.sh
```

The first time, this installs micromamba and a Python 3.11 environment with the packages of `requirements.txt` into
`data/software`. Afterwards, the installation is only repeated when `requirements.txt` changes. Package versions are
pinned to a combination known to work together (in particular, tensorflow 2.15 requires numpy < 2).

Since the environment lives on EOS, importing tensorflow is slow: every training or law command that imports it spends
a few minutes on imports before anything is printed.

Main environment variables (see `setup.sh`):

| Variable | Meaning |
|---|---|
| `TN_SKIMS_<era>` | skim directory per era (`MergeCategorization/<era>`) |
| `PRECOUNTER_<era>` | merged precounters per era (`MergePreCounter/<era>`) |
| `TN_DATA_DIR` | base directory for outputs, caches and software (default: `data/` in the repository) |
| `TN_STORE_DIR` | law task outputs (default: `$TN_DATA_DIR/store`) |
| `TN_REG_MODEL_DIR` | trained tau regression models (optional, see below) |


## Input data

Skims are read from `<TN_SKIMS_era>/<sample>/cat_<category>/<production>/data_N.root` (tree `Events`, nominal files
only; systematic variations `data_CMS_*.root` are ignored). The normalization of each sample is read from the merged
precounter `<PRECOUNTER_era>/<sample>/<version>/stats.json`.

| Era | Production | Precounter version |
|---|---|---|
| 2024 | `Prod_26_04` | `CentralNANOv15_v1` |
| 2022, 2022EE, 2023, 2023BPix | `Prod_26_03` | to be confirmed (eras currently disabled) |

Only 2024 is used for now. The 2022/2023 entries are commented out in `setup.sh` and `tautaunn/config.py` and can be
re-enabled there.

For 2024, a personal copy in `/eos/user/g/gcividin/HHbbtautau_compact/` is used, made from the originals in
`/eos/cms/store/group/phys_higgs/HHbbtautau/`:

- `MergeCategorization/run3_2024_fullYear` (`TN_SKIMS_2024`): the nominal res1b, res2b and baseline_bResolved files of
  all samples, with re-clustered baskets (see below),
- `MergePreCounter/run3_2024_fullYear` (`PRECOUNTER_2024`): all precounters, as they are.

The original merged skims store only a few events per basket for many samples, which makes reading them up to ~100x
slower than necessary. `scripts/compact_skims.py` rewrites such files with optimized baskets (content verified value by
value for every event and every branch) and copies already well-clustered files as they are (verified via checksum).
Files that already exist in the destination are skipped, so it can be re-run to resume or to add samples and categories.
By default, it reads from the original location, e.g. to add a category:

```shell
source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/setup.sh
python3 scripts/compact_skims.py --dst /eos/user/g/gcividin/HHbbtautau_compact --skip-precounters \
    --categories <category> --dry-run
```

With `--src-server eosuser.cern.ch --dst-server eosuser.cern.ch`, files are listed and transferred via xrootd instead of
the EOS mount, which is more robust: the mount of a node can show an outdated state of directories that were changed
via xrootd (files appear to be missing although they exist).

All momenta in the skims are rotated into the frame of the di-tau system. The tau regression outputs (regressed
neutrinos `nu*_p*`, `htt_regr_*`, `HH_regr_*`, ...) are already contained in the skims.


## Repository layout

```
setup.sh                      environment setup (lxplus only)
law.cfg                       law configuration (task modules, scheduler, jobs)
requirements.txt              pinned Python dependencies
scripts/compact_skims.py      copy and re-cluster merged skims
scripts/validate_inputs.py    check the network inputs of a sample set before a training
tautaunn/
    config.py                 eras, samples, labels, features, selections, LBN and regression settings
    util.py                   sample loading and normalization, dynamic columns, helpers
    train_combined.py         classifier training (data loading, weighting, model, fit, plots, saving)
    multi_dataset.py          batch composition across samples
    lbn.py                    Lorentz Boost Network layer
    tf_util.py                callbacks, metrics, embedding and other TF helpers
    export_ensemble.py        ensembling of trained models (TF SavedModel, .keras and frozen graph)
    tasks/base.py             base law task, repository bundling, HTCondor workflow
    tasks/training.py         Training, ExportEnsemble and ExportEnsembleWrapper tasks
    train_regression.py, output_scaling_layer.py, reg_plots.py, tasks/reg_training.py, tasks/reg_plots.py
                              tau regression (still Run2-based, not yet ported, disabled in law.cfg)
```


## Configuration (`tautaunn/config.py`)

- **Samples** (`sample_sets`), all 2024:
  - `singleH2024_res1b+res2b_train`: categories res1b and res2b (the default),
  - `singleH2024_baseline_bresolved_train`: the same samples in the category baseline_bResolved, for comparison (this
    category is not the union of res1b and res2b, so both trainings should be compared on a common reference sample),
  - `smoketest2024_res2b`: a small set for technical tests (res2b only, without TTto2L2Nu and the H→bb single Higgs
    samples, about 0.7 M events after the selection).

  Sample names can be patterns (`TTto*`), which are expanded into one sample per skim directory so that every physical
  sample gets its own normalization.
- **Labels** (`label_sets`): `multi4_singleH` defines the five classes HH, TT, DY, singleH and TTH.
- **Selection** (`selection_sets`): `baseline` selects the signal region (opposite-sign pairs, the μ𝛕, e𝛕 and 𝛕𝛕
  channels, tau identification). It is applied on top of the categories, since res1b and res2b also contain control
  regions (same-sign pairs, ee/μμ/eμ channels, events failing the tau identification).
- **Inputs** `run3_v1`: 69 continuous features (`cont_feature_sets`), 8 categorical features (`cat_feature_sets`,
  embedded) and 13 four-vectors fed to the LBN (`lbn_sets`).
- **Missing objects**: the skims store placeholders (e.g. -999) for objects that do not exist in an event (b-jet pair,
  fat jet, VBF jet pair). These are masked via `dynamic_columns` using the flags `hasResolvedAK4`, `hasBoostedAK8` and
  `hasVBFAK4`, so that they do not spoil the input normalization.
- **Normalization**: `luminosities` and the optional `cross_sections` table. Without a cross section, a sample uses the
  generator cross section estimated from its precounter (only a rough approximation).


## Checks before a training

**Inputs.** `scripts/validate_inputs.py` loads all samples of a sample set exactly as the training does and checks the
inputs for non-finite values, leftover placeholders, unexpected categorical values and unphysical four-vectors; it also
prints the number of events per sample and the mean of every input per class, and exits with code 1 if problems were
found. Its memory consumption is of the order of the largest single sample:

```shell
python scripts/validate_inputs.py --sample-set singleH2024_res1b+res2b_train
```

**Smoke test.** A very short training on the small sample set runs through the whole chain (loading and caching, batch
composition, model with LBN, fit, validation, saving and plots) in about 10 minutes on an lxplus login node (a few
minutes of imports, about 3 minutes of loading at the first run, well below a minute of training):

```shell
law run Training --version smoketest --sample-set smoketest2024_res2b --max-epochs 2 --validate-every 50
```

**Memory.** All events are kept in memory during a training. While loading, the current loader temporarily needs several
copies of the largest sample: the peak is about 2 GB for `smoketest2024_res2b`, about 12 GB for
`singleH2024_res1b+res2b_train` and 20-25 GB for `singleH2024_baseline_bresolved_train` (TTto2L2Nu alone has 12 M events
after the selection there). Full trainings should therefore not be run on (shared) lxplus login nodes.


## Training

A single training (one fold, one seed) with the default settings:

```shell
law run Training --version <version> --fold 0 --seed 1
```

The defaults correspond to the configuration above (`--sample-set singleH2024_res1b+res2b_train`,
`--label-set multi4_singleH`, `--selection-set baseline`, `--cont-feature-set run3_v1`, `--cat-feature-set run3_v1`,
`--lbn-set run3_v1`, no tau regression pre-network). Architecture and optimization are set via parameters such as
`--units`, `--connection-type`, `--activation`, `--l2-norm`, `--dropout-rate`, `--batch-norm`, `--batch-size`,
`--optimizer` and `--learning-rate`; see `law run Training --help`.

> **Note:** the hyperparameters of the first Run3 trainings are still to be decided. The command example of the old
> README (from the VBF-tuned version) used e.g. `--units 128,128,256,256,256,128,128 --l2-norm 500
> --dropout-rate 0.3`, together with set names that no longer exist.

Events are split into 5 folds by `event % 5`: the model of fold *f* is trained (and validated) on the other four folds
and never sees events of fold *f*. Within each class, signal-like samples (HH, single H) are drawn equally often and
backgrounds proportionally to their expected yield; all classes contribute equally to each batch.

At the beginning, a table of all samples with their number of training and validation events, expected yield and batch
weight is printed. The loaded inputs are cached in `$TN_DATA_DIR/training_cache` and reused by trainings with identical
data settings (samples, selection, inputs, fold and seed), which then skip the loading.

The output directory `$TN_STORE_DIR/Training/<version>/<model_name>/` contains the model (TF SavedModel and
`model.keras`), `meta.json` (inputs, samples, batch weights, selection, hyperparameters, final validation metrics), the
training history and validation plots: one-vs-rest ROC curves (`roc.png`), confusion matrices normalized per row and
column, the output distribution of every node split by true class (`output_<class>.png`) and the loss (`loss.png`).
All validation plots use the full validation set, weighted to the class composition seen in training.

Ensembles over seeds, for all folds:

```shell
law run ExportEnsembleWrapper --version <version> --folds 0,1,2,3,4 --seeds 1,2,3,4,5
```


## Tau regression

The tau regression network (`train_regression.py`, `tasks/reg_training.py`) is still the Run2 version and is disabled
in `law.cfg`. Until it is ported to Run3, the regressed quantities contained in the skims are used. Once Run3 models are
available, they can be added to `regression_sets` in `config.py` and used as a pre-network via `--regression-set`.
