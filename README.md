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
| `TN_TRAINING_CACHE_DIR` | training data cache, shared by all trainings and batch jobs (default: `$TN_DATA_DIR/training_cache`) |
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
scripts/plot_outputs.py       re-binning of an output node (e.g. with the datacard bin edges) and yield tables
scripts/compare_official_score.py  official network score vs ours on the held-out fold, for models trained before
scripts/publish_training.py   publish the plots of trainings on the personal website (pages in web/)
scripts/condor/               submission of training campaigns to HTCondor (submit.py, job_helper.py, campaigns/)
tautaunn/
    config.py                 eras, samples, labels, features, selections, LBN and regression settings
    util.py                   sample loading and normalization, dynamic columns, helpers
    train_combined.py         classifier training (data loading, weighting, model, fit, plots, saving)
    official_comparison.py    comparison with the official network score (training outputs and script)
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
  - `singleH2024_res1b+res2b_noHbb_train`: the same without the H→bb single Higgs samples,
  - `singleH2024_res1b_train`, `singleH2024_res2b_train`: a single category,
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
after the selection there). Full trainings should therefore not be run on (shared) lxplus login nodes, but on HTCondor
(see below).


## Training

A single training (one fold, one seed) with the default settings:

```shell
law run Training --version <version> --fold 0 --seed 1
```

The defaults correspond to the configuration above (`--sample-set singleH2024_res1b+res2b_train`,
`--label-set multi4_singleH`, `--selection-set baseline`, `--cont-feature-set run3_v1`, `--cat-feature-set run3_v1`,
`--lbn-set run3_v1`, no tau regression pre-network) and to the hyperparameters of the v1 trainings:
`--units 128,128,256,256,256,128,128 --connection-type dense --activation elu --embedding-output-dim 10 --batch-norm
--l2-norm 500 --dropout-rate 0.3 --batch-size 4096 --optimizer adamw --learning-rate 1e-3`, with a validation every
500 batches (`--validate-every`). Trainings end by early stopping; `--max-epochs` (default 10000, an "epoch" being one
validation step) only caps them, the v1 trainings used `--max-epochs 100`. Any of them can be changed on the command
line; see `law run Training --help`.

Events are split into 5 folds by `event % 5`. The model of fold *f* uses the other four folds, of which a random 25%
is the validation set (learning rate halving after 10 and early stopping after 50 validations without improvement,
`--learning-rate-patience`, `--early-stopping-patience`; a validation every `--validate-every 500` batches). Fold *f*
itself is the **held-out fold**: it is used neither for the training nor for the model selection, and all final plots
are made on it. Within each class, the HH samples (kl benchmarks) are drawn equally often and all other samples
proportionally to their expected yield (`equal_weight_labels` in `train_combined.py`); all classes contribute equally
to each batch.

At the beginning, a table of all samples with their number of training, validation and held-out events, expected
yield and batch weight is printed. The loaded inputs are cached in `$TN_DATA_DIR/training_cache` (`alldata_<hash>.pkl`)
and reused by trainings with identical data settings (samples, selection, inputs, fold and seed), which then skip the
loading.

The output directory `$TN_STORE_DIR/Training/<version>/<model_name>/` contains:

- the model (TF SavedModel and `model.keras`) and `meta.json` (inputs, samples with their event counts and yields, batch
  weights, selection, hyperparameters, final metrics on the validation set and on the held-out fold),
- `training_history.json` and `loss.png`,
- plots on the held-out fold, weighted to the class composition seen in training: one-vs-rest ROC curves (`roc.png`),
  confusion matrices normalized per row and column, the output distribution of every node split by true class
  (`output_<class>.png`, 40 bins),
- `validation_predictions.npz` and `heldout_predictions.npz`: per event the scores, true class, sample, composition
  weight (`w_comp`) and expected events (`w_phys`), for the re-binning below,
- `heldout_categories/<category>_<channel>/` for res1b/res2b x etau/mutau/tautau: the held-out predictions of that
  category and channel (`w_phys` from the per-event generator and pileup weights), a `meta.json` marking the channel
  and the `output_<class>.png` plots, plus `HH_node_comparison_{shapes,expected}.png` with the HH node in all six.
  Boosted 𝛕𝛕 (pairType 6) is not part of the split. For trainings on other categories (e.g. baseline_bResolved), the
  held-out fold of the same samples in res1b and res2b is loaded in addition (the fold depends only on the event
  number, so these events are unseen as well) and cached in `heldout_extra_<hash>.pkl`; the categories are set by
  `heldout_eval_categories` in `train_combined.py`.
- `official_comparison/`: our HH score compared with the official network score stored in the skims
  (`dnn_HHbbtt_HH/TT/DY`) on the same held-out events, i.e. those of `heldout_categories/`: both HH scores per true
  class (`HH_score_<class>.png`, `HH_score_all.png`), our score against the official one (`HH_score_2d_<class>.png`),
  the confusion matrix of the official network made as ours (`confusion_matrix_official_{row,col}_normalized.png`,
  true classes x HH/TT/DY) and `summary.txt` (correlation of the two scores, background left at fixed signal
  efficiencies for each score and a 50/50 mix, the confusion matrix as numbers), inclusive and per category and
  channel in `<category>_<channel>/` (code in `tautaunn/official_comparison.py`). The official columns are read with
  the others; skip with `--skip-official-comparison` for skims without them. For models trained before, the same
  outputs come from `scripts/compare_official_score.py <model_dir>`.

**Re-binning.** `scripts/plot_outputs.py` (numpy and matplotlib only) bins one node with given edges, or with the bin
edges of the prefit datacards for a category and channel (`--preset`), prints the content of every bin per class for
the composition weights, the expected events (HH: SM point kl=1 only) and the raw counts, with the percentages of the
last `--detail-bins` bins, and saves `output_<node>_rebinned_{comp,phys}_<preset>.png` next to the npz:

```shell
python scripts/plot_outputs.py <model_dir>/heldout_categories/res2b_tautau/heldout_predictions.npz \
    --preset 2024_res2b_tautau --detail-bins 3
```

Keep in mind that the held-out fold is a fifth of the events, so each MC event carries a large expected yield in the
tables (e.g. several DY events); empty background bins at high scores are mostly limited by MC statistics.

**Website.** `python scripts/publish_training.py --version <version>` copies the plots, `meta.json` and the history of
all trainings of a version to the personal website (`/eos/user/g/gcividin/www/tautauNN_training/`).

**Ensembles.** `ExportEnsemble` averages the models of several **seeds** of one fold (SavedModel, `model.keras` and a
frozen graph `frozen.pb` for C++); `ExportEnsembleWrapper` makes one ensemble per fold. Which fold's ensemble scores an
event (`event % 5`) is up to the application. Hyperparameters that the trainings changed from the defaults must be
given again (otherwise the task looks for other model names), and missing trainings are run first. The defaults are `--seeds 1:6` and
`--folds 0:5`, i.e. 25 trainings, so always give both explicitly:

```shell
law run ExportEnsembleWrapper --version <version> --folds 0,1,2,3,4 --seeds 1,2,3,4,5 [<changed hyperparameters>]
```

> **Note:** the model name encodes the layer widths only as `<number of layers>x<first width>` (e.g. `LU7x128` for
> `128,128,256,256,256,128,128`), so trainings that differ only in the other widths get the same name: use different
> versions for them.


## Training on HTCondor

Campaigns of trainings are submitted with `scripts/condor/submit.py` as one HTCondor DAG, on lxplus from the checkout
after `source setup.sh`. A campaign is a JSON file with parameters common to all trainings, optional resources and one
entry per training (its version and the parameters that differ); parameter names are the ones of
`law run Training --help` with underscores:

```json
{
    "common": {"sample_set": "singleH2024_res1b+res2b_train", "selection_set": "baseline"},
    "condor": {"memory_gb": 16, "max_runtime_h": 12, "gpu": false},
    "trainings": [
        {"version": "v2_fold0", "fold": 0},
        {"version": "v2_fold0_lr3e-3", "fold": 0, "learning_rate": 0.003},
        {"version": "v2_bres_fold0", "fold": 0, "sample_set": "singleH2024_baseline_bresolved_train",
         "condor": {"memory_gb": 30}},
        {"version": "v2_ensemble", "folds": [0, 1, 2, 3, 4], "seeds": [1, 2, 3, 4, 5]}
    ]
}
```

```shell
python scripts/condor/submit.py scripts/condor/campaigns/<campaign>.json --dry-run   # check, write the job files
python scripts/condor/submit.py scripts/condor/campaigns/<campaign>.json             # submit
condor_q -dag -nobatch
```

- An entry with `folds` and/or `seeds` expands into one training per fold and seed with the same version, as needed
  by `ExportEnsembleWrapper` (the last entry above = 25 trainings, see `campaigns/example_ensemble.json`).
- Every training is parsed by law before the submission: unknown parameters or values stop the submission, and
  trainings whose output exists already are skipped.
- The code is frozen: a snapshot of the checkout is sent to every job, so the code can be edited (or synced) while jobs
  are queued or running.
- Trainings that read the same samples (sample set, selection, inputs; any fold, seed or hyperparameters) share the
  caches in `$TN_TRAINING_CACHE_DIR` (default `data/training_cache` on EOS). One prepare job per such group
  (`scripts/condor/job_helper.py prepare`) loads the samples from ROOT and caches them first, including the res1b/res2b
  held-out events of trainings on other categories, and the trainings of the group follow once it is done. With `--no-prepare`, the trainings load the data themselves (only sensible when
  the caches exist).
- Resources: `memory_gb` per job (campaign default or per training); CERN batch enforces about 3 GB per core, so
  `request_cpus = ceil(memory / 3 GB)` and the TensorFlow threads follow it. Measured peaks: ~13 GB for res1b+res2b,
  20-27 GB for baseline_bResolved. `"gpu": true` requests one GPU per training job.
- A training job only succeeds if the model was written; failed nodes are retried once.
- Outputs go to the normal store (`$TN_STORE_DIR/Training/<version>/`); job files and logs to
  `~/tn_condor/<campaign>/` on AFS (`logs/<version>__f<fold>_s<seed>.{out,err,log}`, `<campaign>.dag.dagman.out`). The job files of
  a dry run are simply rewritten by the next call; a campaign that was submitted is only submitted again with
  `--force` (e.g. after failures: the trainings that are done are skipped, the logs are kept).

`campaigns/smoke.json` is a technical test (two short trainings on `smoketest2024_res2b` sharing one prepare job).


## Tutorial: from trainings to ensembles

A full set of models is one ensemble per fold, each the average of several seeds: 5 folds x 5 seeds = 25 trainings
on HTCondor, then the export on lxplus. The steps below use the version `v2_ensemble`; replace it by your own.

**1. Environment** (on lxplus, every new shell; only needed to submit and to export, not while jobs run):

```shell
cd /eos/user/g/gcividin/tautauNN
source setup.sh
```

**2. Optional: quick tests.** Check a new sample set's inputs, and run a short training directly on lxplus (~10 min,
~2 GB) or the condor chain end to end (`campaigns/smoke.json`, ~15 min):

```shell
python scripts/validate_inputs.py --sample-set <sample set>
law run Training --version smoketest --sample-set smoketest2024_res2b --max-epochs 2 --validate-every 50
python scripts/condor/submit.py scripts/condor/campaigns/smoke.json
```

Full trainings (13-27 GB, hours) do not belong on login nodes.

**3. Campaign file** `scripts/condor/campaigns/v2_ensemble.json` (template: `campaigns/example_ensemble.json`). Give
only what differs from the defaults of `law run Training --help`, with underscores:

```json
{
    "common": {"sample_set": "singleH2024_res1b+res2b_train", "selection_set": "baseline"},
    "condor": {"memory_gb": 16, "max_runtime_h": 12},
    "trainings": [{"version": "v2_ensemble", "folds": [0, 1, 2, 3, 4], "seeds": [1, 2, 3, 4, 5]}]
}
```

**4. Check, then submit.** The dry run validates every training with law (a misspelt parameter or sample set stops
it) and lists the jobs: here 25 trainings in one dataset group, so one prepare job.

```shell
python scripts/condor/submit.py scripts/condor/campaigns/v2_ensemble.json --dry-run
python scripts/condor/submit.py scripts/condor/campaigns/v2_ensemble.json
```

The lxplus session can be closed after the submission: the DAG runs in the batch system, with a frozen copy of the
code and your renewed Kerberos credentials.

**5. Follow** (from any lxplus node, no `setup.sh` needed):

```shell
condor_q -dag -nobatch
tail ~/tn_condor/v2_ensemble/v2_ensemble.dag.dagman.out        # ends with "EXITING WITH STATUS 0"
less ~/tn_condor/v2_ensemble/logs/v2_ensemble__f0_s1.out       # one job's output
grep -E "return value|Memory \(MB\)" ~/tn_condor/v2_ensemble/logs/*.log
```

If jobs failed (e.g. out of memory: raise `memory_gb`), fix the cause and run `submit.py` again with `--force`: the
finished trainings are skipped. `condor_rm <DAG cluster id>` stops a whole campaign.

**6. Look at the trainings.** Each model is in `$TN_STORE_DIR/Training/v2_ensemble/<model>/` as soon as its job ends
(see [Training](#training) for the files). Re-binning with the datacard edges for the six categories:

```shell
M=$TN_STORE_DIR/Training/v2_ensemble/<model>
for c in res1b res2b; do for ch in etau mutau tautau; do
    python scripts/plot_outputs.py $M/heldout_categories/${c}_${ch}/heldout_predictions.npz \
        --preset 2024_${c}_${ch} --detail-bins 3
done; done
python scripts/publish_training.py --version v2_ensemble     # website
```

**7. Check that all trainings exist** before exporting. `--print-status 2` runs nothing; every `Training` line must say
`existent`, otherwise the export would run the missing trainings on the login node:

```shell
law run ExportEnsembleWrapper --version v2_ensemble --folds 0,1,2,3,4 --seeds 1,2,3,4,5 --print-status 2
```

**8. Export** on lxplus (a few minutes per fold). `ExportEnsemble` averages the seeds of **one** fold,
`ExportEnsembleWrapper` does it for every fold:

```shell
law run ExportEnsemble --version v2_ensemble --fold 0 --seeds 1,2,3,4,5                 # one fold
law run ExportEnsembleWrapper --version v2_ensemble --folds 0,1,2,3,4 --seeds 1,2,3,4,5 # all folds
```

Repeat every setting that the campaign changed from the defaults (e.g. `--sample-set ... --learning-rate 0.003`),
otherwise the tasks look for other model names; always give `--folds` and `--seeds` (defaults `0:5` and `1:6`).

**9. Use.** The ensembles are in `$TN_STORE_DIR/ExportEnsemble/v2_ensemble/<model ending FI<f>_SDx5>/`: SavedModel and
`model.keras` (inputs `cont_input`, `cat_input`, 5 softmax outputs) and `frozen.pb` for C++. Score each event with the
ensemble of its own fold, `event % 5`, so that no event is scored by a network that saw it in training.

**Pitfalls**

- law skips a training whose output exists and does not notice code changes: retrain with new code under a new version.
- Model names keep only `<layers>x<first width>` of `--units`: trainings that differ only in other widths need
  different versions.
- Empty background bins at high scores in the held-out tables are mostly MC statistics (the held-out fold is a fifth
  of the events).
- Long interactive work on lxplus belongs in `tmux` on a fixed node (e.g. `lxplus983`), not on the `lxplus` alias.


## Tau regression

The tau regression network (`train_regression.py`, `tasks/reg_training.py`) is still the Run2 version and is disabled
in `law.cfg`. Until it is ported to Run3, the regressed quantities contained in the skims are used. Once Run3 models are
available, they can be added to `regression_sets` in `config.py` and used as a pre-network via `--regression-set`.
