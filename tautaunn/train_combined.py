# coding: utf-8

from __future__ import annotations

import os
import re
import json
import time
import pickle
import shutil
import hashlib
from collections import defaultdict
from getpass import getuser
from copy import deepcopy
from dataclasses import replace
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
import seaborn as sns

import numpy as np
import tensorflow as tf
from law.util import human_duration
from tabulate import tabulate

from tautaunn.multi_dataset import MultiDataset
from tautaunn.tf_util import (
    get_device, ClassificationModelWithValidationBuffers, L2Metric, ReduceLRAndStop, CycleLR, EmbeddingEncoder,
    LivePlotWriter, FadeInLayer,
)
from tautaunn.util import (
    load_sample_root, calc_new_columns, create_model_name, transform_data_dir_cache, get_indices, atomic_pickle_dump,
)
from tautaunn.config import (
    Sample, activation_settings, dynamic_columns, embedding_expected_inputs, regression_sets, cont_feature_sets,
    cat_feature_sets, lbn_sets, sample_sets, label_sets, expand_samples, skim_dirs, precounter_dirs,
    precounter_versions, luminosities, cross_sections,
)
from tautaunn.lbn import LBNLayer, LBNInputSelection
from tautaunn.score_ratio import score_ratio_table, format_score_ratio_table, format_ratio
from tautaunn.official_comparison import OFFICIAL_NODES, compare_official_eval_sets

this_dir = os.path.dirname(os.path.realpath(__file__))

# whether to use a gpu
use_gpu: bool = True
# forces deterministic behavior on gpus, which can be slower, but it is observed on some gpus that weird numeric effects
# can occur (e.g. all batches are fine, and then one batch leads to a tensor being randomly transposed, or operations
# not being applied at all), and whether the flag is needed or not might also depend on the tf and cuda version
deterministic_ops: bool = True
# run in eager mode (for proper debugging, also consider decorating methods in question with @util.debug_layer)
eager_mode: bool = False
# whether to jit compile via xla (not working on GPU right now)
jit_compile: bool = False
# limit the cpu to a reduced number of threads
limit_cpus: bool | int = False
# profile the training
run_profiler: bool = False
# data directories per year
data_dirs: dict[str, str] = dict(skim_dirs)
# cache dir for data
cache_dir: str | None = os.path.join(os.environ["TN_DATA_DIR"], "cache")
# where tensorboard logs should be written
tensorboard_dir: str | None = os.getenv("TN_TENSORBOARD_DIR", os.path.join(os.environ["TN_DATA_DIR"], "tensorboard"))
# model save dir
model_dir: str = os.getenv("TN_MODEL_DIR", os.path.join(this_dir, "models"))
# fallback model save dir (in case kerberos permissions were lost in the meantime)
model_fallback_dir: str | None = f"/tmp/{getuser()}/models"

# apply settings
device = get_device(device="gpu" if use_gpu else "cpu", num_device=0)
if use_gpu and "gpu" not in device._device_name.lower():
    use_gpu = False
if use_gpu and deterministic_ops:
    tf.config.experimental.enable_op_determinism()
if limit_cpus:
    tf.config.threading.set_intra_op_parallelism_threads(int(limit_cpus))
    tf.config.threading.set_inter_op_parallelism_threads(int(limit_cpus))
if eager_mode:
    # note: running the following with False would still trigger partial eager mode in keras
    tf.config.run_functions_eagerly(eager_mode)

def train(
    model_name: str | None = None,
    model_prefix: str = "hbt",
    model_suffix: str = "",
    data_dirs: dict[str, str] = data_dirs,
    cache_dir: str | None = cache_dir,
    tensorboard_dir: str | None = tensorboard_dir,
    tensorboard_version: str | None = None,
    clear_existing_tensorboard: bool = True,
    model_dir: str = model_dir,
    model_fallback_dir: str | None = model_fallback_dir,
    samples: list[Sample] = sample_sets["singleH2024_baseline_bresolved__noHbb_train"],
    # names of classes
    class_names: dict[int, str] = {
        label: data["name"] for label, data in label_sets["multi4_singleH"].items()
    },
    # additional columns to load
    extra_columns: list[str] = [
        "event", "genWeight", "puWeight",
    ],
    # labels whose samples are drawn equally often within the class (instead of proportionally to their yield)
    equal_weight_labels: list[int] = [0],
    # optional selections to apply before training (None to use the skim categories as they are)
    selections: str | list[str] | dict[str, list[str]] | None = None,
    # categorical input features for the network
    cat_input_names: list[str] = cat_feature_sets["run3_v1"],
    # continuous input features to the network
    cont_input_names: list[str] = cont_feature_sets["run3_v1"],
    # number of layers and units
    units: list[int] = [128, 128, 256, 256, 256, 128, 128],
    # connection type, "fcn", "res", or "dense"
    connection_type: str = "dense",
    # dimension of the embedding layer output will be embedding_output_dim x len(cat_input_names)
    embedding_output_dim: int = 10,
    # activation function after each hidden layer
    activation: str = "elu",
    # scale for the l2 loss term (which is already normalized to the number of weights)
    l2_norm: float = 500.0,
    # dropout percentage
    dropout_rate: float = 0.3,
    # batch norm between layers
    batch_norm: bool = True,
    # batch size
    batch_size: int = 4096,
    # validation batch size, when 0, use the same as batch_size
    validation_batch_size: int = 0,
    # name of the optimizer to use
    optimizer: str = "adamw",
    # learning rate to start with
    learning_rate: float = 1e-3,
    # half the learning rate if the validation loss hasn't improved in this many validation steps
    learning_rate_patience: int = 10,
    # stop training if the validation loss hasn't improved since this many validation steps
    early_stopping_patience: int = 50,
    # whether or not to use cyclical learning rate with default settings
    cycle_lr: bool = False,
    # maximum number of epochs to even cap early stopping
    max_epochs: int = 10000,
    # how frequently to calulcate the validation loss
    validate_every: int = 500,
    # add the year of the sample as a categorical input
    parameterize_year: bool = False,
    # the name of a regression config set to use
    regression_set: str | None = None,
    # the name of the lbn set to use
    lbn_set: str | None = "run3_v1",
    # number of folds
    n_folds: int = 5,
    # categories in which the held-out fold is evaluated per channel at the end (heldout_categories/, for
    # scripts/plot_outputs.py --preset); training samples of other categories (e.g. baseline_bResolved) are additionally
    # loaded in these categories, held-out fold only (cached separately); None to split by the training categories
    heldout_eval_categories: list[str] | None = ["res1b", "res2b"],
    # (low, high): for the HH node and each true class, N(score >= high) / N(score >= low) on the held-out fold,
    # written to HH_score_ratio.txt (general and per category x channel) and to meta.json (result_heldout)
    score_ratio_thresholds: tuple[float, float] = (0.75, 0.99),
    # number of the fold to train for
    fold_index: int = 0,
    # fraction of events to use for validation, relative to number of events in the training folds
    validation_fraction: float = 0.25,
    # seed for random number generators, if None, uses fold_index + 1
    seed: int | None = None,
    # whether to skip shap plot production (slow, computed on a subset of validation events)
    skip_shap_plots: bool = True,
    # number of validation events to use for the shap plots
    n_shap_events: int = 2000,
    # whether to plot loss
    plot_loss: bool = True,
    # whether to plot ROC curve
    plot_roc: bool = True,
    # whether to plot confusion matrix
    plot_cm: bool = True,
    # whether to compare the HH score with the official network score stored in the skims (OFFICIAL_NODES, read in
    # addition, so the skims must have them) on the held-out fold, written to <model>/official_comparison/
    compare_official: bool = True,
    # whether to save history
    save_history: bool = True,
    # additional information stored in meta.json under "task" (e.g. names of the sets used by the law task)
    extra_meta: dict[str, Any] | None = None,
    # only load the data and write the caches (training cache and held-out evaluation cache), then return None;
    # used by the prepare jobs of scripts/condor/submit.py
    cache_only: bool = False,
) -> tuple[tf.keras.Model, str] | None:
    # expand sample patterns (e.g. "TTto*") into one sample per skim directory
    samples = expand_samples(samples, skim_dirs=data_dirs)

    # some checks
    assert units
    if any(sample.label is None for sample in samples):
        raise ValueError("all training samples must have a class label")
    unique_labels = {sample.label for sample in samples}
    n_classes: int = len(unique_labels)
    assert n_classes > 1
    if unique_labels != set(range(n_classes)):
        raise ValueError(f"class labels must be contiguous and start at 0, got {sorted(unique_labels)}")
    if set(class_names) != unique_labels:
        raise ValueError(
            f"class_names keys {sorted(class_names)} do not match sample labels {sorted(unique_labels)}"
        )
    ordered_class_names = [class_names[label] for label in range(n_classes)]
    assert "year" not in cat_input_names
    assert 0 <= fold_index < n_folds
    assert 0 < validation_fraction < 1
    assert optimizer in ["adam", "adamw"]
    assert len(samples) == len(set(samples))
    assert all(sample.year in data_dirs for sample in samples)
    regression_cfg = regression_sets[regression_set] if regression_set else None
    if regression_cfg:
        assert fold_index in regression_cfg.model_files
        assert os.path.exists(regression_cfg.model_files[fold_index])
        reg_cont_input_names = list(cont_feature_sets[regression_cfg.cont_feature_set])
        reg_cat_input_names = list(cat_feature_sets[regression_cfg.cat_feature_set])
        assert "year" not in reg_cat_input_names
    lbn_cfg = lbn_sets[lbn_set] if lbn_set else None

    # combined parametrization decisions
    parameterize_year_any = parameterize_year or bool(regression_cfg and regression_cfg.parameterize_year)

    # conditionally change arguments
    if seed is None:
        seed = fold_index + 1

    # copy mutables to avoid side effects
    samples = deepcopy(samples)
    class_names = deepcopy(class_names)
    extra_columns = deepcopy(extra_columns)
    selections = deepcopy(selections)
    cat_input_names = deepcopy(cat_input_names)
    cont_input_names = deepcopy(cont_input_names)
    units = deepcopy(units)

    # construct a model name
    model_name = create_model_name(
        model_name=model_name,
        model_prefix=model_prefix,
        model_suffix=model_suffix,
        embedding_output_dim=embedding_output_dim,
        units=units,
        connection_type=connection_type,
        activation=activation,
        batch_norm=batch_norm,
        l2_norm=l2_norm,
        dropout_rate=dropout_rate,
        batch_size=batch_size,
        learning_rate=learning_rate,
        cycle_lr=cycle_lr,
        optimizer=optimizer,
        parameterize_year=parameterize_year,
        regression_set=regression_set,
        lbn_set=lbn_set,
        fold_index=fold_index,
        seed=seed,
    )

    # some logs
    print(f"building and training model {model_name}")
    if cache_dir:
        print(f"using cache directory {cache_dir}")
    print("")

    # set the seed to everything (Python, NumPy, TensorFlow, Keras)
    tf.keras.utils.set_random_seed(fold_index * 100 + seed)

    # join selections int strings, mapped to years
    years = sorted(set(sample.year for sample in samples))
    if not isinstance(selections, dict):
        selections = {year: selections for year in years}
    for year, _selections in selections.items():
        if isinstance(_selections, list):
            _selections = " & ".join(map("({})".format, _selections)) if _selections else None
        selections[year] = _selections or None
    if (uncovered_years := set(years) - set(selections)):
        raise ValueError(f"selections for years {uncovered_years} are missing")

    # extend input names by that of regression and lbn
    combined_cont_input_names = list(cont_input_names)
    combined_cat_input_names = list(cat_input_names)
    if regression_cfg:
        for name in reg_cont_input_names:
            if name not in combined_cont_input_names:
                combined_cont_input_names.append(name)
        for name in reg_cat_input_names:
            if name not in combined_cat_input_names:
                combined_cat_input_names.append(name)
    if lbn_cfg:
        for name in lbn_cfg.input_features:
            if name and name not in combined_cont_input_names:
                combined_cont_input_names.append(name)
    # check for duplicates
    assert len(combined_cont_input_names) == len(set(combined_cont_input_names))
    assert len(combined_cat_input_names) == len(set(combined_cat_input_names))

    # determine which columns to read
    columns_to_read = set()
    for name in combined_cont_input_names + combined_cat_input_names:
        columns_to_read.add(name)
    # column names in selections strings
    for selection_str in selections.values():
        if selection_str:
            columns_to_read |= set(re.findall(r"[a-zA-Z_][\w_]*", selection_str))
    # extra columns
    columns_to_read |= set(extra_columns)
    # official network scores, only kept for the held-out fold (not inputs of the network)
    if compare_official:
        columns_to_read |= set(OFFICIAL_NODES)
    # expand dynamic columns, keeping track of those that are needed
    all_dyn_names = set(dynamic_columns)
    dyn_names = set()
    while (to_expand := columns_to_read & all_dyn_names):
        for name in to_expand:
            columns_to_read |= set(dynamic_columns[name][0])
        columns_to_read -= to_expand
        dyn_names |= to_expand

    # order dynamic columns to be added
    all_dyn_names = list(dynamic_columns)
    dyn_names = sorted(dyn_names, key=all_dyn_names.index)

    # lists for collection data to be forwarded into the MultiDataset
    cont_inputs_train, cont_inputs_valid = [], []
    cat_inputs_train, cat_inputs_valid = [], []
    labels_train, labels_valid = [], []
    event_weights_train, event_weights_valid = [], []
    # held-out fold (event % n_folds == fold_index): never used in the training, only for the final outputs
    cont_inputs_heldout, cat_inputs_heldout, labels_heldout, event_weights_heldout = [], [], [], []
    # per-event genWeight * puWeight of the held-out fold, for the expected events per category and channel (None when
    # loaded from a cache written before they were stored, then the sample yield is shared uniformly among its events)
    phys_event_weights_heldout: list[np.ndarray] | None = []
    # official network scores (OFFICIAL_NODES) of the held-out fold, per sample (None when not compared)
    official_heldout: list[np.ndarray] | None = [] if compare_official else None

    # keep track of yield factors per sample key
    yield_factors: dict[str, float] = {}

    # keys of samples that were actually loaded, in the same order as the data lists above
    loaded_sample_keys: list[str] = []

    # prepare fold indices to use
    train_fold_indices: list[int] = [i for i in range(n_folds) if i != fold_index]

    # helper to flatten rec arrays
    flatten_rec = lambda r, t: r.astype([(n, t) for n in r.dtype.names], copy=False).view(t).reshape((-1, len(r.dtype)))

    # check if data is cached
    data_is_cached = False
    if cache_dir:
        cache_key = [
            "v4",  # bump to invalidate existing caches after format changes
            # loss weights are applied after loading, so they are not part of the cache (unit weights give the same
            # key as caches written before, when the loss weight was stored in the cache)
            tuple(replace(sample, loss_weight=1.0).hash_values for sample in samples),
            tuple(precounter_versions[year] for year in sorted(years)),
            tuple(luminosities[year] for year in sorted(years)),
            sorted(cross_sections.items()),
            tuple(transform_data_dir_cache(data_dirs[year]) for year in sorted(years)),
            tuple(str(selections[year]) for year in sorted(years)),
            sorted(columns_to_read),
            combined_cont_input_names,
            combined_cat_input_names,
            n_classes,
            parameterize_year_any,
            n_folds,
            fold_index,
            validation_fraction,
            seed,
        ]
        cache_hash = hashlib.sha256(str(cache_key).encode("utf-8")).hexdigest()[:10]
        cache_file = os.path.join(cache_dir, f"alldata_{cache_hash}.pkl")
        data_is_cached = os.path.exists(cache_file)

    if data_is_cached:
        # read data from cache
        print(f"loading all data from {cache_file}")
        with open(cache_file, "rb") as f:
            cache_data = pickle.load(f)
            (
                cont_inputs_train,
                cont_inputs_valid,
                cat_inputs_train,
                cat_inputs_valid,
                labels_train,
                labels_valid,
                event_weights_train,
                event_weights_valid,
                yield_factors,
                loaded_sample_keys,
                cont_inputs_heldout,
                cat_inputs_heldout,
                labels_heldout,
                event_weights_heldout,
            ) = cache_data[:14]
            # optional item, missing in caches written before
            phys_event_weights_heldout = cache_data[14] if len(cache_data) > 14 else None
            # optional item, missing in caches written before (the cache key contains the columns to read, so a cache
            # of a training with compare_official always has it)
            official_heldout = cache_data[15] if len(cache_data) > 15 else None
            if phys_event_weights_heldout is None:
                print("cache has no per-event weights of the held-out fold, the expected events per category and "
                      "channel share each sample yield uniformly among its held-out events")
            del cache_data

    else:
        print(f"dataset is not cached, loading samples to write {cache_file}")

        # loop through samples
        for sample in samples:
            rec = load_sample_root(
                data_dirs[sample.year],
                precounter_dirs[sample.year],
                sample,
                list(columns_to_read),
                selections[sample.year],
                cache_dir=cache_dir,
            )
            n_events = len(rec)

            # add dynamic columns
            rec = calc_new_columns(rec, {name: dynamic_columns[name] for name in dyn_names})

            # prepare arrays
            cont_inputs = flatten_rec(rec[combined_cont_input_names], np.float32)
            cat_inputs = flatten_rec(rec[combined_cat_input_names], np.int32)
            labels = np.zeros((n_events, n_classes), dtype=np.float32)
            labels[:, sample.label] = 1

            # categorical values that the embedding does not know would silently be mapped to a zero vector
            for i, name in enumerate(combined_cat_input_names):
                unknown = set(np.unique(cat_inputs[:, i]).tolist()) - set(embedding_expected_inputs[name])
                if unknown:
                    raise ValueError(
                        f"categorical input '{name}' of sample {sample.key} has values {sorted(unknown)} that are not "
                        "listed in config.embedding_expected_inputs",
                    )
            # non-finite continuous values would spoil the input normalization
            if (n_nonfinite := int((~np.isfinite(cont_inputs)).sum())):
                bad = [combined_cont_input_names[i] for i in np.where((~np.isfinite(cont_inputs)).any(axis=0))[0]]
                raise ValueError(f"{n_nonfinite} non-finite continuous input value(s) in sample {sample.key}: {bad}")

            # add the year if requested
            if parameterize_year_any:
                cat_inputs = np.append(
                    cat_inputs,
                    (np.ones(n_events, dtype=np.int32) * sample.year_flag)[:, None],
                    axis=1,
                )

            # lookup all number of events used during training using event number and fold indices
            last_digit = rec["event"].astype(np.int64) % n_folds
            all_train_indices = np.where(np.any(last_digit[..., None] == train_fold_indices, axis=1))[0]
            # randomly split according to validation_fraction into actual training and validation indices
            val_frac_set = validation_fraction
            if len(all_train_indices) < 2:
                print(f"WARNING: skipping sample {sample.key} with only {len(all_train_indices)} training event(s)")
                continue
            if len(all_train_indices) < 4:
                val_frac_set = 0.5
            valid_indices = np.random.choice(
                all_train_indices,
                size=int(len(all_train_indices) *  val_frac_set),
                replace=False,
            )
            train_indices = np.setdiff1d(all_train_indices, valid_indices)

            # fill dataset lists
            cont_inputs_train.append(cont_inputs[train_indices])
            cont_inputs_valid.append(cont_inputs[valid_indices])

            cat_inputs_train.append(cat_inputs[train_indices])
            cat_inputs_valid.append(cat_inputs[valid_indices])

            labels_train.append(labels[train_indices])
            labels_valid.append(labels[valid_indices])

            event_weights = np.ones(len(rec), dtype="float32")
            event_weights_train.append(event_weights[train_indices][..., None])
            event_weights_valid.append(event_weights[valid_indices][..., None])

            # held-out fold, kept for the final outputs (may be empty for very small samples)
            heldout_indices = np.where(last_digit == fold_index)[0]
            cont_inputs_heldout.append(cont_inputs[heldout_indices])
            cat_inputs_heldout.append(cat_inputs[heldout_indices])
            labels_heldout.append(labels[heldout_indices])
            event_weights_heldout.append(event_weights[heldout_indices][..., None])
            phys_event_weights_heldout.append(
                (rec["puWeight"].astype(np.float64) * rec["genWeight"].astype(np.float64))[heldout_indices],
            )
            if official_heldout is not None:
                official_heldout.append(flatten_rec(rec[OFFICIAL_NODES][heldout_indices], np.float32))

            # store the expected yield of the sample in this category for later use:
            # lumi * xsec * sum(selected weights) / sum(generated weights), where xsec defaults to the generator
            # cross section nweightedevents / nevents, in which case it simplifies to lumi * sum(selected) / nevents
            sum_sel = float(np.sum(rec["puWeight"].astype(np.float64) * rec["genWeight"].astype(np.float64)))
            if sample.name in cross_sections:
                xsec_norm = cross_sections[sample.name] / rec["sum_weights"][0]
            else:
                xsec_norm = 1.0 / rec["n_gen_events"][0]
            yield_factors[sample.key] = abs(luminosities[sample.year] * xsec_norm * sum_sel)
            loaded_sample_keys.append(sample.key)

        if cache_dir:
            # cache data
            print(f"caching all data to {cache_file}")
            cache_data = (
                cont_inputs_train,
                cont_inputs_valid,
                cat_inputs_train,
                cat_inputs_valid,
                labels_train,
                labels_valid,
                event_weights_train,
                event_weights_valid,
                yield_factors,
                loaded_sample_keys,
                cont_inputs_heldout,
                cat_inputs_heldout,
                labels_heldout,
                event_weights_heldout,
                phys_event_weights_heldout,
                official_heldout,
            )
            atomic_pickle_dump(cache_data, cache_file)

    # apply the loss weights of the samples (the cached event weights are 1)
    loss_weights = {sample.key: sample.loss_weight for sample in samples}
    for i, key in enumerate(loaded_sample_keys):
        if loss_weights[key] != 1.0:
            event_weights_train[i] = event_weights_train[i] * loss_weights[key]
            event_weights_valid[i] = event_weights_valid[i] * loss_weights[key]
            event_weights_heldout[i] = event_weights_heldout[i] * loss_weights[key]

    # held-out fold of the training samples in evaluation categories they were not trained in (e.g. res1b and res2b
    # for a training on baseline_bResolved); the fold only depends on the event number, so these events are unseen
    # even if they are also part of a training category; used only for the outputs per category and channel
    sample_keys_all = {sample.key for sample in samples}
    eval_extra_samples: list[tuple[Sample, str]] = []
    for sample in samples:
        if sample.key not in loaded_sample_keys:
            continue
        for category in (heldout_eval_categories or []):
            eval_sample = replace(sample, category=category)
            if category != sample.category and eval_sample.key not in sample_keys_all:
                eval_extra_samples.append((eval_sample, sample.key))
    # eval sample key -> dict with training key, category, label, yield, inputs and genWeight * puWeight per event
    heldout_extra: dict[str, dict[str, Any]] = {}
    if eval_extra_samples:
        extra_cache_file = None
        if cache_dir:
            extra_hash = hashlib.sha256(str([
                cache_key, [(replace(s, loss_weight=1.0).hash_values, k) for s, k in eval_extra_samples],
            ]).encode("utf-8")).hexdigest()[:10]
            extra_cache_file = os.path.join(cache_dir, f"heldout_extra_{extra_hash}.pkl")
        if extra_cache_file and os.path.exists(extra_cache_file):
            print(f"loading held-out events of the evaluation categories from {extra_cache_file}")
            with open(extra_cache_file, "rb") as f:
                heldout_extra = pickle.load(f)
        else:
            print(f"loading the held-out fold of {len(eval_extra_samples)} samples in the evaluation categories "
                  f"{heldout_eval_categories}")
            for eval_sample, train_key in eval_extra_samples:
                try:
                    rec = load_sample_root(
                        data_dirs[eval_sample.year],
                        precounter_dirs[eval_sample.year],
                        eval_sample,
                        list(columns_to_read),
                        selections[eval_sample.year],
                        cache_dir=cache_dir,
                    )
                except FileNotFoundError as e:
                    print(f"WARNING: no held-out evaluation of {eval_sample.key}: {e}")
                    continue
                if not len(rec):
                    continue
                rec = calc_new_columns(rec, {name: dynamic_columns[name] for name in dyn_names})
                w = rec["puWeight"].astype(np.float64) * rec["genWeight"].astype(np.float64)
                if eval_sample.name in cross_sections:
                    xsec_norm = cross_sections[eval_sample.name] / rec["sum_weights"][0]
                else:
                    xsec_norm = 1.0 / rec["n_gen_events"][0]
                held = rec["event"].astype(np.int64) % n_folds == fold_index
                cont = flatten_rec(rec[held][combined_cont_input_names], np.float32)
                cat = flatten_rec(rec[held][combined_cat_input_names], np.int32)
                if parameterize_year_any:
                    cat = np.append(cat, (np.ones(len(cat), dtype=np.int32) * eval_sample.year_flag)[:, None], axis=1)
                finite = np.isfinite(cont).all(axis=1)
                if not finite.all():
                    print(f"WARNING: dropping {int((~finite).sum())} held-out events of {eval_sample.key} with "
                          "non-finite inputs")
                heldout_extra[eval_sample.key] = {
                    "train_key": train_key,
                    "category": eval_sample.category,
                    "label": eval_sample.label,
                    "yield": abs(luminosities[eval_sample.year] * xsec_norm * float(np.sum(w))),
                    "cont": cont[finite],
                    "cat": cat[finite],
                    "phys_w": w[held][finite],
                    "official": (
                        flatten_rec(rec[held][OFFICIAL_NODES], np.float32)[finite] if compare_official else None
                    ),
                }
                del rec
            if extra_cache_file:
                print(f"caching held-out events of the evaluation categories to {extra_cache_file}")
                atomic_pickle_dump(heldout_extra, extra_cache_file)

    if cache_only:
        if not cache_dir:
            raise ValueError("cache_only requires a cache_dir")
        print("cache_only: data loaded and cached, stopping before the training")
        return None

    # compute batch weights that ensures that each class is equally represented in each batch
    # and that samples within a class are weighted according to their yield
    # (one weight per loaded sample, in the same order as the data lists; the weights of each class sum to 1)
    sample_labels = {sample.key: sample.label for sample in samples}
    loaded_per_label: dict[int, list[str]] = defaultdict(list)
    for key in loaded_sample_keys:
        loaded_per_label[sample_labels[key]].append(key)
    if (missing_labels := unique_labels - set(loaded_per_label)):
        raise Exception(f"no events loaded for classes {sorted(missing_labels)}")
    batch_weights: list[float] = []
    for key in loaded_sample_keys:
        label_keys = loaded_per_label[sample_labels[key]]
        if sample_labels[key] in equal_weight_labels:
            # draw samples equally often
            batch_weights.append(1.0 / len(label_keys))
        else:
            # draw samples according to their yield in that class
            batch_weights.append(yield_factors[key] / sum(yield_factors[k] for k in label_keys))

    # print the composition
    rows = [
        [key, sample_labels[key], len(ew_t), len(ew_v), len(ew_h), f"{yield_factors[key]:.4g}", f"{bw:.4f}", f"{loss_weights[key]:.4g}"]
        for key, ew_t, ew_v, ew_h, bw in zip(
            loaded_sample_keys, event_weights_train, event_weights_valid, event_weights_heldout, batch_weights,
        )
    ]
    print(tabulate(
        rows,
        headers=["Sample", "Label", "train", "valid", "heldout", "Yield", "Batch weight", "Loss weight"],
        tablefmt="github",
    ))

    # compute weights to be applied to validation events to resemble the batch composition seen during training
    n_events_valid = list(map(len, event_weights_valid))
    sum_events_valid = sum(n_events_valid)
    sum_batch_weights = sum(batch_weights)
    composition_weights_valid: list[float] = [
        batch_weight / len(event_weights) * sum_events_valid / sum_batch_weights
        for batch_weight, event_weights in zip(batch_weights, event_weights_valid)
    ]
    # multiply to the original weights
    for i in range(len(event_weights_valid)):
        event_weights_valid[i] = event_weights_valid[i] * composition_weights_valid[i]

    # same composition weights for the held-out fold, computed from its own event counts
    sum_events_heldout = sum(map(len, event_weights_heldout))
    for i in range(len(event_weights_heldout)):
        if len(event_weights_heldout[i]):
            event_weights_heldout[i] = event_weights_heldout[i] * (
                batch_weights[i] / len(event_weights_heldout[i]) * sum_events_heldout / sum_batch_weights
            )

    # count number of training and validation events per class
    events_per_class = {
        label: (
            int(sum(sum(labels[:, label]) for labels in labels_train)),
            int(sum(sum(labels[:, label]) for labels in labels_valid)),
            int(sum(sum(labels[:, label]) for labels in labels_heldout)),
        )
        for label in unique_labels
    }

    # indices of dnn input names
    dnn_cont_input_indices = get_indices(combined_cont_input_names, cont_input_names)
    dnn_cat_input_indices = get_indices(combined_cat_input_names, cat_input_names)

    # determine contiuous input means and variances for the dnn inputs
    dnn_input_gen = lambda: ((inp[:, dnn_cont_input_indices], bw) for inp, bw in zip(cont_inputs_train, batch_weights))
    dnn_cont_input_means = (
        np.sum(np.concatenate([inp * bw / inp.shape[0] for inp, bw in dnn_input_gen()]), axis=0) /
        sum(batch_weights)
    )
    dnn_cont_input_vars = (
        np.sum(np.concatenate([inp**2 * bw / inp.shape[0] for inp, bw in dnn_input_gen()]), axis=0) /
        sum(batch_weights)
    ) - dnn_cont_input_means**2

    # finite check
    if np.any(~np.isfinite(dnn_cont_input_means)) or np.any(~np.isfinite(dnn_cont_input_vars)):
        bad = [cont_input_names[i] for i in np.where(~np.isfinite(dnn_cont_input_means + dnn_cont_input_vars))[0]]
        raise ValueError(f"non-finite means or variances of continuous inputs: {bad}")

    # get lists of embedded feature values
    possible_cat_input_values = [deepcopy(embedding_expected_inputs[name]) for name in cat_input_names]

    # handle year
    if parameterize_year_any:
        combined_cat_input_names.append("year")
    if parameterize_year:
        cat_input_names.append("year")
        dnn_cat_input_indices.append(len(combined_cat_input_names) - 1)
        # add to possible embedding values
        possible_cat_input_values.append(embedding_expected_inputs["year"])
    if regression_cfg and regression_cfg.parameterize_year:
        reg_cat_input_names.append("year")

    with device:
        # build datasets
        dataset_train = MultiDataset(
            data=zip(zip(cont_inputs_train, cat_inputs_train, labels_train, event_weights_train), batch_weights),
            batch_size=batch_size,
            kind="train",
            seed=seed,
        )
        dataset_valid = MultiDataset(
            data=zip(zip(cont_inputs_valid, cat_inputs_valid, labels_valid, event_weights_valid), batch_weights),
            batch_size=validation_batch_size or batch_size,
            kind="valid",
            yield_valid_rest=True,
            seed=seed,
        )

        # get indices of inputs for regression pre-NN, plus additional data
        regression_data = None
        if regression_cfg:
            regression_data = {
                "model_file": regression_cfg.model_files[fold_index],
                "regression_cfg": regression_cfg,
                "reg_cont_input_indices": get_indices(combined_cont_input_names, reg_cont_input_names),
                "reg_cat_input_indices": get_indices(combined_cat_input_names, reg_cat_input_names),
            }

        # get indices of inputs for lbn, plus additional data
        lbn_data = None
        if lbn_cfg:
            lbn_input_indices = get_indices(combined_cont_input_names, lbn_cfg.input_features, allow_none=True)
            # print lbn input names for validation based on selected indices
            headers = ["e", "px", "py", "pz"]
            rows = []
            for i in range(0, len(lbn_cfg.input_features), 4):
                rows.append(["-" if j < 0 else combined_cont_input_names[j] for j in lbn_input_indices[i:i + 4]])
            if regression_cfg and regression_cfg.feed_lbn:
                rows.append(["-", "reg_nu1_px", "reg_nu1_py", "reg_nu1_pz"])
                rows.append(["-", "reg_nu2_px", "reg_nu2_py", "reg_nu2_pz"])
            print("LBN input names:")
            print(tabulate(rows, headers=headers, tablefmt="github"))
            # store data
            lbn_data = {
                "lbn_cfg": lbn_cfg,
                "lbn_cont_input_indices": lbn_input_indices,
            }

        # create the model
        model, regression_weight_range = create_model(
            dnn_cont_input_indices=dnn_cont_input_indices,
            dnn_cat_input_indices=dnn_cat_input_indices,
            regression_data=regression_data,
            lbn_data=lbn_data,
            n_classes=n_classes,
            embedding_expected_inputs=possible_cat_input_values,
            embedding_output_dim=embedding_output_dim,
            dnn_cont_input_means=dnn_cont_input_means,
            dnn_cont_input_vars=dnn_cont_input_vars,
            units=units,
            connection_type=connection_type,
            activation=activation,
            batch_norm=batch_norm,
            l2_norm=l2_norm,
            dropout_rate=dropout_rate,
        )
        if regression_cfg:
            reg_models = [layer for layer in model.layers if layer.name == "htautau_regression"]
            assert len(reg_models) == 1
            reg_model = reg_models[0]  # noqa

        # compile
        opt_cls = {
            "adam": tf.keras.optimizers.Adam,
            "adamw": tf.keras.optimizers.AdamW,
        }[optimizer]

        model.compile(
            loss="categorical_crossentropy",
            optimizer=opt_cls(
                learning_rate=learning_rate,
                jit_compile=jit_compile,
            ),
            weighted_metrics=[
                tf.keras.metrics.CategoricalCrossentropy(name="ce"),
                # tf.keras.metrics.CategoricalAccuracy(name="acc"),
            ],
            metrics=[
                L2Metric(
                    model,
                    select_layers=(lambda model: model.l2_layers["main"]),
                    name="l2",
                ),
                tf.keras.metrics.AUC(
                    num_thresholds=200,
                    curve='ROC',
                    summation_method='interpolation',
                    name="AUC",
                    thresholds=None,
                    multi_label=True,
                    num_labels=n_classes,
                    from_logits=False
                )
            ],
            jit_compile=jit_compile,
            run_eagerly=eager_mode,
        )

        # prepare the tensorboard dir
        full_tensorboard_dir = None
        if tensorboard_dir:
            full_tensorboard_dir = os.path.join(tensorboard_dir, model_name)
            if tensorboard_version:
                full_tensorboard_dir = os.path.join(full_tensorboard_dir, tensorboard_version)
            if clear_existing_tensorboard and os.path.exists(full_tensorboard_dir):
                shutil.rmtree(full_tensorboard_dir)

        class RegressionFader(tf.keras.callbacks.Callback):

            def __init__(
                self,
                model: tf.keras.Model,
                fadein: tuple[int, int],
                dense_index_start: int,
                dense_index_stop: int,
                lres_callback: ReduceLRAndStop | None = None,
                name="regression_fader",
                **kwargs,
            ) -> None:
                super().__init__(**kwargs)

                # get fade-in layers and first dense layer
                self.dense_layer = None
                self.fadein_layer = None
                self.fadein_lbn_layer = None
                for layer in model.layers:
                    if "dense_1" in layer.name and self.dense_layer is None:
                        self.dense_layer = layer
                    elif "reg_fadein" in layer.name and self.fadein_layer is None:
                        self.fadein_layer = layer
                    elif "reg_lbn_fadein" in layer.name and self.fadein_lbn_layer is None:
                        self.fadein_lbn_layer = layer

                # dense layer and fade-in layer are mandatory, lbn fade-in layer is optional
                assert self.dense_layer is not None
                assert self.fadein_layer is not None

                # store initial weights of first dense layer that connect to the regression network
                self.dense_index_start = dense_index_start
                self.dense_index_stop = dense_index_stop
                self.dense_weights_reg = self.dense_layer.kernel[self.dense_index_start:self.dense_index_stop]

                # fade-in range check (the es patience value is not needed here)
                assert fadein[0] > 0
                assert fadein[1] > 0
                self.fadein = fadein
                self.fadein_start, self.fadein_duration = self.fadein[:2]

                # store callbacks
                self.lres_callback = lres_callback

                # state
                self.name = name
                self.counter: int = 0

            @property
            def fadein_factor(self):
                return self.fadein_layer.factor

            @property
            def fadein_lbn_factor(self):
                return None if self.fadein_lbn_layer is None else self.fadein_lbn_layer.factor

            def on_test_end(self, logs: dict[str, Any] | None = None) -> None:
                self.counter += 1

                # inject initial weights
                if self.counter == self.fadein_start:
                    self.dense_layer.kernel[self.dense_index_start:self.dense_index_stop].assign(self.dense_weights_reg)
                    print(f"\n{self.name}: injected initial weights")

                    if self.lres_callback:
                        self.lres_callback._reset_best()
                        print(f"\n{self.name}: reset best state of LRES callback")

                if self.fadein_start <= self.counter < self.fadein_start + self.fadein_duration:
                    # ramp up factor
                    f = (self.counter - self.fadein_start) / self.fadein_duration
                    self.fadein_factor.assign(f)
                    if self.fadein_lbn_factor is not None:
                        self.fadein_lbn_factor.assign(f)
                    print(f"\n{self.name}: set fade-in factor to {f:.3f}")

                elif self.counter == self.fadein_start + self.fadein_duration:
                    # fix factor at 1
                    self.fadein_factor.assign(1.0)
                    if self.fadein_lbn_factor is not None:
                        self.fadein_lbn_factor.assign(1.0)
                    print(f"\n{self.name}: fix fade-in factor to 1.0")

                    if self.lres_callback:
                        self.lres_callback._reset_best()
                        print(f"\n{self.name}: reset best state of LRES callback")

        # from tautaunn.tf_util import LRFinder
        # x_train_lr_find = dataset_train.get_n_batches(500)
        # lr_callback = LRFinder(
        #     num_samples=500*batch_size,
        #     batch_size=batch_size,
        #     lr_bounds=(1e-6, 1e-2),
        #    save_dir=os.path.join(os.path.join(model_dir, model_name), "LRFinder"),
        # )
        # model.fit(x=x_train_lr_find, epochs=1, batch_size=4096, callbacks=[lr_callback])
        # lr_callback.plot_schedule()

        # callbacks
        if cycle_lr:
            lres_callback = CycleLR(
                steps_per_epoch=validate_every,
                epoch_per_cycle=50,
                policy="triangular2",
                lr_range=[5e-6, 1e-3],
                final_lr=1e-5,
                max_cycles=1,
                lr_factor=0.8,
                reduce_on_end=True,
                monitor="val_ce",
                mode="min",
                invert=False,
                es_patience=early_stopping_patience,
                verbose=2,
            )
        else:
            # learning rate dropping followed by early stopping, optionally followed by enabling fine-tuning
            lres_callback = ReduceLRAndStop(
                monitor="val_ce",
                mode="min",
                lr_patience=learning_rate_patience,
                lr_factor=0.5,  # TODO: test 0.333
                es_start_epoch=(regression_cfg.fadein[0] + regression_cfg.fadein[1]) if regression_cfg else 0,
                es_patience=early_stopping_patience,
                verbose=1,
            )

        fit_callbacks = {
            # tensorboard
            "tensorboard": tf.keras.callbacks.TensorBoard(
                log_dir=full_tensorboard_dir,
                histogram_freq=1,
                write_graph=True,
                profile_batch=(500, 1500) if run_profiler else 0,
            ) if full_tensorboard_dir else None,
            # confusion matrix and output plots
            "liveplotter": LivePlotWriter(
                log_dir=full_tensorboard_dir,
                class_names=list(class_names.values()),
                validate_every=validate_every,
            ) if full_tensorboard_dir else None,
            # lres
            "lres": lres_callback,
            # regression fader
            "reg_fader": RegressionFader(
                model=model,
                fadein=regression_cfg.fadein,
                dense_index_start=regression_weight_range[0],
                dense_index_stop=regression_weight_range[1],
                lres_callback=lres_callback,
            ) if regression_cfg and regression_cfg.fadein[0] >= 0 else None,
        }

        fit_callbacks.update({
        })

        # some logs
        model.summary()
        headers = ["Class (label)", "Total", "train", "valid", "heldout"]
        rows = []
        for (label, (n_train, n_valid, n_heldout)), class_name in zip(events_per_class.items(), class_names.values()):
            rows.append([f"{class_name} ({label})", n_train + n_valid + n_heldout, n_train, n_valid, n_heldout])
        rows.append([
            "Total",
            len(dataset_train) + len(dataset_valid) + sum_events_heldout,
            len(dataset_train),
            len(dataset_valid),
            sum_events_heldout,
        ])
        print("")
        print(tabulate(rows, headers=headers, tablefmt="github", intfmt="_"))
        print("")

        # training
        t_start = time.perf_counter()
        try:
            history = model.fit(
                x=dataset_train.create_keras_generator(input_names=["cont_input", "cat_input"]),
                validation_data=dataset_valid.create_keras_generator(input_names=["cont_input", "cat_input"]),
                shuffle=False,  # the custom generators already shuffle
                epochs=max_epochs,
                steps_per_epoch=validate_every,
                validation_freq=1,
                validation_steps=dataset_valid.batches_per_cycle,
                callbacks=list(filter(None, fit_callbacks.values())),
            )

            # fine tuning
            # see https://keras.io/guides/transfer_learning/#finetuning
            if regression_cfg and (ft_cfg := regression_cfg.fine_tune):
                print("\nstarting fine-tuning adjustments")

                # verify that the regression fade-in took place
                epoch = tf.keras.backend.get_value(model.optimizer.iterations) // validate_every
                if epoch < regression_cfg.fadein[0] + regression_cfg.fadein[1]:
                    raise RuntimeError("regression fade-in did not fully take place yet")

                # obtain updated hyper-parameters from the fine-tuning config
                # l2 norm
                reg_l2_norm = l2_norm
                if "l2_norm" in ft_cfg:
                    _reg_l2_norm = ft_cfg["l2_norm"]
                    if callable(_reg_l2_norm):
                        _reg_l2_norm = _reg_l2_norm(reg_l2_norm)
                    reg_l2_norm = _reg_l2_norm
                # learning rate
                ft_learning_rate = tf.keras.backend.get_value(model.optimizer.lr)
                if "learning_rate" in ft_cfg:
                    reg_learning_rate = ft_cfg["learning_rate"]
                    if callable(reg_learning_rate):
                        reg_learning_rate = reg_learning_rate(learning_rate, ft_learning_rate)
                    ft_learning_rate = reg_learning_rate

                # make the reg_model trainable
                reg_model.trainable = True

                # adjust l2 norm on regression layers
                if reg_l2_norm > 0:
                    n_reg_weights_total = sum(map(
                        tf.keras.backend.count_params,
                        [layer.kernel for layer in model.l2_layers["reg"]],
                    ))
                    l2_norm_scaled = reg_l2_norm / n_reg_weights_total
                    print(
                        f"scaled reg l2 norm from {reg_l2_norm:.1f} to {l2_norm_scaled:5f} based on "
                        f"{n_reg_weights_total} weights",
                    )
                    for layer in model.l2_layers["reg"]:
                        layer.kernel_regularizer.l2[...] = l2_norm_scaled

                # re-compile
                opt1 = model.optimizer
                model.compile(
                    loss="categorical_crossentropy",
                    optimizer=opt_cls(
                        learning_rate=ft_learning_rate,
                        jit_compile=jit_compile,
                    ),
                    weighted_metrics=[
                        tf.keras.metrics.CategoricalCrossentropy(name="ce"),
                        # tf.keras.metrics.CategoricalAccuracy(name="acc"),
                    ],
                    metrics=[
                        L2Metric(
                            model,
                            select_layers=(lambda model: model.l2_layers["main"] + model.l2_layers["reg"]),
                            name="l2",
                        ),
                        tf.keras.metrics.AUC(
                            num_thresholds=200,
                            curve='ROC',
                            summation_method='interpolation',
                            name="AUC",
                            thresholds=None,
                            multi_label=True,
                            num_labels=n_classes,
                            from_logits=False
                        )
                    ],
                    jit_compile=jit_compile,
                    run_eagerly=eager_mode,
                )
                model.optimizer.iterations.assign(opt1.iterations)

                # reset learning rate and early stopping monitor
                lres_callback._reset_for_fine_tuning()

                print(f"\nenabled fine-tuning of {reg_model.name} layers")

                history = model.fit(
                    x=dataset_train.create_keras_generator(input_names=["cont_input", "cat_input"]),
                    validation_data=dataset_valid.create_keras_generator(input_names=["cont_input", "cat_input"]),
                    shuffle=False,  # the custom generators already shuffle
                    initial_epoch=int(round(model.optimizer.iterations.numpy() / validate_every)),
                    epochs=max_epochs,
                    steps_per_epoch=validate_every,
                    validation_freq=1,
                    validation_steps=dataset_valid.batches_per_cycle,
                    callbacks=list(filter(None, (cb for key, cb in fit_callbacks.items() if key != "reg_fader"))),
                )

            t_end = time.perf_counter()
        except KeyboardInterrupt:
            t_end = time.perf_counter()
            print("\n\ndetected manual interrupt!")
            try:
                while True:
                    print("\ntype 's' to gracefully stop training and save the model,")
                    inp = input("or any other key to terminate directly without saving: ")
                    if inp.strip():
                        break
            except KeyboardInterrupt:
                inp = ""
            if inp.lower() != "s":
                print("model not saved")
                return
            print("")
        # manually restore best weights
        lres_callback.restore_best_weights()
        print(f"training took {human_duration(seconds=t_end - t_start)}")

        # perform one final validation round for verification of the best model
        print("performing final round of validation")
        results_valid = model.evaluate(
            x=dataset_valid.create_keras_generator(input_names=["cont_input", "cat_input"]),
            steps=dataset_valid.batches_per_cycle,
            return_dict=True,
        )

        # the same metrics on the held-out fold, which was used neither for training nor for model selection
        print("evaluating on the held-out fold")
        x_cont_heldout = np.concatenate(cont_inputs_heldout, axis=0)
        x_cat_heldout = np.concatenate(cat_inputs_heldout, axis=0)
        y_true_heldout = np.concatenate(labels_heldout, axis=0)
        w_heldout = np.concatenate(event_weights_heldout, axis=0)[:, 0]
        results_heldout = model.evaluate(
            x={"cont_input": x_cont_heldout, "cat_input": x_cat_heldout},
            y=y_true_heldout,
            sample_weight=w_heldout,
            batch_size=validation_batch_size or batch_size,
            return_dict=True,
            verbose=0,
        )
        print("held-out: " + ", ".join(f"{k} {v:.5f}" for k, v in results_heldout.items()))

        # model saving
        def save_model(path):
            print(f"saving model at {path}")
            if not os.path.exists(os.path.dirname(path)):
                os.makedirs(os.path.dirname(path))

            # save the model using tf's savedmodel format
            tf.keras.saving.save_model(
                model,
                path,
                overwrite=True,
                save_format="tf",
                include_optimizer=False,
            )

            # and in the new .keras high-level format
            keras_path = os.path.join(path, "model.keras")
            if os.path.exists(keras_path):
                os.remove(keras_path)
            model.save(
                keras_path,
                overwrite=True,
                save_format="keras",
            )

            # save an accompanying json file with hyper-parameters, input names and other info
            meta = {
                "model_name": model_name,
                "task": dict(extra_meta or {}),
                "samples": {
                    key: {
                        "label": int(sample_labels[key]),
                        "class": class_names[sample_labels[key]],
                        "n_train": int(len(ew_t)),
                        "n_valid": int(len(ew_v)),
                        "n_heldout": int(len(ew_h)),
                        "yield": float(yield_factors[key]),
                        "batch_weight": float(bw),
                        "loss_weight": float(loss_weights[key]),
                    }
                    for key, ew_t, ew_v, ew_h, bw in zip(
                        loaded_sample_keys, event_weights_train, event_weights_valid, event_weights_heldout,
                        batch_weights,
                    )
                },
                "sample_names": [sample.key for sample in samples],
                "loaded_sample_names": loaded_sample_keys,
                "batch_weights": dict(zip(loaded_sample_keys, map(float, batch_weights))),
                "class_names": class_names,
                "selections": selections,
                "input_names": {
                    "cont": combined_cont_input_names,
                    "cat": combined_cat_input_names,
                },
                "n_classes": n_classes,
                "n_folds": n_folds,
                "fold_index": fold_index,
                "validation_fraction": validation_fraction,
                "seed": seed,
                "architecture": {
                    "units": units,
                    "embedding_output_dim": embedding_output_dim,
                    "activation": activation,
                    "connection_type": connection_type,
                    "l2_norm": l2_norm,
                    "drop_out": dropout_rate,
                    "batch_norm": batch_norm,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "optimizer": optimizer,
                    "final_learning_rate": float(model.optimizer.lr.numpy()),
                    "parameterize_year": parameterize_year,
                    "regression_set": regression_set,
                    "lbn_set": lbn_set,
                },
                "result": {
                    **results_valid,
                    "steps_trained": int(model.optimizer.iterations.numpy()),
                },
                "result_heldout": dict(results_heldout),
            }
            if regression_cfg:
                meta["input_names"]["reg_cont"] = reg_cont_input_names
                meta["input_names"]["reg_cat"] = reg_cat_input_names
            if lbn_cfg:
                meta["input_names"]["lbn_cont"] = lbn_cfg.input_features
            with open(os.path.join(path, "meta.json"), "w") as f:
                json.dump(meta, f, indent=4)

            return path

        # save at actual location, fallback to tmp dir
        try:
            model_path = save_model(os.path.join(model_dir, model_name))
        except (OSError, ValueError) as e:
            if not model_fallback_dir:
                raise e
            print(f"saving at default path failed: {e}")
            model_path = save_model(os.path.join(model_fallback_dir, model_name))

        # training history, stored next to the model
        if save_history:
            try:
                with open(os.path.join(model_path, "training_history.json"), "w") as f:
                    json.dump({k: list(map(float, v)) for k, v in history.history.items()}, f)
            except Exception as e:
                print("no history saved due to exception: ", e)

        # per-event predictions on the full validation set and on the held-out fold, both with event weights that
        # resemble the class composition in training, stored for later re-binning (see scripts/plot_outputs.py);
        # w_phys is the sample yield shared uniformly among its events of the respective set
        def predict_and_save(x_cont, x_cat, y_true_set, w_set, labels_list, file_name):
            y_pred_set = model.predict(
                {"cont_input": x_cont, "cat_input": x_cat},
                batch_size=validation_batch_size or batch_size,
                verbose=0,
            )
            n_set = np.array([len(l) for l in labels_list], dtype=np.int64)
            try:
                np.savez_compressed(
                    os.path.join(model_path, file_name),
                    scores=y_pred_set.astype(np.float32),
                    label=np.argmax(y_true_set, axis=1).astype(np.int8),
                    sample=np.repeat(np.arange(len(n_set), dtype=np.int16), n_set),
                    w_comp=w_set.astype(np.float32),
                    w_phys=np.repeat(
                        [yield_factors[k] / max(n, 1) for k, n in zip(loaded_sample_keys, n_set)], n_set,
                    ).astype(np.float32),
                    sample_keys=np.array(loaded_sample_keys),
                    sample_labels=np.array([sample_labels[k] for k in loaded_sample_keys], dtype=np.int8),
                    yields=np.array([yield_factors[k] for k in loaded_sample_keys]),
                    batch_weights=np.array(batch_weights),
                    class_names=np.array(ordered_class_names),
                )
            except Exception as e:
                print(f"no {file_name} saved due to exception: ", e)
            return y_pred_set

        x_cont_valid = np.concatenate(cont_inputs_valid, axis=0)
        x_cat_valid = np.concatenate(cat_inputs_valid, axis=0)
        predict_and_save(
            x_cont_valid, x_cat_valid, np.concatenate(labels_valid, axis=0),
            np.concatenate(event_weights_valid, axis=0)[:, 0], labels_valid, "validation_predictions.npz",
        )

        # all plots, the roc curves and the classification report below use the held-out fold
        y_true = y_true_heldout
        w_plot = w_heldout
        y_pred = predict_and_save(
            x_cont_heldout, x_cat_heldout, y_true, w_plot, labels_heldout, "heldout_predictions.npz",
        )
        y_true_classes = np.argmax(y_true, axis=1)
        y_pred_classes = np.argmax(y_pred, axis=1)

        def save_fig(fig, name):
            fig.tight_layout()
            fig.savefig(os.path.join(model_path, name))
            plt.close(fig)

        # output score distributions per node, split by true class (normalized shapes, composition weights)
        output_bins = np.linspace(0, 1, 41)

        def plot_node_outputs(scores, true_classes, weights, out_dir, title):
            for i in range(n_classes):
                fig, ax = plt.subplots(figsize=(8, 6))
                for j in range(n_classes):
                    m = true_classes == j
                    if not m.any():
                        continue
                    ax.hist(
                        scores[m, i], bins=output_bins, weights=weights[m], density=True, histtype="step", lw=2,
                        label=f"true {ordered_class_names[j]}",
                    )
                ax.set_xlabel(f"{ordered_class_names[i]} output")
                ax.set_ylabel("Normalized events")
                ax.set_title(title)
                ax.set_yscale("log")
                ax.legend()
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, f"output_{ordered_class_names[i]}.png"))
                plt.close(fig)

        plot_node_outputs(y_pred, y_true_classes, w_plot, model_path, "held-out fold")

        # tail ratio of the HH node per true class, see score_ratio_thresholds
        hh_ratio = None
        if "HH" in ordered_class_names:
            hh_ratio = {"thresholds": list(score_ratio_thresholds)}
            try:
                table = score_ratio_table(
                    y_pred[:, ordered_class_names.index("HH")], y_true_classes, ordered_class_names,
                    {"comp": w_plot, "raw": np.ones(len(w_plot))}, score_ratio_thresholds,
                )
                hh_ratio["general"] = table
                with open(os.path.join(model_path, "HH_score_ratio.txt"), "w") as f:
                    f.write(format_score_ratio_table(
                        table, "HH node, held-out fold (all categories and channels); comp = composition weights "
                        "as in output_HH.png, raw = MC events", score_ratio_thresholds,
                    ) + "\n")
            except Exception as e:
                print("no HH score ratio saved due to exception: ", e)

        # the held-out fold split into the evaluation categories x channels (pairType input), each in
        # heldout_categories/<category>_<channel>/ with
        #   heldout_predictions.npz  same format as above, w_phys = expected events (see write_heldout_categories)
        #   meta.json                the model's meta.json with "selections" restricted to the channel, so that the
        #                            re-binning with datacard edges works: scripts/plot_outputs.py <npz> --preset ...
        #   output_<node>.png        as the general ones (same binning, composition weights)
        # plus heldout_categories/HH_node_comparison_{shapes,expected}.png (rows: categories, columns: channels);
        # events of training categories are those of the held-out fold above, the others were loaded in addition;
        # boosted tautau (pairType 6) is not part of the split
        try:
            pair_type_index = combined_cat_input_names.index("pairType")
            n_heldout_per_sample = [len(l) for l in labels_heldout]
            offsets = np.cumsum([0] + n_heldout_per_sample)
            sample_by_key = {sample.key: sample for sample in samples}
            bw_by_key = dict(zip(loaded_sample_keys, batch_weights))
            eval_sets = []
            for i, key in enumerate(loaded_sample_keys):
                category = sample_by_key[key].category
                if heldout_eval_categories is not None and category not in heldout_eval_categories:
                    continue
                sl = slice(offsets[i], offsets[i + 1])
                eval_sets.append({
                    "key": key,
                    "category": category,
                    "label": sample_labels[key],
                    "yield": yield_factors[key],
                    "batch_weight": bw_by_key[key],
                    "scores": y_pred[sl],
                    "pair_type": x_cat_heldout[sl, pair_type_index],
                    "phys_w": phys_event_weights_heldout[i] if phys_event_weights_heldout is not None else None,
                    "official": official_heldout[i] if official_heldout is not None else None,
                })
            for key, extra in heldout_extra.items():
                if not len(extra["cont"]):
                    continue
                eval_sets.append({
                    "key": key,
                    "category": extra["category"],
                    "label": extra["label"],
                    "yield": extra["yield"],
                    "batch_weight": bw_by_key[extra["train_key"]],
                    "scores": model.predict(
                        {"cont_input": extra["cont"], "cat_input": extra["cat"]},
                        batch_size=validation_batch_size or batch_size,
                        verbose=0,
                    ),
                    "pair_type": extra["cat"][:, pair_type_index],
                    "phys_w": extra["phys_w"],
                    "official": extra.get("official"),
                })
            category_ratios = write_heldout_categories(
                model_path=model_path,
                eval_sets=eval_sets,
                class_names=ordered_class_names,
                plot_node_outputs=plot_node_outputs,
                bins=output_bins,
                score_ratio_thresholds=score_ratio_thresholds,
            )
            if hh_ratio is not None and category_ratios:
                hh_ratio["categories"] = category_ratios

            # comparison with the official network score on the same events (inclusive and per category x channel)
            if compare_official:
                try:
                    compare_official_eval_sets(
                        os.path.join(model_path, "official_comparison"),
                        eval_sets,
                        ordered_class_names,
                        header=[f"model: {model_name}", f"held-out fold {fold_index} of {n_folds}"],
                    )
                except Exception as e:
                    print("no official comparison saved due to exception: ", e)
        except Exception as e:
            print("no per-category held-out outputs saved due to exception: ", e)

        # HH score ratios into meta.json (after the per-category meta.json files, which copy the general one)
        if hh_ratio is not None:
            try:
                with open(os.path.join(model_path, "meta.json")) as f:
                    meta = json.load(f)
                meta["result_heldout"]["hh_score_ratio"] = hh_ratio
                with open(os.path.join(model_path, "meta.json"), "w") as f:
                    json.dump(meta, f, indent=4)
            except Exception as e:
                print("HH score ratio not added to meta.json due to exception: ", e)

        if plot_roc:
            # one-vs-rest roc curves per class
            fig, ax = plt.subplots(figsize=(8, 6))
            colors = plt.get_cmap("tab10")
            for i in range(n_classes):
                fpr, tpr, _ = roc_curve(y_true[:, i], y_pred[:, i], sample_weight=w_plot)
                ax.plot(fpr, tpr, color=colors(i), lw=2, label=f"{ordered_class_names[i]} (AUC = {auc(fpr, tpr):.3f})")
            ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("ROC curves (one vs. rest, held-out fold)")
            ax.legend(loc="lower right")
            save_fig(fig, "roc.png")

        if plot_cm:
            print("\nclassification report (held-out fold, weighted):\n")
            print(classification_report(
                y_true_classes,
                y_pred_classes,
                labels=range(n_classes),
                target_names=ordered_class_names,
                sample_weight=w_plot,
                zero_division=0,
            ))
            conf_matrix = confusion_matrix(
                y_true_classes, y_pred_classes, labels=range(n_classes), sample_weight=w_plot,
            ).astype(float)
            for axis, norm_name in [(1, "row"), (0, "col")]:
                norm = conf_matrix.sum(axis=axis, keepdims=True)
                cm = np.divide(conf_matrix, norm, out=np.zeros_like(conf_matrix), where=norm != 0)
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(
                    cm, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                    xticklabels=ordered_class_names, yticklabels=ordered_class_names,
                )
                ax.set_xlabel("Predicted label")
                ax.set_ylabel("True label")
                ax.set_title(f"Confusion matrix ({'rows' if axis == 1 else 'columns'} normalized, held-out fold)")
                save_fig(fig, f"confusion_matrix_{norm_name}_normalized.png")

        if plot_loss:
            try:
                fig, ax = plt.subplots(figsize=(8, 6))
                for key, label in [("loss", "train loss"), ("val_loss", "validation loss"), ("val_ce", "validation ce")]:
                    if key in history.history:
                        ax.plot(history.history[key], label=label)
                ax.set_xlabel(f"Epoch ({validate_every} batches)")
                ax.set_ylabel("Loss")
                ax.legend()
                save_fig(fig, "loss.png")
            except Exception as e:
                print("no loss plot saved due to exception: ", e)

    # create shap plots (permutation importance) on a random subset of held-out events
    if not skip_shap_plots:
        import shap

        rng = np.random.default_rng(seed)
        idx = rng.choice(len(x_cont_heldout), size=min(n_shap_events, len(x_cont_heldout)), replace=False)
        n_cont = x_cont_heldout.shape[1]
        x_shap = np.hstack([x_cont_heldout[idx], x_cat_heldout[idx].astype(np.float32)])
        feature_names = combined_cont_input_names + combined_cat_input_names

        def caller(x):
            return model([x[:, :n_cont].astype(np.float32), x[:, n_cont:].astype(np.int32)], training=False).numpy()

        explainer = shap.explainers.Permutation(caller, x_shap, feature_names=feature_names)
        shap_values = explainer(x_shap)
        for i, class_name in enumerate(ordered_class_names):
            for max_display, postfix in [(15, ""), (len(feature_names), "_all")]:
                plt.clf()
                shap.plots.bar(shap_values[:, :, i], show=False, max_display=max_display)
                plt.tight_layout()
                plt.savefig(os.path.join(model_path, f"shap_{class_name}{postfix}.pdf"))
                plt.close("all")

    return model, model_path


# functional model builder for later use with hyperparameter optimization tools
# via https://www.tensorflow.org/tutorials/keras/keras_tuner

def write_heldout_categories(
    model_path: str,
    eval_sets: list[dict[str, Any]],
    class_names: list[str],
    plot_node_outputs,
    bins: np.ndarray,
    score_ratio_thresholds: tuple[float, float] = (0.75, 0.99),
) -> dict[str, Any]:
    """
    Writes the held-out predictions per category x channel, see the comment at the call in train(). *eval_sets* has one
    entry per sample and category with its key, category, label, yield (all folds, all channels), batch weight (of
    the corresponding training sample) and, per held-out event, the scores, pairType and genWeight * puWeight
    (or None). Weights:
        w_comp  batch weight / number of held-out events of the sample (class composition seen in the training)
        w_phys  yield * genWeight * puWeight / their sum over the held-out events of the sample, so that the held-out
                events of a sample add up to its full yield and each channel receives its weighted share; without
                per-event weights (old caches), the yield is shared uniformly
    Also writes the HH score ratio (see score_ratio_thresholds in train()) per category x channel and returns it as
    {"<category>_<channel>": table}.
    """
    channel_names = {0: "mutau", 1: "etau", 2: "tautau"}
    if not eval_sets:
        print("no held-out events in the evaluation categories")
        return {}
    keys = [e["key"] for e in eval_sets]
    n_per_sample = np.array([len(e["scores"]) for e in eval_sets], dtype=np.int64)
    event_sample = np.repeat(np.arange(len(eval_sets)), n_per_sample)
    event_category = np.array([e["category"] for e in eval_sets])[event_sample]
    scores = np.concatenate([e["scores"] for e in eval_sets]).astype(np.float32)
    pair_type = np.concatenate([e["pair_type"] for e in eval_sets])
    sample_labels = np.array([e["label"] for e in eval_sets], dtype=np.int8)
    true_classes = sample_labels[event_sample]
    yields = np.array([e["yield"] for e in eval_sets], dtype=np.float64)
    bw = np.array([e["batch_weight"] for e in eval_sets], dtype=np.float64)
    w_comp = (bw / np.maximum(n_per_sample, 1) * n_per_sample.sum() / bw.sum())[event_sample]
    w_phys = np.concatenate([
        (e["yield"] * e["phys_w"] / (e["phys_w"].sum() or 1.0)) if e["phys_w"] is not None else
        np.full(len(e["scores"]), e["yield"] / max(len(e["scores"]), 1))
        for e in eval_sets
    ])

    # for the expected events, only the SM HH samples (kl=1) are used for the HH class (if present), as summing the
    # kl benchmarks is not physical
    hh_label = class_names.index("HH")
    sm_hh = [i for i, k in enumerate(keys) if sample_labels[i] == hh_label and "kl_1_kt_1_c2_0" in k]
    w_phys_plot = w_phys.copy()
    if sm_hh:
        other_hh = [i for i, k in enumerate(keys) if sample_labels[i] == hh_label and i not in sm_hh]
        w_phys_plot[np.isin(event_sample, other_hh)] = 0.0

    with open(os.path.join(model_path, "meta.json")) as f:
        meta = json.load(f)

    cat_dir = os.path.join(model_path, "heldout_categories")
    os.makedirs(cat_dir, exist_ok=True)
    categories = sorted(set(event_category.tolist()))
    channels = [pt for pt in channel_names if (pair_type == pt).any()]
    subsets = {}
    ratios = {}
    for category in categories:
        for pt in channels:
            m = (event_category == category) & (pair_type == pt)
            if not m.any():
                continue
            name = f"{category}_{channel_names[pt]}"
            sub_dir = os.path.join(cat_dir, name)
            os.makedirs(sub_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(sub_dir, "heldout_predictions.npz"),
                scores=scores[m],
                label=true_classes[m],
                sample=event_sample[m].astype(np.int16),
                w_comp=w_comp[m].astype(np.float32),
                w_phys=w_phys[m].astype(np.float32),
                sample_keys=np.array(keys),
                sample_labels=sample_labels,
                yields=yields,
                batch_weights=bw,
                class_names=np.array(class_names),
            )
            sub_meta = dict(meta)
            sub_meta["training_selections"] = meta.get("selections")
            sub_meta["selections"] = {year: f"(pairType == {pt})" for year in (meta.get("selections") or {"all": 0})}
            sub_meta["note"] = (
                f"held-out fold, events of category {category} passing the training selection with pairType == {pt}; "
                "'selections' only marks the channel, the training selection is in 'training_selections'"
            )
            ratios[name] = score_ratio_table(
                scores[m, hh_label], true_classes[m], class_names,
                {"comp": w_comp[m], "phys": w_phys_plot[m], "raw": np.ones(int(m.sum()))}, score_ratio_thresholds,
            )
            sub_meta["hh_score_ratio"] = {"thresholds": list(score_ratio_thresholds), "table": ratios[name]}
            with open(os.path.join(sub_dir, "meta.json"), "w") as f:
                json.dump(sub_meta, f, indent=4)
            with open(os.path.join(sub_dir, "HH_score_ratio.txt"), "w") as f:
                f.write(format_score_ratio_table(
                    ratios[name], f"HH node, held-out fold, {name}; comp = composition weights as in output_HH.png, "
                    f"phys = expected events{' (HH: kl=1 only)' if sm_hh else ''}, raw = MC events",
                    score_ratio_thresholds,
                ) + "\n")
            plot_node_outputs(scores[m], true_classes[m], w_comp[m], sub_dir, f"held-out fold, {name}")
            subsets[(category, pt)] = m
            print(f"held-out {name}: {int(m.sum())} events")

    if not subsets:
        return ratios

    # summary of the HH score ratios: one column per category x channel
    low, high = score_ratio_thresholds
    names = list(ratios)
    lines = [
        f"HH node, held-out fold: N(score >= {high:g}) / N(score >= {low:g}) per true class and category x channel",
        "(n/a: no event above the low threshold; details and event counts in <category>_<channel>/HH_score_ratio.txt)",
        "",
    ]
    for wname in ["comp", "phys", "raw"]:
        lines.append(f"weights: {wname}")
        lines.append(f"  {'true class':<12s} " + " ".join(f"{n:>13s}" for n in names))
        for cname in class_names:
            vals = [ratios[n][wname][cname]["ratio"] for n in names]
            lines.append(f"  {cname:<12s} " + " ".join(f"{format_ratio(v):>13s}" for v in vals))
        lines.append("")
    with open(os.path.join(cat_dir, "HH_score_ratio_summary.txt"), "w") as f:
        f.write("\n".join(lines))

    # comparison of the HH node, rows = categories, columns = channels
    colors = plt.get_cmap("tab10")
    for kind in ["shapes", "expected"]:
        fig, axes = plt.subplots(
            len(categories), len(channels), figsize=(5.5 * len(channels), 4.2 * len(categories)),
            squeeze=False, sharex=True, sharey=True,
        )
        for r, category in enumerate(categories):
            for c, pt in enumerate(channels):
                ax = axes[r, c]
                ax.set_title(f"{category}, {channel_names[pt]}")
                m_sub = subsets.get((category, pt))
                if m_sub is None:
                    continue
                for j in range(len(class_names)):
                    m = m_sub & (true_classes == j)
                    if not m.any():
                        continue
                    if kind == "shapes":
                        ax.hist(
                            scores[m, hh_label], bins=bins, weights=w_comp[m], density=True, histtype="step", lw=2,
                            color=colors(j), label=f"true {class_names[j]}",
                        )
                    else:
                        h, _ = np.histogram(scores[m, hh_label], bins=bins, weights=w_phys_plot[m])
                        ax.stairs(h, bins, lw=2, color=colors(j), label=f"true {class_names[j]} ({h.sum():.3g})")
                ax.set_yscale("log")
                ax.legend(fontsize=8)
                if r == len(categories) - 1:
                    ax.set_xlabel("HH output")
                if c == 0:
                    ax.set_ylabel("Normalized events" if kind == "shapes" else "Expected events")
        hh_note = " (HH: kl=1 only)" if (kind == "expected" and sm_hh) else ""
        fig.suptitle(f"HH node per category and channel, held-out fold, {kind}{hh_note}")
        fig.tight_layout()
        fig.savefig(os.path.join(cat_dir, f"HH_node_comparison_{kind}.png"))
        plt.close(fig)

    return ratios


def create_model(
    *,
    dnn_cont_input_indices: list[int],
    dnn_cat_input_indices: list[int],
    regression_data: dict[str, Any] | None,
    lbn_data: dict[str, Any] | None,
    n_classes: int,
    embedding_expected_inputs: list[list[int]],
    embedding_output_dim: int,
    dnn_cont_input_means: np.ndarray,
    dnn_cont_input_vars: np.ndarray,
    units: list[int],
    connection_type: str,
    activation: str,
    batch_norm: bool,
    l2_norm: float,
    dropout_rate: float
):
    """
    ResNet: https://arxiv.org/pdf/1512.03385.pdf
    DenseNet: https://arxiv.org/pdf/1608.06993.pdf
    """
    # checks
    assert len(dnn_cont_input_means) == len(dnn_cont_input_vars) == len(dnn_cont_input_indices)
    assert connection_type in ["fcn", "res", "dense"]
    assert len(units) > 0

    # get activation settings
    act_settings = activation_settings[activation]

    # determine input dimensions
    combined_cont_indices = set(dnn_cont_input_indices)
    combined_cat_indices = set(dnn_cat_input_indices)
    if regression_data:
        combined_cont_indices |= set(regression_data["reg_cont_input_indices"])
        combined_cat_indices |= set(regression_data["reg_cat_input_indices"])
    if lbn_data:
        combined_cont_indices |= set(lbn_data["lbn_cont_input_indices"]) - {-1}
    n_cont_inputs = len(combined_cont_indices)
    n_cat_inputs = len(combined_cat_indices)

    # input layers
    x_cont = tf.keras.Input(n_cont_inputs, dtype=tf.float32, name="cont_input")
    x_cat = tf.keras.Input(n_cat_inputs, dtype=tf.int32, name="cat_input")

    # layers that define the total input in the DNN that are concatenated
    dnn_input_layers = []

    #
    # continuous dnn inputs
    #

    # select from full list of inputs
    dnn_cont = tf.gather(x_cont, dnn_cont_input_indices, axis=1, name="select_dnn_cont_inputs")

    # normalize
    dnn_cont_norm = tf.keras.layers.Normalization(
        mean=dnn_cont_input_means,
        variance=dnn_cont_input_vars,
        name="dnn_cont_norm",
    )(dnn_cont)

    # define as input
    dnn_input_layers.append(dnn_cont_norm)

    #
    # categorical dnn inputs
    #

    # select from full list of inputs
    dnn_cat = tf.gather(x_cat, dnn_cat_input_indices, axis=1, name="select_dnn_cat_inputs")

    # encode categorical inputs to indices
    dnn_cat_encoded = EmbeddingEncoder(embedding_expected_inputs, name="cat_encoder")(dnn_cat)

    # actual embedding
    dnn_cat_embedded = tf.keras.layers.Embedding(
        input_dim=sum(map(len, embedding_expected_inputs)),
        output_dim=embedding_output_dim,
        input_length=n_cat_inputs,
        name="dnn_cat_embedded",
    )(dnn_cat_encoded)

    # flatten
    dnn_cat_embedded_flat = tf.keras.layers.Flatten(name="dnn_cat_embedded_flat")(dnn_cat_embedded)

    # define as input
    dnn_input_layers.append(dnn_cat_embedded_flat)

    #
    # regression pre-NN
    #

    regression_weight_range = None
    reg_neutrinos = None
    if regression_data:
        regression_cfg = regression_data["regression_cfg"]

        # load the model
        reg_model = tf.keras.models.load_model(regression_data["model_file"], compile=False)

        # add back empty kernel regualizers to all dense layers
        for layer in reg_model.layers:
            if isinstance(layer, tf.keras.layers.Dense):
                layer.kernel_regularizer = tf.keras.regularizers.l2(0.0) if l2_norm > 0 else None

        # make layers non-trainable at first, except for batch norm layers
        reg_model.trainable = False
        for layer in reg_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = True

        # get the pre-NN inputs
        reg_cont = tf.gather(x_cont, regression_data["reg_cont_input_indices"], axis=1, name="select_reg_cont_inputs")
        reg_cat = tf.gather(x_cat, regression_data["reg_cat_input_indices"], axis=1, name="select_reg_cat_inputs")

        # run the pre-NN
        reg_pred = reg_model({"cat_input": reg_cat, "cont_input": reg_cont})
        reg_out_reg_nn = reg_pred.get("regression_output")
        reg_out_reg_hep = reg_pred.get("regression_output_hep")
        reg_out_cls_logits = reg_pred.get("classification_output")
        reg_out_cls = reg_pred.get("classification_output_softmax")
        reg_out_reg_last = reg_pred.get("regression_last_layer")
        reg_out_cls_last = reg_pred.get("classification_last_layer")

        # concatenate all regression outputs
        reg_concat_layers = []
        if regression_cfg.use_reg_outputs:
            reg_concat_layers.append(reg_out_reg_nn)
        if regression_cfg.use_cls_outputs:
            reg_concat_layers.append(reg_out_cls_logits if reg_out_cls_logits is not None else reg_out_cls)
        if regression_cfg.use_reg_last_layer:
            reg_concat_layers.append(reg_out_reg_last)
        if regression_cfg.use_cls_last_layer:
            reg_concat_layers.append(reg_out_cls_last)
        assert reg_concat_layers, "no regression outputs selected"
        reg_out = tf.keras.layers.Concatenate(name="reg_concat")(reg_concat_layers)

        # modulate through fade-in layer
        if regression_cfg.fadein[0] > 0:
            reg_out = FadeInLayer(name="reg_fadein")(reg_out)

        # store the range where the regression output is positioned in the overall dnn input for the fade-in later on
        regression_weight_range = (
            (start := sum(t.shape[1] for t in dnn_input_layers)),
            start + reg_out.shape[1],
        )

        # define as input
        dnn_input_layers.append(reg_out)

        # prepare neutrinos passed to the lbn if requested
        if regression_cfg.feed_lbn and reg_out_reg_hep is not None:
            p_nu1 = reg_out_reg_hep[:, 0:3]
            p_nu2 = reg_out_reg_hep[:, 3:6]
            reg_neutrinos = tf.concat(
                [tf.reduce_sum(p_nu1**2, axis=1)[:, None], p_nu1, tf.reduce_sum(p_nu2**2, axis=1)[:, None], p_nu2],
                axis=1,
            )

            if regression_cfg.fadein[0] > 0:
                reg_neutrinos = FadeInLayer(name="reg_lbn_fadein")(reg_neutrinos)

    #
    # LBN
    #

    if lbn_data:
        lbn_cfg = lbn_data["lbn_cfg"]

        # lbn input selection and pre-processing
        lbn_selector = LBNInputSelection(lbn_data["lbn_cont_input_indices"])
        lbn_input_shape = list(lbn_selector.lbn_input_shape)
        lbn_inputs = lbn_selector(x_cont)

        # add regressed neutrinos if set
        if reg_neutrinos is not None:
            lbn_inputs = tf.concat([lbn_inputs, tf.reshape(reg_neutrinos, (-1, 2, 4))], axis=1)
            lbn_input_shape[0] += 2

        # the lbn layer itself
        lbn_outputs = LBNLayer(
            tuple(lbn_input_shape),
            n_particles=lbn_cfg.n_particles,
            n_restframes=lbn_cfg.n_restframes,
            boost_mode=lbn_cfg.boost_mode,
            features=lbn_cfg.output_features,
            name="lbn",
        )(lbn_inputs)

        # batch norm
        lbn_outputs_norm = tf.keras.layers.BatchNormalization(dtype=tf.float32, name="lbn_norm")(lbn_outputs)

        # define as input
        dnn_input_layers.append(lbn_outputs_norm)

    #
    # combine inputs and start DNN
    #

    # concatenate all inputs
    shape_elems = (f"{layer.name}({i})->{layer.shape[1]}" for i, layer in enumerate(dnn_input_layers))
    print(f"using {len(dnn_input_layers)} DNN inputs with shapes {', '.join(shape_elems)}")
    a = tf.keras.layers.Concatenate(name="input_concat")(dnn_input_layers)

    # previous resnet layer for pairwise addition
    res_prev: tf.keras.layers.Layer | None = None

    # previous dense layer for concatenation
    dense_prev: tf.keras.layers.Layer | None = None

    # add layers programatically
    for i, n_units in enumerate(units, 1):
        # dense
        a = tf.keras.layers.Dense(
            n_units,
            use_bias=True,
            kernel_initializer=act_settings.weight_init,
            kernel_regularizer=tf.keras.regularizers.l2(0.0) if l2_norm > 0 else None,
            name=f"dense_{i}",
        )(a)

        # batch norm before activation if requested
        batchnorm_layer = tf.keras.layers.BatchNormalization(dtype=tf.float32, name=f"batchnorm_{i}")
        batch_norm_before, batch_norm_after = act_settings.batch_norm
        if batch_norm and batch_norm_before:
            a = batchnorm_layer(a)

        # add with previous resnet layer on next even layer
        if connection_type == "res" and i % 2 == 0 and res_prev is not None:
            a = tf.keras.layers.Add(name=f"res_add_{i}")([a, res_prev])

        # activation
        a = tf.keras.layers.Activation(act_settings.name, name=f"act_{i}")(a)

        # batch norm after activation if requested
        if batch_norm and batch_norm_after:
            a = batchnorm_layer(a)

        # add random unit dropout
        if dropout_rate:
            dropout_cls = getattr(tf.keras.layers, act_settings.dropout_name)
            a = dropout_cls(dropout_rate, name=f"do_{i}")(a)

        # save for resnet
        if connection_type == "res" and i % 2 == 0:
            res_prev = a

        # concatenate with previous dense layer to define new output
        if connection_type == "dense":
            if dense_prev is not None:
                a = tf.keras.layers.Concatenate(name=f"dense_concat_{i}")([a, dense_prev])
            dense_prev = a

    # add the output layer
    a = tf.keras.layers.Dense(
        n_classes,
        use_bias=True,
        kernel_initializer=activation_settings["softmax"].weight_init,
        kernel_regularizer=tf.keras.regularizers.l2(0.0) if l2_norm > 0 else None,
        name=f"dense_{i + 1}",
    )(a)
    y = tf.keras.layers.Activation("softmax", name="output")(a)

    #
    # model
    #

    # build the model
    log_live_plots = False
    model_cls = ClassificationModelWithValidationBuffers if log_live_plots else tf.keras.Model
    model = model_cls(inputs=[x_cont, x_cat], outputs=[y], name="bbtautau_classifier")

    #
    # scaled l2 regularization
    #

    # lookup layers whose kernels should be subject to l2
    l2_layers = {
        "main": [
            layer for layer in model.layers
            if isinstance(layer, tf.keras.layers.Dense) and layer.kernel_regularizer is not None
        ],
    }
    if regression_data:
        l2_layers["reg"] = [
            layer for layer in reg_model.layers
            if isinstance(layer, tf.keras.layers.Dense) and layer.kernel_regularizer is not None
        ]
    # add them as attributes to the model which enables keras to track them to compute the overall l2 loss
    # (note: they will be listed in model.layers as well, and main l2 layers are not counted twice)
    model.l2_layers = l2_layers

    # scale the l2 regularization to the number of weights in dense layers of the main network
    # (the pre-nn is not included yet as it is not trainable at first by default, so once fine-tuning is enabled,
    # the l2 regularization should be updated accordingly)
    if l2_norm > 0:
        # compute number of weights in the main network
        n_weights_main = sum(map(
            tf.keras.backend.count_params,
            [layer.kernel for layer in l2_layers["main"]],
        ))
        # compute the scaled l2 norm
        l2_norm_scaled = l2_norm / n_weights_main
        print(f"scaled l2 norm from {l2_norm:.1f} to {l2_norm_scaled:5f} based on {n_weights_main} weights")
        # update regularizers
        for layer in l2_layers["main"]:
            layer.kernel_regularizer.l2[...] = l2_norm_scaled

    return model, regression_weight_range


def main() -> None:
    train()


if __name__ == "__main__":
    main()
