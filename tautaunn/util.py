# coding: utf-8

from __future__ import annotations

import os
import re
import glob
import time
import hashlib
import pickle
import inspect
import fnmatch
import itertools
import json
from typing import Any

import numpy as np
import numpy.lib.recfunctions as rfn
import uproot
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from law.util import human_duration


epsilon = 1e-6


def atomic_pickle_dump(obj: Any, path: str) -> None:
    """
    Writes *obj* to *path* via a temporary file in the same directory that is renamed at the end, so that parallel
    jobs sharing a cache directory never see (or overwrite each other with) half-written files.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp{os.getpid()}_{int(time.time() * 1e6)}"
    try:
        with open(tmp_path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def read_precounter(precounter_dir: str, sample, precounter_version: str) -> dict[str, float]:
    """
    Reads the merged precounter of a sample, i.e. <precounter_dir>/<sample>/<version>/stats.json, and returns a dict
    with the total number of generated events ("nevents") and the sum of generator weights ("nweightedevents").
    """
    path = os.path.join(precounter_dir, sample.directory_name, precounter_version, "stats.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"merged precounter not found for sample {sample.skim_name}: {path}")
    with open(path) as f:
        d = json.load(f)
    for key in ["nevents", "nweightedevents"]:
        if key not in d:
            raise KeyError(f"precounter {path} is missing the '{key}' entry")
    return {"nevents": float(d["nevents"]), "nweightedevents": float(d["nweightedevents"])}


def _load_root_file_impl(
    sample,
    file_name: str,
    features: list[str],
    selections: str,
) -> np.ndarray | str:
    from tautaunn.config import cclub_aliases
    # remove year_flag if requested since it is stored based on the sample data
    features = [f for f in features if f != "year_flag"]

    with uproot.open(file_name) as f:
        if "Events" not in f:
            return file_name
        tree = f["Events"]
        ak_array = tree.arrays(features, cut=selections, aliases=cclub_aliases, library="ak")
        ak_array = ak.with_field(ak_array, sample.year_flag, "year_flag")
        return ak_array.to_numpy()


def load_sample_root(
    data_dir,
    precounter_dir,
    sample,
    features,
    selections,
    max_events=-1,
    cache_dir=None,
    precounter_version=None,
):
    """
    Loads all events of a *sample* in its category (<data_dir>/<sample>/cat_<category>/<version>/data_N.root) passing
    *selections* and returns a structured array with *features* plus the columns "year_flag", "sum_weights" (sum of
    generator weights before any selection) and "n_gen_events" (number of generated events), both taken from the merged
    precounter of the sample.
    """
    from tautaunn.config import precounter_versions

    if sample.is_pattern:
        raise ValueError(f"sample {sample.skim_name} is a pattern, expand it first with config.expand_samples()")
    if precounter_version is None:
        precounter_version = precounter_versions[sample.year]

    print(f"loading sample {sample.key} ... ", end="", flush=True)

    # potentially read from cache
    cache_path = get_cache_path(cache_dir, data_dir, sample, features, selections, max_events, precounter_version)
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                feature_vecs = pickle.load(f)
            print(f"loaded {len(feature_vecs):_} events from cache")
            return feature_vecs
        except Exception as e:
            print(f"unreadable cache file {cache_path} ({e}), loading again ... ", end="", flush=True)

    # read the normalization
    precounter = read_precounter(precounter_dir, sample, precounter_version)

    # find files, excluding systematic variations (data_CMS_*.root)
    file_pattern = os.path.join(data_dir, sample.directory_name, f"cat_{sample.category}", sample.version, "data_*.root")
    file_names = sorted(
        (f for f in glob.glob(file_pattern) if re.match(r"^data_\d+\.root$", os.path.basename(f))),
        key=lambda f: int(os.path.basename(f)[5:-5]),
    )
    if not file_names:
        raise FileNotFoundError(f"no skim files found for sample {sample.key}: {file_pattern}")

    feature_vecs = []
    broken_files = []
    n_events = 0
    t0 = time.perf_counter()
    for file_name in file_names:
        result = _load_root_file_impl(sample, file_name, features, selections)
        if isinstance(result, str):
            broken_files.append(result)
            continue
        if len(result):
            feature_vecs.append(result)
        n_events += len(result)
        if max_events > 0 and n_events > max_events:
            break
    duration = time.perf_counter() - t0
    if broken_files:
        raise Exception(f"{len(broken_files)} broken file(s) for sample {sample.key}:\n" + "\n".join(broken_files))

    # concatenate and add normalization columns
    if feature_vecs:
        feature_vecs = np.concatenate(feature_vecs, axis=0)
    else:
        feature_vecs = np.zeros(0, dtype=[(f, "<f4") for f in features] + [("year_flag", "<i8")])
    feature_vecs = rfn.append_fields(
        feature_vecs,
        ["sum_weights", "n_gen_events"],
        [
            np.full(len(feature_vecs), precounter["nweightedevents"], dtype=np.float64),
            np.full(len(feature_vecs), precounter["nevents"], dtype=np.float64),
        ],
        dtypes=["<f8", "<f8"],
        usemask=False,
    )
    print(f"loaded {len(feature_vecs):_} events from {len(file_names)} file(s) in {human_duration(seconds=duration)}")

    # save to cache
    if cache_path:
        atomic_pickle_dump(feature_vecs, cache_path)

    return feature_vecs


def transform_data_dir_cache(data_dir: str) -> str:
    """
    Function to transform the data directory to be used as a fragment to determine the cache path.
    """
    # consider gpfs paths on maxwell as nfs paths (since the disks are identical but mount points differ)
    if data_dir.startswith("/gpfs/"):
        data_dir = f"/nfs/{data_dir[6:]}"
    return data_dir


def get_cache_path(cache_dir, data_dir, sample, features, selections, maxevents, precounter_version=None) -> str | None:
    if not cache_dir:
        return None

    cache_key = [
        "v2",  # bump to invalidate existing caches after format changes
        transform_data_dir_cache(os.path.expandvars(data_dir)),
        sample.skim_name,
        sample.category,
        sample.version,
        precounter_version,
        sorted(features),
        (
            selections.replace(" ", "")
            if isinstance(selections, str)
            else [(feats, inspect.getsource(func)) for feats, func in selections]
        ),
        maxevents,
    ]
    cache_hash = hashlib.sha256(str(cache_key).encode("utf-8")).hexdigest()[:10]
    return os.path.join(cache_dir, f"{sample.key}_{cache_hash}.pkl")


def match(value: str, pattern: str) -> bool:
    if pattern.startswith("^") and pattern.endswith("$"):
        return bool(re.match(pattern, value))
    return bool(fnmatch.fnmatch(value, pattern))


def calc_new_columns(data, rules):
    is_ak = isinstance(data, ak.Array)
    columns = []
    column_names = []
    for name, (input_columns, func) in rules.items():
        if is_ak:
            if name in data.fields:
                continue
        elif name in data.dtype.names:
            continue
        input_values = [columns[column_names.index(c)] if c in column_names else data[c] for c in input_columns]
        column = func(*input_values)
        columns.append(column)
        column_names.append(name)
    # add new columns to data
    if is_ak:
        for field, col in zip(column_names, columns):
            data = ak.with_field(data, col, field)
    else:
        data = rfn.rec_append_fields(data, column_names, columns, dtypes=["<f4"] * len(columns))
    return data


def get_indices(values, subset, allow_none=False):
    # helper to get indices of names in a list
    indices = []
    for value in subset:
        assert value is not None or allow_none
        indices.append(-1 if value is None else values.index(value))
    return indices


def create_model_name(*, model_name=None, model_prefix=None, model_suffix=None, **params):
    if model_name is None:
        name_parts = {}

        def add(key, name, fmt=None):
            if not callable(fmt):
                fmt = lambda x: x
            if name in params:
                assert key not in name_parts
                name_parts[key] = fmt(params.pop(name))

        def fmt_list(values: list[int]) -> str:
            return f"{len(values)}x{values[0]}"

        def fmt_lists(values: tuple[list[int]] | list[int]) -> str:
            if isinstance(values, list):
                return fmt_list(values)
            return "+".join(map(fmt_list, values))

        add("ps", "selection_set")
        add("ls", "label_set")
        add("ss", "sample_set")
        add("fs", "feature_set")
        add("ed", "embedding_output_dim")
        add("lu", "units", fmt_lists)
        add("ct", "connection_type")
        add("act", "activation")
        add("bn", "batch_norm")
        add("lt", "l2_norm")
        add("do", "dropout_rate")
        add("bs", "batch_size")
        add("op", "optimizer")
        add("lr", "learning_rate")
        add("clr", "cycle_lr")
        add("year", "parameterize_year")
        add("spin", "parameterize_spin")
        add("mass", "parameterize_mass")
        add("rs", "regression_set")
        add("lb", "lbn_set")
        add("bw", "background_weight")
        add("cw", "class_weights")
        add("fi", "fold_index")
        add("fi", "fold_indices")
        add("sd", "seed")
        add("sd", "seeds")

        if params:
            raise ValueError(f"unhandled hyper-parameters for creating model model: {params}")

        model_name = "_".join(f"{k.upper()}{encode_hyper_param(v)}" for k, v in name_parts.items())

    if model_prefix:
        model_name = f"{model_prefix.rstrip('_')}_{model_name}"

    if model_suffix:
        model_name = f"{model_name}_{model_suffix.lstrip('_')}"

    return model_name


def encode_hyper_param(value: Any) -> str:
    # conversions
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    # encodings
    if value is None:
        return "none"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "ny"[value]
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(value) if 0.01 <= abs(value) <= 100.0 else f"{value:.1e}"
    if isinstance(value, (list, tuple)):
        return "_".join(map(encode_hyper_param, value))
    raise NotImplementedError(f"cannot encode hyper parameter '{value}'")


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], colorbar: bool = True):
    fig, ax = plt.subplots()

    # draw matrix and colorbar
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    if colorbar:
        fig.colorbar(im)

    # styles
    ax.set_title("Confusion matrix")
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks, class_names, rotation=45)
    ax.set_yticks(tick_marks, class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    # cell labels
    labels = np.around(cm.astype("float") / cm.sum(axis=1)[:, None], decimals=2)
    white_threshold = 0.5 * cm.max()
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        color = "white" if cm[i, j] > white_threshold else "black"
        ax.text(j, i, labels[i, j], horizontalalignment="center", color=color)

    fig.tight_layout()

    return fig, ax


def plot_class_outputs(
    predictions: np.ndarray,
    truth: np.ndarray,
    class_index: int,
    class_names: list[str],
    n_bins: int = 50,
):
    fig, ax = plt.subplots()

    # plot histograms
    bins = np.linspace(0, 1, 21)
    for i, name in enumerate(class_names):
        values = predictions[:, class_index][truth[:, i] == 1]
        ax.hist(values, bins, alpha=0.5, label=name, density=True)
    ax.legend()

    # styles
    ax.set_title(f"Node '{class_names[class_index]}' output")
    ax.set_xlabel(f"DNN output {class_names[class_index]}")
    ax.set_ylabel("Normalized events")

    fig.tight_layout()

    return fig, ax
