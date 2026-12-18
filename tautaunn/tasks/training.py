# coding: utf-8

import os
from typing import Any

import luigi
import law

from tautaunn.tasks.base import Task
from tautaunn.util import create_model_name, match
import tautaunn.config as cfg


class TrainingParameters(Task):

    model_name = luigi.Parameter(
        default=law.NO_STR,
        description="custom model name",
    )
    model_prefix = luigi.Parameter(
        default="hbt",
        description="custom model prefix; default: hbt",
    )
    model_suffix = luigi.Parameter(
        default=law.NO_STR,
        description="custom model suffix",
    )
    embedding_output_dim = luigi.IntParameter(
        default=10,
        description="dimension of the categorical embedding; default: 10",
    )
    units = law.CSVParameter(
        cls=luigi.IntParameter,
        default=(128, 128, 256, 256, 256, 128, 128),
        description="number of units per layer; default: 128,128,256,256,256,128,128",
        brace_expand=True,
    )
    connection_type = luigi.ChoiceParameter(
        default="dense",
        choices=["fcn", "res", "dense"],
        description="connection type between layers; choices: fcn,res,dense; default: dense",
    )
    activation = luigi.Parameter(
        default="elu",
        description="activation function; default: elu",
    )
    l2_norm = luigi.FloatParameter(
        default=500.0,
        description="weight-normalized l2 regularization; default: 500.0",
    )
    dropout_rate = luigi.FloatParameter(
        default=0.3,
        description="dropout percentage; default: 0.3",
    )
    batch_norm = luigi.BoolParameter(
        default=True,
        description="enable batch normalization between layers; default: True",
    )
    batch_size = luigi.IntParameter(
        default=4096,
        description="batch size; default: 4096",
    )
    optimizer = luigi.ChoiceParameter(
        default="adamw",
        choices=["adam", "adamw"],
        description="the optimizer the use; choices: adam,adamw; default: adamw",
    )
    learning_rate = luigi.FloatParameter(
        default=1e-3,
        description="learning rate; default: 1e-3",
    )
    learning_rate_patience = luigi.IntParameter(
        default=10,
        description="non-improving steps before reducing learning rate; default: 10",
    )
    early_stopping_patience = luigi.IntParameter(
        default=50,
        description="non-improving steps before stopping training; default: 50",
    )
    cycle_lr = luigi.BoolParameter(
        default=False,
        description="enable cyclic learning rate; default: False",
    )
    background_weight = luigi.FloatParameter(
        default=1.0,
        description="relative weight of background classes; default: 1.0",
    )
    class_weights = law.CSVParameter(
        default=(),
        description="comma-separated loss weights per class name of the label set, e.g. 'HH:2' or 'HH:2,DY:1.5'; "
        "multiplied to the event weights in the loss (on top of background_weight), the batch composition is not "
        "changed; classes not given keep 1; default: empty",
    )
    fold = luigi.IntParameter(
        default=0,
        description="number of the fold to train for; default: 0",
    )
    seed = luigi.IntParameter(
        default=1,
        description="random seed; default: 1",
    )
    max_epochs = luigi.IntParameter(
        default=10000,
        significant=False,
        description="maximum number of epochs; default: 10000",
    )
    validate_every = luigi.IntParameter(
        default=500,
        significant=False,
        description="validate every n batches; default: 500",
    )
    selection_set = luigi.ChoiceParameter(
        default="baseline",
        choices=[law.NO_STR] + list(cfg.selection_sets.keys()),
        description="name of the selection set applied on top of the skim categories, empty for none; default: "
        "baseline",
    )
    label_set = luigi.ChoiceParameter(
        default="multi4_singleH",
        choices=list(cfg.label_sets.keys()),
        description="name of label set; default: multi4_singleH",
    )
    sample_set = luigi.ChoiceParameter(
        default="singleH2024_baseline_bresolved__noHbb_train",
        choices=list(cfg.sample_sets.keys()),
        description="name of sample set; default: singleH2024_baseline_bresolved__noHbb_train",
    )
    cont_feature_set = luigi.ChoiceParameter(
        default="run3_v1",
        choices=list(cfg.cont_feature_sets.keys()),
        description="name of continuous feature set; default: run3_v1",
    )
    cat_feature_set = luigi.ChoiceParameter(
        default="run3_v1",
        choices=list(cfg.cat_feature_sets.keys()),
        description="name of categorical feature set; default: run3_v1",
    )
    regression_set = luigi.ChoiceParameter(
        default=law.NO_STR,
        choices=[law.NO_STR] + list(cfg.regression_sets.keys()),
        description="name of an optional tau regression set to use as pre-network; default: empty (none)",
    )
    lbn_set = luigi.ChoiceParameter(
        default="run3_v1",
        choices=[law.NO_STR] + list(cfg.lbn_sets.keys()),
        description="name of a LBN set to use; default: run3_v1",
    )
    skip_tensorboard = luigi.BoolParameter(
        default=False,
        significant=False,
        description="skip tensorboard logging; default: False",
    )
    skip_official_comparison = luigi.BoolParameter(
        default=False,
        significant=False,
        description="skip the comparison with the official network score of the skims (dnn_HHbbtt_*) on the "
        "held-out fold, written to <model>/official_comparison/; needed for skims without these branches; "
        "default: False",
    )
    n_folds = 5

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.regression_cfg = None
        if self.regression_set not in (None, "", law.NO_STR):
            self.regression_cfg = cfg.regression_sets[self.regression_set]

        self.lbn_cfg = None
        if self.lbn_set not in (None, "", law.NO_STR):
            self.lbn_cfg = cfg.lbn_sets[self.lbn_set]

    def get_model_name_kwargs(self) -> dict[str, Any]:
        kwargs = dict(
            model_name=None if self.model_name in (None, "", law.NO_STR) else self.model_name,
            model_prefix=None if self.model_prefix in (None, "", law.NO_STR) else self.model_prefix,
            model_suffix=None if self.model_suffix in (None, "", law.NO_STR) else self.model_suffix,
            selection_set="none" if self.selection_set in (None, "", law.NO_STR) else self.selection_set,
            label_set=self.label_set,
            sample_set=self.sample_set,
            feature_set=f"{self.cont_feature_set}-{self.cat_feature_set}",
            embedding_output_dim=self.embedding_output_dim,
            units=list(self.units),
            connection_type=self.connection_type,
            activation=self.activation,
            l2_norm=self.l2_norm,
            dropout_rate=self.dropout_rate,
            batch_norm=self.batch_norm,
            batch_size=self.batch_size,
            optimizer=self.optimizer,
            learning_rate=self.learning_rate,
            parameterize_year=False,
            regression_set="none" if self.regression_set in (None, "", law.NO_STR) else self.regression_set,
            fold_index=self.fold,
            seed=self.seed,
        )

        # optionals
        if self.lbn_set not in (None, "", law.NO_STR):
            kwargs["lbn_set"] = self.lbn_set
        if self.background_weight != 1.0:
            kwargs["background_weight"] = self.background_weight
        if (class_weights := self.get_class_weights()):
            kwargs["class_weights"] = "-".join(f"{name}{w:g}" for name, w in class_weights.items())
        if self.cycle_lr:
            kwargs["cycle_lr"] = self.cycle_lr

        return kwargs

    def get_model_name(self) -> str:
        return create_model_name(**self.get_model_name_kwargs())

    def get_class_weights(self) -> dict[str, float]:
        """
        Parses the class_weights parameter into a dict class name -> loss weight (in the order of the label set,
        weights of 1 dropped).
        """
        given: dict[str, float] = {}
        for entry in self.class_weights:
            name, sep, weight = entry.partition(":")
            if not sep:
                raise ValueError(f"class_weights entry '{entry}' is not of the form NAME:WEIGHT")
            given[name.strip()] = float(weight)
        names = [data["name"] for data in cfg.label_sets[self.label_set].values()]
        if (unknown := set(given) - set(names)):
            raise ValueError(f"class_weights for unknown classes {sorted(unknown)}, label set {self.label_set} has {names}")
        if any(w <= 0 for w in given.values()):
            raise ValueError(f"class_weights must be positive, got {given}")
        return {name: given[name] for name in names if given.get(name, 1.0) != 1.0}


class Training(TrainingParameters):

    default_store = os.getenv("TN_STORE_DIR_TRAINING", os.environ["TN_STORE_DIR"])

    def output(self):
        return {
            "saved_model": (model_dir := self.local_target(self.get_model_name(), dir=True)),
            "meta": model_dir.child("meta.json", type="f"),
        }

    def get_train_kwargs(self) -> dict[str, Any]:
        """
        Returns the keyword arguments of train_combined.train() for this task (also used by
        scripts/condor/prepare_cache.py, so that the prepare jobs write exactly the cache the training reads).
        """
        # prepare samples to use and corresponding class names
        class_names: dict[int, str] = {}
        samples: list[cfg.Sample] = []
        assigned: dict[cfg.Sample, int] = {}
        class_weights = self.get_class_weights()
        for label, data in cfg.label_sets[self.label_set].items():
            class_names[label] = data["name"]
            loss_weight = (1.0 if label == 0 else self.background_weight) * class_weights.get(data["name"], 1.0)
            for sample in cfg.sample_sets[self.sample_set]:
                if any(match(sample.name, pattern) for pattern in data["sample_patterns"]):
                    if sample in assigned:
                        raise ValueError(
                            f"sample {sample.key} matches the patterns of both labels {assigned[sample]} and {label}",
                        )
                    assigned[sample] = label
                    samples.append(sample.with_label_and_loss_weight(label, loss_weight))
        unassigned = [s.key for s in cfg.sample_sets[self.sample_set] if s not in assigned]
        if unassigned:
            raise ValueError(f"samples of sample set {self.sample_set} without label in {self.label_set}: {unassigned}")

        # define arguments
        train_kwargs = dict(
            model_name=self.get_model_name(),
            model_prefix="",
            model_suffix="",
            data_dirs=dict(cfg.skim_dirs),
            cache_dir=os.getenv("TN_TRAINING_CACHE_DIR", os.path.join(os.environ["TN_DATA_DIR"], "training_cache")),
            tensorboard_dir=(
                None
                if self.skip_tensorboard
                else os.getenv("TN_TENSORBOARD_DIR", os.path.join(os.environ["TN_DATA_DIR"], "tensorboard"))
            ),
            tensorboard_version=self.version,
            clear_existing_tensorboard=True,
            model_dir=self.output()["saved_model"].parent.path,
            samples=samples,
            selections=(
                None
                if self.selection_set in (None, "", law.NO_STR)
                else cfg.selection_sets[self.selection_set]
            ),
            class_names=class_names,
            cont_input_names=cfg.cont_feature_sets[self.cont_feature_set],
            cat_input_names=cfg.cat_feature_sets[self.cat_feature_set],
            units=self.units,
            connection_type=self.connection_type,
            embedding_output_dim=self.embedding_output_dim,
            activation=self.activation,
            l2_norm=self.l2_norm,
            dropout_rate=self.dropout_rate,
            batch_norm=self.batch_norm,
            batch_size=self.batch_size,
            validation_batch_size=self.batch_size * 16,
            optimizer=self.optimizer,
            learning_rate=self.learning_rate,
            learning_rate_patience=self.learning_rate_patience,
            early_stopping_patience=self.early_stopping_patience,
            cycle_lr=self.cycle_lr,
            max_epochs=self.max_epochs,
            validate_every=self.validate_every,
            parameterize_year=False,
            regression_set=None if self.regression_set in (None, "", law.NO_STR) else self.regression_set,
            lbn_set=None if self.lbn_set in (None, "", law.NO_STR) else self.lbn_set,
            n_folds=self.n_folds,
            fold_index=self.fold,
            validation_fraction=0.25,
            seed=self.seed,
            skip_shap_plots=True,
            compare_official=not self.skip_official_comparison,
            extra_meta={
                "version": self.version,
                "sample_set": self.sample_set,
                "label_set": self.label_set,
                "selection_set": None if self.selection_set in (None, "", law.NO_STR) else self.selection_set,
                "cont_feature_set": self.cont_feature_set,
                "cat_feature_set": self.cat_feature_set,
                "lbn_set": None if self.lbn_set in (None, "", law.NO_STR) else self.lbn_set,
                "regression_set": None if self.regression_set in (None, "", law.NO_STR) else self.regression_set,
                "fold": self.fold,
                "seed": self.seed,
                "max_epochs": self.max_epochs,
                "validate_every": self.validate_every,
                "learning_rate_patience": self.learning_rate_patience,
                "early_stopping_patience": self.early_stopping_patience,
                "background_weight": self.background_weight,
                "class_weights": self.get_class_weights(),
            },
        )

        return train_kwargs

    @law.decorator.safe_output
    def run(self):
        # load the training function
        from tautaunn.train_combined import train

        # run the training
        ret = train(**self.get_train_kwargs())
        if ret is None:
            raise Exception("training did not provide a model, probably due to manual stop (ctrl+c)")


class MultiSeedParameters(TrainingParameters):

    seed = None
    seeds = law.MultiRangeParameter(
        default=((1, 6),),
        single_value=True,
        require_end=True,
        description="random seeds to use for the ensemble; default: 1:6",
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.flat_seeds = sorted(set.union(*map(set, map(law.util.range_expand, self.seeds))))

    def get_model_name_kwargs(self) -> dict[str, Any]:
        kwargs = super().get_model_name_kwargs()
        kwargs.pop("seed")
        kwargs["seeds"] = f"x{len(self.flat_seeds)}"
        return kwargs


class ExportEnsemble(MultiSeedParameters):

    def requires(self):
        return {seed: Training.req(self, seed=seed) for seed in self.flat_seeds}

    def output(self):
        return {
            "saved_model": (model_dir := self.local_target(self.get_model_name(), dir=True)),
            "frozen": model_dir.child("frozen.pb", type="f"),
        }

    @law.decorator.safe_output
    def run(self):
        # load the export function
        from tautaunn.export_ensemble import export_ensemble

        # determine number of continuous and categorical inputs
        cont_input_names = set(cfg.cont_feature_sets[self.cont_feature_set])
        cat_input_names = set(cfg.cat_feature_sets[self.cat_feature_set])
        if self.regression_cfg is not None:
            cont_input_names |= set(cfg.cont_feature_sets[self.regression_cfg.cont_feature_set])
            cat_input_names |= set(cfg.cat_feature_sets[self.regression_cfg.cat_feature_set])
        if self.lbn_cfg is not None:
            cont_input_names |= set(self.lbn_cfg.input_features) - {None}

        # define arguments
        export_kwargs = dict(
            model_dirs=[self.input()[seed]["saved_model"].path for seed in self.flat_seeds],
            ensemble_dir=self.output()["saved_model"].path,
            n_cont_inputs=len(cont_input_names),
            n_cat_inputs=len(cat_input_names),
        )

        # export it
        export_ensemble(**export_kwargs)


class MultiFoldParameters(MultiSeedParameters):

    fold = None
    folds = law.MultiRangeParameter(
        default=((0, 5),),  # TODO: update to ((0, MultiSeedParameters.n_folds),)
        single_value=True,
        require_end=True,
        description="folds to use for training; default: 0",
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.flat_folds = sorted(set.union(*map(set, map(law.util.range_expand, self.folds))))

    def get_model_name_kwargs(self) -> dict[str, Any]:
        kwargs = super().get_model_name_kwargs()
        kwargs.pop("fold_index")
        kwargs["fold_indices"] = f"x{len(self.flat_folds)}"
        return kwargs


class ExportEnsembleWrapper(MultiFoldParameters, law.WrapperTask):

    def requires(self):
        return {
            fold: ExportEnsemble.req(self, fold=fold)
            for fold in self.flat_folds
        }
