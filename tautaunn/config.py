# coding: utf-8

"""
Configuration of the Run3 HH -> bbtautau (non-resonant) classifier training: eras and input locations, samples and
class labels, input features, selections, and settings of the optional LBN and tau regression pre-networks.
"""

from __future__ import annotations

import os
import fnmatch
import functools
from dataclasses import dataclass, replace
from typing import Any, ClassVar


#
# eras, input locations and normalization
#

# only 2024 is used for now; to re-enable 2022/2023, uncomment the corresponding entries below (skim_dirs,
# precounter_dirs, precounter_versions, luminosities, Sample.YEAR_FLAGS) and the variables in setup.sh

# skim directories (MergeCategorization/<era>), containing <sample>/cat_<category>/<production>/data_N.root
skim_dirs = {
    # "2022": os.environ["TN_SKIMS_2022"],
    # "2022EE": os.environ["TN_SKIMS_2022EE"],
    # "2023": os.environ["TN_SKIMS_2023"],
    # "2023BPix": os.environ["TN_SKIMS_2023BPix"],
    "2024": os.environ["TN_SKIMS_2024"],
}

# merged precounters (MergePreCounter/<era>), containing <sample>/<version>/stats.json
precounter_dirs = {
    # "2022": os.environ["PRECOUNTER_2022"],
    # "2022EE": os.environ["PRECOUNTER_2022EE"],
    # "2023": os.environ["PRECOUNTER_2023"],
    # "2023BPix": os.environ["PRECOUNTER_2023BPix"],
    "2024": os.environ["PRECOUNTER_2024"],
}

# precounter version per era that matches the skim production in use
# (2024: Prod_26_04 <-> CentralNANOv15_v1, as agreed; 2022/2023 (Prod_26_03): version to be confirmed)
precounter_versions = {
    # "2022": "HLepRare_skims_2025v1",
    # "2022EE": "HLepRare_skims_2025v1",
    # "2023": "HLepRare_skims_2025v1",
    # "2023BPix": "HLepRare_skims_2025v1",
    "2024": "CentralNANOv15_v1",
}

# luminosities in pb^-1
luminosities = {
    # "2022": 7_980.0,
    # "2022EE": 23_589.0,
    # "2023": 18_063.0,
    # "2023BPix": 9_693.0,
    "2024": 107_900.0,
}

# optional cross sections in pb per skim sample name (without era prefix); samples not listed here use the
# generator cross section, estimated from the precounter as nweightedevents / nevents (i.e. the mean genWeight),
# which is only a rough approximation (e.g. branching ratios of single Higgs samples are not included)
cross_sections: dict[str, float] = {}


@functools.cache
def get_skim_names(skim_dir: str) -> list[str]:
    skim_dir = os.path.expandvars(os.path.expanduser(skim_dir))
    return sorted(d for d in os.listdir(skim_dir) if os.path.isdir(os.path.join(skim_dir, d)))


#
# network building blocks
#

@dataclass
class ActivationSetting:

    # name of the activation as understood by tf.keras.layers.Activation
    name: str
    # name of the kernel initializer as understood by tf.keras.layers.Dense
    weight_init: str
    # whether to apply batch normalization before or after the activation (and if at all)
    batch_norm: tuple[bool, bool]
    # name of the dropout layer under tf.keras.layers
    dropout_name: str = "Dropout"


activation_settings = {
    "elu": ActivationSetting("ELU", "he_uniform", (True, False)),
    "relu": ActivationSetting("ReLU", "he_uniform", (False, True)),
    "prelu": ActivationSetting("PReLU", "he_normal", (True, False)),
    "selu": ActivationSetting("selu", "lecun_normal", (False, False), "AlphaDropout"),
    "tanh": ActivationSetting("tanh", "glorot_normal", (True, False)),
    "softmax": ActivationSetting("softmax", "glorot_normal", (True, False)),
    "swish": ActivationSetting("swish", "glorot_uniform", (True, False)),
}


#
# samples and labels
#

@dataclass
class Sample:
    """
    A skim sample in a certain era and category. Example:

    - name: "TTto2L2Nu" (can also be a pattern such as "TTto*", see expand_samples())
    - year: "2024" (actually the era, e.g. "2022EE")
    - category: "res2b" (directory cat_res2b)
    - version: "Prod_26_04" (skim production)
    - label: class label used in the training
    - loss_weight: relative weight of the sample in the loss
    """

    name: str
    year: str
    label: int | None = None
    loss_weight: float = 1.0
    category: str = ""
    version: str = ""

    # era flags (only used when the era is an input of the network, keep the numbering when adding eras)
    YEAR_FLAGS: ClassVar[dict[str, int]] = {
        # "2022": 4,
        # "2022EE": 5,
        # "2023": 6,
        # "2023BPix": 7,
        "2024": 8,
    }

    def __hash__(self) -> int:
        return hash(self.hash_values)

    @property
    def hash_values(self) -> tuple[Any]:
        return (self.skim_name, self.year, self.label, self.loss_weight, self.category, self.version)

    @property
    def skim_name(self) -> str:
        return f"{self.year}_{self.name}"

    @property
    def key(self) -> str:
        # unique identifier of a sample including its category, e.g. "2024_TTto2L2Nu_res2b"
        return f"{self.skim_name}_{self.category}" if self.category else self.skim_name

    @property
    def is_pattern(self) -> bool:
        return any(c in self.name for c in "*?[")

    @property
    def directory_name(self) -> str:
        return self.name

    @property
    def year_int(self) -> int:
        return int(self.year[:4])

    @property
    def year_flag(self) -> int:
        return self.YEAR_FLAGS[self.year]

    @property
    def is_signal(self) -> bool:
        return self.name.startswith(("ggHH", "qqHH"))

    @property
    def is_data(self) -> bool:
        return self.name.startswith(("Tau", "Muon", "EGamma", "MET", "JetMET", "Parking"))

    def with_label_and_loss_weight(self, label: int | None, loss_weight: float = 1.0) -> Sample:
        return replace(self, label=label, loss_weight=loss_weight)


def expand_samples(samples: list[Sample], skim_dirs: dict[str, str] = skim_dirs) -> list[Sample]:
    """
    Expands samples whose names are patterns (e.g. "TTto*") into one sample per matching skim directory, keeping all
    other attributes. This ensures that every physical sample gets its own precounter normalization and yield.
    """
    expanded = []
    for sample in samples:
        if not sample.is_pattern:
            expanded.append(sample)
            continue
        names = [n for n in get_skim_names(skim_dirs[sample.year]) if fnmatch.fnmatch(n, sample.name)]
        if not names:
            raise ValueError(f"sample pattern '{sample.name}' does not match any skim in {skim_dirs[sample.year]}")
        expanded.extend(replace(sample, name=name) for name in names)
    return expanded


sample_sets = {
    "singleH2024_res1b+res2b_train": [
        Sample("GluGluH*", year="2024", category="res1b", version="Prod_26_04", label=3),
        Sample("GluGluH*", year="2024", category="res2b", version="Prod_26_04", label=3),
        Sample("VBFH*", year="2024", category="res1b", version="Prod_26_04", label=3),
        Sample("VBFH*", year="2024", category="res2b", version="Prod_26_04", label=3),
        Sample("ggHH*", year="2024", category="res1b", version="Prod_26_04", label=0),
        Sample("ggHH*", year="2024", category="res2b", version="Prod_26_04", label=0),
        Sample("DYto2Tau*", year="2024", category="res1b", version="Prod_26_04", label=2),
        Sample("DYto2Tau*", year="2024", category="res2b", version="Prod_26_04", label=2),
        Sample("TTto*", year="2024", category="res1b", version="Prod_26_04", label=1),
        Sample("TTto*", year="2024", category="res2b", version="Prod_26_04", label=1),
        Sample("TTH*", year="2024", category="res1b", version="Prod_26_04", label=4),
        Sample("TTH*", year="2024", category="res2b", version="Prod_26_04", label=4),
    ],
    # same samples and labels, but a single category
    "singleH2024_res1b_train": [
        Sample("GluGluH*", year="2024", category="res1b", version="Prod_26_04", label=3),
        Sample("VBFH*", year="2024", category="res1b", version="Prod_26_04", label=3),
        Sample("ggHH*", year="2024", category="res1b", version="Prod_26_04", label=0),
        Sample("DYto2Tau*", year="2024", category="res1b", version="Prod_26_04", label=2),
        Sample("TTto*", year="2024", category="res1b", version="Prod_26_04", label=1),
        Sample("TTH*", year="2024", category="res1b", version="Prod_26_04", label=4),
    ],
    "singleH2024_res2b_train": [
        Sample("GluGluH*", year="2024", category="res2b", version="Prod_26_04", label=3),
        Sample("VBFH*", year="2024", category="res2b", version="Prod_26_04", label=3),
        Sample("ggHH*", year="2024", category="res2b", version="Prod_26_04", label=0),
        Sample("DYto2Tau*", year="2024", category="res2b", version="Prod_26_04", label=2),
        Sample("TTto*", year="2024", category="res2b", version="Prod_26_04", label=1),
        Sample("TTH*", year="2024", category="res2b", version="Prod_26_04", label=4),
    ],
    # small set for technical tests of the full chain (all five classes, res2b only, without the large TTto2L2Nu and
    # without the H->bb single Higgs samples, so that loading fits into the memory of an lxplus login node)
    "smoketest2024_res2b": [
        Sample("GluGluHToTauTau", year="2024", category="res2b", version="Prod_26_04", label=3),
        Sample("VBFHToTauTau", year="2024", category="res2b", version="Prod_26_04", label=3),
        Sample("ggHH*", year="2024", category="res2b", version="Prod_26_04", label=0),
        Sample("DYto2Tau*", year="2024", category="res2b", version="Prod_26_04", label=2),
        Sample("TTtoLNu2Q", year="2024", category="res2b", version="Prod_26_04", label=1),
        Sample("TTto4Q", year="2024", category="res2b", version="Prod_26_04", label=1),
        Sample("TTH*", year="2024", category="res2b", version="Prod_26_04", label=4),
    ],
    # same samples and labels, but in the cat_baseline_bResolved category (for comparison; note that this category is
    # not the union of res1b and res2b, so both trainings should be compared on a common reference sample)
    "singleH2024_baseline_bresolved_train": [
        Sample("GluGluH*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=3),
        Sample("VBFH*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=3),
        Sample("ggHH*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=0),
        Sample("DYto2Tau*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=2),
        Sample("TTto*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=1),
        Sample("TTH*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=4),
    ],
    "singleH2024_res1b+res2b_noHbb_train": [
        Sample("GluGluHToTauTau", year="2024", category="res1b", version="Prod_26_04", label=3),
        Sample("GluGluHToTauTau", year="2024", category="res2b", version="Prod_26_04", label=3),
        Sample("VBFHToTauTau", year="2024", category="res1b", version="Prod_26_04", label=3),
        Sample("VBFHToTauTau", year="2024", category="res2b", version="Prod_26_04", label=3),
        Sample("ggHH*", year="2024", category="res1b", version="Prod_26_04", label=0),
        Sample("ggHH*", year="2024", category="res2b", version="Prod_26_04", label=0),
        Sample("DYto2Tau*", year="2024", category="res1b", version="Prod_26_04", label=2),
        Sample("DYto2Tau*", year="2024", category="res2b", version="Prod_26_04", label=2),
        Sample("TTto*", year="2024", category="res1b", version="Prod_26_04", label=1),
        Sample("TTto*", year="2024", category="res2b", version="Prod_26_04", label=1),
        Sample("TTH*", year="2024", category="res1b", version="Prod_26_04", label=4),
        Sample("TTH*", year="2024", category="res2b", version="Prod_26_04", label=4),
    ],
    "singleH2024_baseline_bresolved__noHbb_train": [
        Sample("GluGluHToTauTau", year="2024", category="baseline_bResolved", version="Prod_26_04", label=3),
        Sample("VBFHToTauTau", year="2024", category="baseline_bResolved", version="Prod_26_04", label=3),
        Sample("ggHH*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=0),
        Sample("DYto2Tau*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=2),
        Sample("TTto*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=1),
        Sample("TTH*", year="2024", category="baseline_bResolved", version="Prod_26_04", label=4),
    ],
}

# label information
# (sample patterns are evaluated on top of those selected by sample_sets)
label_sets = {
    "multi4_singleH": {
        0: {"name": "HH", "sample_patterns": ["ggHH*"]},
        1: {"name": "TT", "sample_patterns": ["TTto*"]},
        2: {"name": "DY", "sample_patterns": ["DYto*"]},
        3: {"name": "singleH", "sample_patterns": ["GluGluH*", "VBFH*"]},
        4: {"name": "TTH", "sample_patterns": ["TTH*"]},
    },
}


#
# input features
#

cont_feature_sets = {
    # first Run3 version (formerly "vbf_b")
    "run3_v1": [
        *[
            f"dau{i}_{feat}"
            for i in [1, 2]
            for feat in ["px", "py", "pz", "e"]
        ],
        *[
            f"bjet{i}_{feat}"
            for i in [1, 2]
            for feat in ["px", "py", "pz", "e", "pnet_b", "pnet_CvsB", "pnet_CvsL", "HHbtag"]
        ],
        *[
            f"nu{i}_{feat}"
            for i in [1, 2]
            for feat in ["px", "py", "pz"]
        ],
        "fatjet_px", "fatjet_py", "fatjet_pz", "fatjet_e",
        "htt_regr_px", "htt_regr_py", "htt_regr_pz", "htt_regr_e",
        "hbb_px", "hbb_py", "hbb_pz", "hbb_e",
        "htthbb_regr_e", "htthbb_regr_px", "htthbb_regr_py", "htthbb_regr_pz",
        "httfatjet_regr_px", "httfatjet_regr_py", "httfatjet_regr_pz", "httfatjet_regr_e",
        *[
            f"vbfjet{i}_{feat}"
            for i in [1, 2]
            for feat in ["px", "py", "pz", "e", "pnet_QvsG"]
        ],
        "M_chi",
        "VBFjj_mass", "VBFdeltaR",
        "etaprod_bb", "etaprod_vbfjvbfj",
        # fox-wolfram moments, only defined with a VBF jet pair (masked otherwise)
        "fw_s_0", "fw_T_0", "fw_1_0", "fw_s_2",
    ],
}

cat_feature_sets = {
    # first Run3 version (formerly "vbf")
    "run3_v1": [
        "pairType", "dau1_DM", "dau2_DM", "dau1_charge", "dau2_charge", "hasResolvedAK4", "hasBoostedAK8", "hasVBFAK4",
    ],
}

# expected values of categorical inputs, used to build the embedding (values not listed here are not allowed)
embedding_expected_inputs = {
    "pairType": [0, 1, 2, 3, 4, 5, 6],  # 0: mutau, 1: etau, 2: tautau, 6: boosted tautau
    "dau1_DM": [-999, 0, 1, 10, 11],  # -999 for e/mu
    "dau2_DM": [-999, 0, 1, 10, 11],
    "dau1_charge": [-1, 1],
    "dau2_charge": [-1, 1],
    "year": [4, 5, 6, 7, 8],  # see Sample.YEAR_FLAGS
    "hasResolvedAK4": [0, 1],
    "hasBoostedAK8": [0, 1],
    "hasVBFAK4": [0, 1],
}


#
# selections
#

# selection sets can be strings, lists (which will be AND joined) or dictionaries with years mapping to strings or lists
# (in the latter case, the training script will choose the year automatically based on the sample)
selection_sets = {
    # signal region selection, needed on top of the res1b/res2b categories, which also contain same-sign pairs, the
    # ee/mumu/emu channels (pairType 3-5) and events failing the tau ID (control regions); the regressed neutrinos
    # (nu*_p*) are only available (not -999) for events passing it
    "baseline": [
        # TODO: "nbjetscand > 1" and "nleps == 0" were part of this selection but these columns do not exist in the
        # Run3 skims; to be confirmed whether the res1b/res2b categories already imply them
        "isOS == 1",
        "PuppiMET_covXX >= 0",
        "PuppiMET_covYY >= 0",
        (
            "((pairType == 0) & (dau2_tauIdVSjet >= 5)) | "
            "((pairType == 1) & (dau2_tauIdVSjet >= 5)) | "
            "((pairType == 2) & (dau2_tauIdVSjet >= 5) & (dau1_tauIdVSjet >= 5)) | "
            "((pairType == 6) & (dau2_tauIdVSjet >= 0.984) & (dau1_tauIdVSjet >= 0.984) & (deltaRtautau > 0.05))"
        ),
    ],
    # per-channel signal region selections (same cuts as the baseline, restricted to a single pairType;
    # pairType 0 = mutau, 1 = etau, 2 = tautau, 6 = boosted tautau)
    "etau_v1": [
        "isOS == 1",
        "PuppiMET_covXX >= 0",
        "PuppiMET_covYY >= 0",
        "pairType == 1",
        "dau2_tauIdVSjet >= 5",
    ],
    "mutau_v1": [
        "isOS == 1",
        "PuppiMET_covXX >= 0",
        "PuppiMET_covYY >= 0",
        "pairType == 0",
        "dau2_tauIdVSjet >= 5",
    ],
    "tautau_v1": [
        "isOS == 1",
        "PuppiMET_covXX >= 0",
        "PuppiMET_covYY >= 0",
        "pairType == 2",
        "dau1_tauIdVSjet >= 5",
        "dau2_tauIdVSjet >= 5",
    ],
}


#
# column aliases and dynamic columns
#

# aliases of skim branches, applied when reading
cclub_aliases: dict[str, str] = {
    "vbfjet1_pt": "vbfjet1_pt_nom",
    "vbfjet2_pt": "vbfjet2_pt_nom",
    "fatbjet_pt": "fatbjet_pt_nom",
    "fatbjet_msoftdrop": "fatbjet_msoftdrop_nom",
    "fatjet_phi": "fatbjet_phi",
    "met_pt": "PuppiMET_smeared_pt",
    "met_phi": "PuppiMET_smeared_phi",
    "met_cov00": "PuppiMET_covXX",
    "met_cov01": "PuppiMET_covXY",
    "met_cov11": "PuppiMET_covYY",
    "VBFjj_deltaEta": "VBFjj_deltaEta_nom",
    "Hbb_pt": "Hbb_pt_nom",
    "Hbb_eta": "Hbb_eta_nom",
    "Hbb_phi": "Hbb_phi_nom",
    "Hbb_mass": "Hbb_mass_nom",
}

# columns computed on the fly, mapped to (input columns, function)
# (all momenta in the skims are already rotated into the frame of the di-tau system; quantities that are available in
# the skims, such as the regressed htt_regr_*, htthbb_regr_*, httfatjet_regr_* and M_chi, are read directly)
# objects that do not exist in an event are stored in the skims with placeholders (e.g. -999, or 998001 = (-999)^2 for
# etaprod_vbfjvbfj), which would spoil the input normalization, so they are masked with the corresponding flag:
# momenta and kinematic quantities are set to 0, tagger scores to -1
_mask = lambda flag, value: flag * value  # noqa: E731
_mask_tag = lambda flag, value: flag * value + (-1) * (1 - flag)  # noqa: E731

dynamic_columns = {
    # resolved b-jets and the Hbb candidate, zeroed (tagger scores set to -1) without a resolved jet pair
    **{
        f"bjet{i}_{f}": (("hasResolvedAK4", f"bjet{i}_{f}_nom"), _mask)
        for i in [1, 2]
        for f in ["px", "py", "pz", "e"]
    },
    **{
        f"bjet{i}_{f}": (("hasResolvedAK4", f"bjet{i}_{src}"), _mask_tag)
        for i in [1, 2]
        for f, src in [("pnet_b", "btag"), ("pnet_CvsB", "btagCvB"), ("pnet_CvsL", "btagCvL"), ("HHbtag", "hhbtag")]
    },
    **{
        f"hbb_{f}": (("hasResolvedAK4", f"hbb_{f}_nom"), _mask)
        for f in ["px", "py", "pz", "e"]
    },
    "etaprod_bb": (("hasResolvedAK4", "etaprod_bb_nom"), _mask),
    # boosted fat jet, zeroed without a boosted AK8 jet
    **{
        f"fatjet_{f}": (("hasBoostedAK8", f"fatbjet_{f}_nom"), _mask)
        for f in ["px", "py", "pz", "e"]
    },
    # VBF jets and VBF pair quantities, zeroed (tagger scores set to -1) without a VBF jet pair
    **{
        f"vbfjet{i}_{f}": (("hasVBFAK4", f"vbfjet{i}_{f}_nom"), _mask)
        for i in [1, 2]
        for f in ["px", "py", "pz", "e"]
    },
    **{
        f"vbfjet{i}_pnet_QvsG": (("hasVBFAK4", f"vbfjet{i}_btagQvG"), _mask_tag)
        for i in [1, 2]
    },
    "VBFjj_mass": (("hasVBFAK4", "VBFjj_mass_nom"), _mask),
    "VBFdeltaR": (("hasVBFAK4", "VBFdeltaR_nom"), _mask),
    "etaprod_vbfjvbfj": (("hasVBFAK4", "etaprod_vbfjvbfj_nom"), _mask),
    # fox-wolfram moments, also only defined with a VBF jet pair
    "fw_s_0": (("hasVBFAK4", "fwMoment_s_0_nom"), _mask),
    "fw_T_0": (("hasVBFAK4", "fwMoment_T_0_nom"), _mask),
    "fw_1_0": (("hasVBFAK4", "fwMoment_1_0"), _mask),
    "fw_s_2": (("hasVBFAK4", "fwMoment_s_2_nom"), _mask),
}


#
# optional pre-networks
#

@dataclass
class RegressionSet:
    """
    Settings of a trained tau regression network that is run as a pre-network of the classifier.
    """

    model_files: dict[int, str]
    cont_feature_set: str
    cat_feature_set: str
    parameterize_year: bool = False
    use_reg_outputs: bool = True
    use_reg_last_layer: bool = True
    use_cls_outputs: bool = True
    use_cls_last_layer: bool = True
    fadein: tuple[int, int] = (0, 0)  # fade-in start, duration
    fine_tune: dict[str, Any] | None = None
    feed_lbn: bool = False

    def copy(self, **attrs) -> RegressionSet:
        kwargs = self.__dict__.copy()
        kwargs.update(attrs)
        return self.__class__(**kwargs)


# trained tau regression models, model files per fold, usually located in $TN_REG_MODEL_DIR
# (none available for Run3 yet; until then, the regressed quantities precomputed in the skims are used)
regression_sets: dict[str, RegressionSet] = {}


@dataclass
class LBNSet:
    """
    Settings of the Lorentz Boost Network. Input features are given in groups of four (e, px, py, pz) per particle,
    a missing energy (None) is computed from the momentum assuming a massless particle.
    """

    input_features: list[str | None]
    output_features: list[str]
    boost_mode: str
    n_particles: int
    n_restframes: int | None = None

    def copy(self, **attrs) -> LBNSet:
        kwargs = self.__dict__.copy()
        kwargs.update(attrs)
        return self.__class__(**kwargs)


lbn_sets = {
    # first Run3 version (formerly "vbf")
    "run3_v1": LBNSet(
        input_features=[
            "dau1_e", "dau1_px", "dau1_py", "dau1_pz",
            "dau2_e", "dau2_px", "dau2_py", "dau2_pz",
            "bjet1_e", "bjet1_px", "bjet1_py", "bjet1_pz",
            "bjet2_e", "bjet2_px", "bjet2_py", "bjet2_pz",
            "vbfjet1_e", "vbfjet1_px", "vbfjet1_py", "vbfjet1_pz",
            "vbfjet2_e", "vbfjet2_px", "vbfjet2_py", "vbfjet2_pz",
            "fatjet_e", "fatjet_px", "fatjet_py", "fatjet_pz",
            None, "nu1_px", "nu1_py", "nu1_pz",
            None, "nu2_px", "nu2_py", "nu2_pz",
            "htt_regr_e", "htt_regr_px", "htt_regr_py", "htt_regr_pz",
            "hbb_e", "hbb_px", "hbb_py", "hbb_pz",
            "htthbb_regr_e", "htthbb_regr_px", "htthbb_regr_py", "htthbb_regr_pz",
            "httfatjet_regr_e", "httfatjet_regr_px", "httfatjet_regr_py", "httfatjet_regr_pz",
        ],
        output_features=["E", "pt", "eta", "m", "pair_cos"],
        boost_mode="pairs",
        n_particles=10,
    ),
}
