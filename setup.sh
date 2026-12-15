#!/usr/bin/env bash

action() {
    #
    # prepare local variables
    #

    local shell_is_zsh="$( [ -z "${ZSH_VERSION}" ] && echo "false" || echo "true" )"
    local this_file="$( ${shell_is_zsh} && echo "${(%):-%x}" || echo "${BASH_SOURCE[0]}" )"
    local this_dir="$( cd "$( dirname "${this_file}" )" && pwd )"
    local micromamba_url="https://micro.mamba.pm/api/micromamba/linux-64/latest"
    local pyv="3.11"
    local remote_env="$( [ -z "${TN_REMOTE_ENV}" ] && echo "false" || echo "true" )"
    local local_env="$( [ ! -z "${TN_REMOTE_ENV}" ] && echo "false" || echo "true" )"


    #
    # host and user dependent variables
    #

    local host_name="$( hostname -f 2>/dev/null || hostname )"

    # this setup is meant for CERN machines only (lxplus and its batch workers)
    if [[ "${host_name}" != *.cern.ch ]] && [[ "${host_name}" != lxplus* ]]; then
        >&2 echo "this setup works only on CERN machines (lxplus), host is '${host_name}'"
        return 1
    fi

    # in jobs, TN_DIR is the job sandbox, so software and store must be the ones of the submitting
    # session, forwarded by remote_bootstrap.sh
    if ${remote_env} && { [ -z "${TN_CONDA_DIR}" ] || [ -z "${TN_STORE_DIR}" ]; }; then
        >&2 echo "remote env '${TN_REMOTE_ENV}': TN_CONDA_DIR / TN_STORE_DIR were not forwarded to the job"
        return 1
    fi

    # only 2024 is used for now; to re-enable 2022/2023, uncomment these lines and the corresponding entries in
    # tautaunn/config.py (skim_dirs, precounter_dirs, precounter_versions, luminosities, Sample.YEAR_FLAGS)
    # export TN_SKIMS_2022="/eos/cms/store/group/phys_higgs/HHbbtautau/MergeCategorization/run3_2022_preEE"
    # export TN_SKIMS_2022EE="/eos/cms/store/group/phys_higgs/HHbbtautau/MergeCategorization/run3_2022_postEE"
    # export TN_SKIMS_2023="/eos/cms/store/group/phys_higgs/HHbbtautau/MergeCategorization/run3_2023_preBPix"
    # export TN_SKIMS_2023BPix="/eos/cms/store/group/phys_higgs/HHbbtautau/MergeCategorization/run3_2023_postBPix"
    # compact copy (re-clustered baskets, see scripts/compact_skims.py); plain copy: /eos/user/g/gcividin/HHbbtautau/...
    export TN_SKIMS_2024="/eos/user/g/gcividin/HHbbtautau_compact/MergeCategorization/run3_2024_fullYear"

    # export PRECOUNTER_2022="/eos/cms/store/group/phys_higgs/HHbbtautau/MergePreCounter/run3_2022_preEE"
    # export PRECOUNTER_2022EE="/eos/cms/store/group/phys_higgs/HHbbtautau/MergePreCounter/run3_2022_postEE"
    # export PRECOUNTER_2023="/eos/cms/store/group/phys_higgs/HHbbtautau/MergePreCounter/run3_2023_preBPix"
    # export PRECOUNTER_2023BPix="/eos/cms/store/group/phys_higgs/HHbbtautau/MergePreCounter/run3_2023_postBPix"
    export PRECOUNTER_2024="/eos/user/g/gcividin/HHbbtautau/MergePreCounter/run3_2024_fullYear"


    #
    # global variables
    #

    export TN_DIR="${this_dir}"
    export TN_DATA_DIR="${TN_DATA_DIR:-${TN_DIR}/data}"
    export TN_STORE_DIR="${TN_STORE_DIR:-${TN_DATA_DIR}/store}"
    export TN_SOFTWARE_DIR="${TN_SOFTWARE_DIR:-${TN_DATA_DIR}/software}"
    export TN_CONDA_DIR="${TN_CONDA_DIR:-${TN_SOFTWARE_DIR}/conda}"
    export TN_JOB_DIR="${TN_JOB_DIR:-${TN_DATA_DIR}/jobs}"

    # location of trained tau regression models (optional pre-network, see config.regression_sets)
    export TN_REG_MODEL_DIR="${TN_REG_MODEL_DIR:-${TN_DATA_DIR}/reg_models}"

    export TN_LOCAL_SCHEDULER="${TN_LOCAL_SCHEDULER:-true}"
    export TN_SCHEDULER_HOST="${TN_SCHEDULER_HOST:-${host_name}}"
    export TN_SCHEDULER_PORT="8088"
    export TN_WORKER_KEEP_ALIVE="${TN_WORKER_KEEP_ALIVE:-${local_env}}"

    export TN_HTCONDOR_FLAVOR="${TN_HTCONDOR_FLAVOR:-cern}"


    #
    # external variable defaults
    #

    export LANGUAGE="${LANGUAGE:-en_US.UTF-8}"
    export LANG="${LANG:-en_US.UTF-8}"
    export LC_ALL="${LC_ALL:-en_US.UTF-8}"
    export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"
    export VIRTUAL_ENV_DISABLE_PROMPT="${VIRTUAL_ENV_DISABLE_PROMPT:-1}"
    export TF_CPP_MIN_LOG_LEVEL="3"

    export MAMBA_ROOT_PREFIX="${TN_CONDA_DIR}"
    export MAMBA_EXE="${MAMBA_ROOT_PREFIX}/bin/micromamba"


    #
    # Python path and stack size
    #

    case ":${PYTHONPATH}:" in
        *":${TN_DIR}:"*) ;;
        *) export PYTHONPATH="${TN_DIR}${PYTHONPATH:+:${PYTHONPATH}}" ;;
    esac

    ulimit -s unlimited 2> /dev/null || true


    #
    # micromamba installation
    #

    local conda_missing="false"

    if [ ! -x "${TN_CONDA_DIR}/bin/micromamba" ] || \
       [ ! -f "${TN_CONDA_DIR}/etc/profile.d/micromamba.sh" ]; then
        conda_missing="true"
    fi

    if ${conda_missing} && ${remote_env}; then
        >&2 echo "no micromamba found at ${TN_CONDA_DIR}, not installing it inside a job"
        return 1
    fi

    if ${conda_missing}; then

        echo "Installing micromamba at ${TN_CONDA_DIR}"

        mkdir -p "${TN_CONDA_DIR}" || return 1

        (
            cd "${TN_CONDA_DIR}" || exit 1

            curl -fLsS "${micromamba_url}" | tar -xvj -C . "bin/micromamba" || exit 1

            ./bin/micromamba shell hook -y --root-prefix "${TN_CONDA_DIR}" \
                > "micromamba.sh" || exit 1

            mkdir -p "etc/profile.d"
            mv "micromamba.sh" "etc/profile.d/micromamba.sh" || exit 1

            cat << EOF > ".mambarc"
changeps1: false
always_yes: true
channels:
  - conda-forge
EOF
        ) || return 1

    fi


    #
    # initialize micromamba
    #

    source "${TN_CONDA_DIR}/etc/profile.d/micromamba.sh" "" || return "$?"

    micromamba activate || return "$?"

    echo "initialized conda/micromamba"


    #
    # create conda environment if necessary
    #

    if ${conda_missing}; then

        echo
        echo "Setting up conda/micromamba environment"

        micromamba install \
            libgcc \
            bash \
            "python=${pyv}" \
            git \
            git-lfs \
            || return "$?"

        micromamba clean --yes --all || return "$?"

    fi


    #
    # install Python packages
    #

    # the marker contains the hash of requirements.txt: editing the file re-triggers the installation
    # (jobs never install anything, they use the environment of the submitting session)

    if ${local_env}; then

        local req_file="${TN_DIR}/requirements.txt"
        local pip_setup_marker="${TN_CONDA_DIR}/.tautauNN_pip_$( sha256sum "${req_file}" | cut -c1-12 )"

        if [ ! -f "${pip_setup_marker}" ]; then

            echo
            echo "Setting up Python dependencies"

            python -m pip install --no-cache-dir -U \
                pip setuptools wheel \
                || return "$?"

            python -m pip install --no-cache-dir -r "${req_file}" || return "$?"

            rm -f "${TN_CONDA_DIR}"/.tautauNN_pip_*
            touch "${pip_setup_marker}" || return "$?"

            echo "Python dependencies installed successfully"

        else

            echo "Python dependencies already installed"

        fi

    fi


    #
    # law setup
    #

    export LAW_HOME="${LAW_HOME:-${TN_DIR}/.law}"
    export LAW_CONFIG_FILE="${LAW_CONFIG_FILE:-${TN_DIR}/law.cfg}"

    if which law &> /dev/null; then

        source "$( law completion )" ""

        law index -q

    fi

}

# entry point

action "$@"