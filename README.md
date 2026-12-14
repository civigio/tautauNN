# tautauNN

Training pipeline for the non-resonant HH → bb𝛕𝛕 search at CMS.

## Setup

```shell
source setup.sh
```

## Command example (from Filip)

```shell
source /afs/cern.ch/user/f/fbilandz/.bashrc
cd /afs/cern.ch/work/f/fbilandz/tautauNN && source setup.sh
law run ExportEnsembleWrapper --version Prod_26_03-22-23 --lbn-set vbf --optimizer adamw --learning-rate 0.001 --activation elu --l2-norm 500 --batch-norm true --dropout-rate 0.3 --connection-type dense --unit 128,128,256,256,256,128,128 --batch-size 4096 --folds $1 --label-set vbf --cont-feature-set vbf_b --cat-feature-set vbf --selection-set baseline --label-set quad --seeds 1,2,3,4,5 --sample-set vbf_v3
```