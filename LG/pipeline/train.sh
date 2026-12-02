#!/bin/bash

# PATH Setting
script="`readlink -f "${BASH_SOURCE[0]}"`"
HOMEDIR="`dirname "$script"`"

source ${HOMEDIR}/pyenv/bin/activate

python ${HOMEDIR}/src/preprocess.py \
    --train-path ${HOMEDIR}/open/train.csv \
    --test-path ${HOMEDIR}/open/test.csv \
    --refine-dir ${HOMEDIR}/refine
rm -rf ${HOMEDIR}/model
python ${HOMEDIR}/src/train.py \
    --refine-dir ${HOMEDIR}/refine \
    --model-dir ${HOMEDIR}/model \
    --mode train
python ${HOMEDIR}/src/inference.py \
    --model-dir ${HOMEDIR}/model \
    --submission-path ${HOMEDIR}/open/sample_submission.csv \
    --output-dir ${HOMEDIR}/output
