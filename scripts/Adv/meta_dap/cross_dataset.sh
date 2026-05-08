#!/bin/bash

#ADV_TERM=cos
#EPS=1
#ALPHA=1
#TRAIN_ITER=2
#TEST_ITER=100
#LAMBDA_1=1.5
TEST_ITER=100
EPS_TYPES=(1 2 3 4)
TRAIN_ITERS_TYPES=(1 2 3 4)
ALPHA_TYPES=(1 2 3 4)
BETA_TYPES=(5 6 7 8)

ATTACK_RELATED=${TRAINER}_${CFG}

#2. dataset_related
DATASET=sun397
SHOTS=16

DATASET_RELATED=${DATASET}_shots_${SHOTS}

# 3. model_related 
CFG=vit_b32_ep5_batch4_2ctx_notransform

TRAINER=FAP

MODEL_RELATED=${TRAINER}_${CFG}

#4. seed
SEED=${1}

SEED_RELATED=seed${SEED}

# 4. path_related
#modify this
OUTPUT_DIR=output

TRAIN_DIR=${OUTPUT_DIR}/cross_dataset/imagenet_shot${SHOTS}/${ATTACK_RELATED}/${MODEL_RELATED}/${SEED_RELATED}

DATA=data

if [ -d "$TRAIN_DIR" ]; then
    echo "Oops! The training results exist at ${TRAIN_DIR} (so skip this job)"
else
    python train.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/sun397.yaml \
    --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${TRAIN_DIR} \
    --epsilon_types "${EPS_TYPES[@]}" \
    --attack_iters_types "${TRAIN_ITERS_TYPES[@]}" \
    --step_size_types "${ALPHA_TYPES[@]}" \
    --beta_types "${BETA_TYPES[@]}" \
    DATASET.NUM_SHOTS ${SHOTS} \
    ATTACK.PGD.TEST_ITER ${TEST_ITER}\

fi

# Testing section
LOADEP=5

# Test datasets array
TEST_DATASETS=(caltech101 dtd eurosat oxford_pets oxford_flowers stanford_cars food101 fgvc_aircraft ucf101)

for TEST_DATASET in "${TEST_DATASETS[@]}"
do
    TEST_DIR=${OUTPUT_DIR}/cross_dataset/evaluation/${ATTACK_RELATED}/test_dataset_${TEST_DATASET}/${MODEL_RELATED}/${SEED_RELATED}
    echo ${TEST_DIR}

    if [ -d "$TEST_DIR" ]; then
        echo "Oops! The testing results exist at ${TEST_DIR} (so skip this job)"
    else
        python train.py \
        --root ${DATA} \
        --seed ${SEED} \
        --trainer ${TRAINER} \
        --dataset-config-file configs/datasets/${TEST_DATASET}.yaml \
        --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
        --output-dir ${TEST_DIR} \
        --model-dir ${TRAIN_DIR} \
        --load-epoch ${LOADEP} \
        --eval-only \
        --epsilon_types "${EPS_TYPES[@]}" \
        --attack_iters_types "${TRAIN_ITERS_TYPES[@]}" \
        --step_size_types "${ALPHA_TYPES[@]}" \
        --beta_types "${BETA_TYPES[@]}" \
        DATASET.NUM_SHOTS ${SHOTS} \
        ATTACK.PGD.TEST_ITER ${TEST_ITER}\

    fi
done