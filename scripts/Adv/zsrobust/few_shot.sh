#!/bin/bash

# custom config
DATA=data
TRAINER=zsrobust
DATASET=$1
SHOTS=$2
CFG=vit_b32_ep10_batch4
SEED=$3

#EPS=1
#ALPHA=1
#TRAIN_ITER=2
#TEST_ITER=100
TEST_ITER=100
EPS_TYPES=(1 2 3 4)
TRAIN_ITERS_TYPES=(1)
ALPHA_TYPES=(1)
BETA_TYPES=(5 6 7 8)


OUTPUT_DIR=output


    # Training
TRAIN_DIR=${OUTPUT_DIR}/few_shot/${DATASET}/shots_${SHOTS}/${TRAINER}/${CFG}/seed${SEED}

if [ -d "$TRAIN_DIR" ]; then
    echo "Oops! The results exist at ${TRAIN_DIR} (so skip this job)"
else
    echo "Starting training for ${DATASET}..."
    python train.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${TRAIN_DIR} \
    --epsilon_types "${EPS_TYPES[@]}" \
    --attack_iters_types "${TRAIN_ITERS_TYPES[@]}" \
    --step_size_types "${ALPHA_TYPES[@]}" \
    --beta_types "${BETA_TYPES[@]}" \
    DATASET.NUM_SHOTS ${SHOTS} \
    ATTACK.PGD.TEST_ITER ${TEST_ITER} \
    
fi