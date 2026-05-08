#!/bin/bash

#EPS=1
#ALPHA=1
#TRAIN_ITER=2
#TEST_ITER=100
TEST_ITER=100
EPS_TYPES=(1 2 3 4)
TRAIN_ITERS_TYPES=(1 2 3 4)
ALPHA_TYPES=(1 2 3 4)
BETA_TYPES=(5 6 7 8)

ATTACK_RELATED=${TRAINER}_${CFG}

#2. dataset_related
TRAIN_DATASET=$1
SHOTS=$2

# 3. model_related 
CFG=vit_b32_ep10_batch4_2ctx_notransform
TRAINER=Meta_dap

MODEL_RELATED=${TRAINER}_${CFG}

#4. seed
SEED=$3

SEED_RELATED=seed${SEED}

# 4. path_related
#modify this
OUTPUT_DIR=output

TRAIN_DIR=${OUTPUT_DIR}/few_shot/${ATTACK_RELATED}/${MODEL_RELATED}/${TRAIN_DATASET}_shot${SHOTS}/${SEED_RELATED}

DATA=data



        if [ -d "$TRAIN_DIR" ]; then
            echo "Oops! The training results exist at ${TRAIN_DIR} (so skip this job)"
        else
            python train.py \
            --root ${DATA} \
            --seed ${SEED} \
            --trainer ${TRAINER} \
            --dataset-config-file configs/datasets/${TRAIN_DATASET}.yaml \
            --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
            --output-dir ${TRAIN_DIR} \
            --epsilon_types "${EPS_TYPES[@]}" \
            --attack_iters_types "${TRAIN_ITERS_TYPES[@]}" \
            --step_size_types "${ALPHA_TYPES[@]}" \
            --beta_types "${BETA_TYPES[@]}" \
            DATASET.NUM_SHOTS ${SHOTS} \
            ATTACK.PGD.TEST_ITER ${TEST_ITER}\

        fi