#!/bin/bash

# 1. attack_related
#EPS=1
#ALPHA=1
#TRAIN_ITER=2
TEST_ITER=100
EPS_TYPES=(1 2 3 4)
TRAIN_ITERS_TYPES=(1 2 3 4)
ALPHA_TYPES=(1 2 3 4)
BETA_TYPES=(5 6 7 8)


ATTACK_RELATED=${TRAINER}_${CFG}
#2. dataset_related
DATASET=$1
SHOTS=16

DATASET_RELATED=${DATASET}_shots_${SHOTS}

# 3. model_related 
CFG=vit_b32_ep10_batch4_2ctx_notransform
TRAINER=meta_dap

MODEL_RELATED=${TRAINER}_${CFG}

#4. seed
SEED=${2}

SEED_RELATED=seed${SEED}

# 4. path_related
#modify this
OUTPUT_DIR=output

DATA=data

TRAIN_DIR=${OUTPUT_DIR}/base2new/train_base/${ATTACK_RELATED}/${DATASET_RELATED}/${MODEL_RELATED}/${SEED_RELATED}
TEST_DIR=${OUTPUT_DIR}/base2new/test_new/${ATTACK_RELATED}/${DATASET_RELATED}/${MODEL_RELATED}/${SEED_RELATED}

        if [ -d "$TRAIN_DIR" ]; then
            echo "Oops! The training results exist at ${TRAIN_DIR} (so skip this job)"
        else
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
            DATASET.SUBSAMPLE_CLASSES base \

        fi

        # Testing section
        LOADEP=10
        SUB=new

        if [ -d "$TEST_DIR" ]; then
            echo "Oops! The testing results exist at ${TEST_DIR} (so skip this job)"
        else
            python train.py \
            --root ${DATA} \
            --seed ${SEED} \
            --trainer ${TRAINER} \
            --dataset-config-file configs/datasets/${DATASET}.yaml \
            --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
            --output-dir ${TEST_DIR} \
            --model-dir ${TRAIN_DIR} \
            --load-epoch ${LOADEP} \
            --eval-only \
            DATASET.NUM_SHOTS ${SHOTS} \
            DATASET.SUBSAMPLE_CLASSES ${SUB}\

        fi
