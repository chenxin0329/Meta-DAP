import argparse
import torch

from dassl.utils import setup_logger, set_random_seed, collect_env_info
from dassl.config import get_cfg_default
from dassl.engine import build_trainer

import os

# custom
import datasets.oxford_pets
import datasets.oxford_flowers
import datasets.fgvc_aircraft
import datasets.dtd
import datasets.eurosat
import datasets.stanford_cars
import datasets.food101
import datasets.sun397
import datasets.caltech101
import datasets.ucf101
import datasets.imagenet

import datasets.imagenet_sketch
import datasets.imagenetv2
import datasets.imagenet_a
import datasets.imagenet_r


import trainers.zsrobust
import trainers.advmaple
import trainers.Advzsclip
import trainers.advindependentVL
import trainers.fap

def print_args(args, cfg):
    print("***************")
    print("** Arguments **")
    print("***************")
    optkeys = list(args.__dict__.keys())
    optkeys.sort()
    for key in optkeys:
        print("{}: {}".format(key, args.__dict__[key]))
    print("************")
    print("** Config **")
    print("************")
    print(cfg)


def reset_cfg(cfg, args):
    if args.root:
        cfg.DATASET.ROOT = args.root

    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir

    if args.resume:
        cfg.RESUME = args.resume

    if args.seed:
        cfg.SEED = args.seed

    if args.source_domains:
        cfg.DATASET.SOURCE_DOMAINS = args.source_domains

    if args.target_domains:
        cfg.DATASET.TARGET_DOMAINS = args.target_domains

    if args.transforms:
        cfg.INPUT.TRANSFORMS = args.transforms

    if args.trainer:
        cfg.TRAINER.NAME = args.trainer

    if args.backbone:
        cfg.MODEL.BACKBONE.NAME = args.backbone

    if args.head:
        cfg.MODEL.HEAD.NAME = args.head

    if args.epsilon_types:
        cfg.ATTACK.EPS_TYPES = args.epsilon_types

    if args.attack_iters_types:
        cfg.ATTACK.TRAIN_ITERS_TYPES = args.attack_iters_types

    if args.step_size_types:
        cfg.ATTACK.ALPHA_TYPES = args.step_size_types

    if args.beta_types:
        cfg.ATTACK.BETA_TYPES = args.beta_types


def extend_cfg(cfg):
    """
    Add new config variables.

    E.g.
        from yacs.config import CfgNode as CN
        cfg.TRAINER.MY_MODEL = CN()
        cfg.TRAINER.MY_MODEL.PARAM_A = 1.
        cfg.TRAINER.MY_MODEL.PARAM_B = 0.5
        cfg.TRAINER.MY_MODEL.PARAM_C = False
    """
    from yacs.config import CfgNode as CN

   
    # Config for zsrobust 
    cfg.TRAINER.ZSROBUST = CN()
    cfg.TRAINER.ZSROBUST.PREC = "fp16"
    cfg.TRAINER.ZSROBUST.VISUAL_PROMPT_METHOD = "padding"
    cfg.TRAINER.ZSROBUST.PROMPT_SIZE = 30
    cfg.TRAINER.ZSROBUST.ADD_PROMPT_SIZE = 5
    
    # Config for ADVMaPLe
    cfg.TRAINER.ADVMAPLE = CN()
    cfg.TRAINER.ADVMAPLE.N_CTX = 2  # number of context vectors
    cfg.TRAINER.ADVMAPLE.CTX_INIT = "a photo of a"  # initialization words
    cfg.TRAINER.ADVMAPLE.PREC = "fp16"  # fp16, fp32, am
    cfg.TRAINER.ADVMAPLE.PROMPT_DEPTH = 9 # Max 12, minimum 0, for 1 it will act as shallow MaPLe (J=1)
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"  # all, base or new
    cfg.TRAINER.ADVMAPLE.CLASSIFIER = False
    
    # Config for Adv independent Vision Language prompting (independent-vlp)
    cfg.TRAINER.ADVIVLP = CN()
    cfg.TRAINER.ADVIVLP.N_CTX_VISION = 2  # number of context vectors at the vision branch
    cfg.TRAINER.ADVIVLP.N_CTX_TEXT = 2  # number of context vectors at the language branch
    cfg.TRAINER.ADVIVLP.CTX_INIT = "a photo of a"  # initialization words (only for language prompts)
    cfg.TRAINER.ADVIVLP.PREC = "fp16"  # fp16, fp32, amp
    # If both variables below are set to 0, 0, will the config will degenerate to COOP model
    cfg.TRAINER.ADVIVLP.PROMPT_DEPTH_VISION = 9 # Max 12, minimum 0, for 0 it will act as shallow MaPLe (J=1)
    cfg.TRAINER.ADVIVLP.PROMPT_DEPTH_TEXT = 9  # Max 12, minimum 0, for 0 it will act as shallow MaPLe (J=1)
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"  # all, base or new

    # Config for FAP
    cfg.TRAINER.FAP = CN()
    cfg.TRAINER.FAP.N_CTX = 2  # number of context vectors
    cfg.TRAINER.FAP.CTX_INIT = "a photo of a"  # initialization words
    cfg.TRAINER.FAP.PREC = "fp16"  # fp16, fp32, am
    cfg.TRAINER.FAP.PROMPT_DEPTH = 9 # Max 12, minimum 0, for 1 it will act as shallow MaPLe (J=1)
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"  # all, base or new
    cfg.TRAINER.FAP.CLASSIFIER = False
    
    #add adversarial attack cfg
    cfg.ATTACK = CN()
    cfg.ATTACK.PGD = CN()
    cfg.ATTACK.PGD.EPS= 1
    cfg.ATTACK.PGD.ALPHA= 1
    cfg.ATTACK.PGD.TRAIN_ITER= 2
    cfg.ATTACK.PGD.TEST_ITER= 100
    cfg.ATTACK.PGD.ADV_TERM= "ce"
    cfg.ATTACK.PGD.LAMBDA_1= 1.0

    # add meta cfg
    cfg.TRAINER.FAP.ADAPT_LR = 0.0005
    cfg.TRAINER.FAP.LR_RATIO = 0.0005

    cfg.TRAINER.FAP.FAST_ADAPTATION = False
    cfg.TRAINER.FAP.MIXUP_ALPHA = 0.5
    cfg.TRAINER.FAP.MIXUP_BETA = 0.5

    cfg.TRAINER.FAP.DIM_RATE = 8

    cfg.OPTIM_VNET = CN()
    cfg.OPTIM_VNET.NAME = "adam"
    cfg.OPTIM_VNET.LR = 0.0003
    cfg.OPTIM_VNET.WEIGHT_DECAY = 5e-4
    cfg.OPTIM_VNET.MOMENTUM = 0.9
    cfg.OPTIM_VNET.SGD_DAMPNING = 0
    cfg.OPTIM_VNET.SGD_NESTEROV = False
    cfg.OPTIM_VNET.RMSPROP_ALPHA = 0.99
    # The following also apply to other
    # adaptive optimizers like adamw
    cfg.OPTIM_VNET.ADAM_BETA1 = 0.9
    cfg.OPTIM_VNET.ADAM_BETA2 = 0.999
    # STAGED_LR allows different layers to have
    # different lr, e.g. pre-trained base layers
    # can be assigned a smaller lr than the new
    # classification layer
    cfg.OPTIM_VNET.STAGED_LR = False
    cfg.OPTIM_VNET.NEW_LAYERS = ()
    cfg.OPTIM_VNET.BASE_LR_MULT = 0.1
    # Learning rate scheduler
    cfg.OPTIM_VNET.LR_SCHEDULER = "single_step"
    # -1 or 0 means the stepsize is equal to max_epoch
    cfg.OPTIM_VNET.STEPSIZE = (-1,)
    cfg.OPTIM_VNET.GAMMA = 0.1
    cfg.OPTIM_VNET.MAX_EPOCH = 10
    # Set WARMUP_EPOCH larger than 0 to activate warmup training
    cfg.OPTIM_VNET.WARMUP_EPOCH = -1
    # Either linear or constant
    cfg.OPTIM_VNET.WARMUP_TYPE = "linear"
    # Constant learning rate when type=constant
    cfg.OPTIM_VNET.WARMUP_CONS_LR = 1e-5
    # Minimum learning rate when type=linear
    cfg.OPTIM_VNET.WARMUP_MIN_LR = 1e-5
    # Recount epoch for the next scheduler (last_epoch=-1)
    # Otherwise last_epoch=warmup_epoch
    cfg.OPTIM_VNET.WARMUP_RECOUNT = True

    cfg.ATTACK.ATTACK_METHOD = "PGD"
    cfg.ATTACK.EPS_TYPES = [1, 2, 3, 4]
    cfg.ATTACK.TRAIN_ITERS_TYPES = [1, 2, 3, 4]
    cfg.ATTACK.ALPHA_TYPES = [1, 2, 3, 4]
    cfg.ATTACK.BETA_TYPES = [5, 6, 7, 8]

    cfg.STRATEGY_OPTIM = CN()
    cfg.STRATEGY_OPTIM.NAME = "sgd"
    cfg.STRATEGY_OPTIM.LR = 0.0035
    cfg.STRATEGY_OPTIM.MAX_EPOCH = 10
    cfg.STRATEGY_OPTIM.LR_SCHEDULER = "cosine"
    cfg.STRATEGY_OPTIM.WARMUP_EPOCH = 1
    cfg.STRATEGY_OPTIM.WARMUP_TYPE = "constant"
    cfg.STRATEGY_OPTIM.WARMUP_CONS_LR = 1e-5
    cfg.STRATEGY_OPTIM.WEIGHT_DECAY = 5e-4
    cfg.STRATEGY_OPTIM.MOMENTUM = 0.9
    cfg.STRATEGY_OPTIM.SGD_DAMPNING = 0
    cfg.STRATEGY_OPTIM.SGD_NESTEROV = False
    cfg.STRATEGY_OPTIM.RMSPROP_ALPHA = 0.99

    cfg.STRATEGY_OPTIM.ADAM_BETA1 = 0.9
    cfg.STRATEGY_OPTIM.ADAM_BETA2 = 0.999
    cfg.STRATEGY_OPTIM.STAGED_LR = False
    cfg.STRATEGY_OPTIM.NEW_LAYERS = ()
    cfg.STRATEGY_OPTIM.BASE_LR_MULT = 0.1
    cfg.STRATEGY_OPTIM.STEPSIZE = (-1,)
    cfg.STRATEGY_OPTIM.GAMMA = 0.99
    cfg.STRATEGY_OPTIM.WARMUP_MIN_LR = 1e-5
    cfg.STRATEGY_OPTIM.WARMUP_RECOUNT = True




    
def setup_cfg(args):
    cfg = get_cfg_default()
    extend_cfg(cfg)

    # 1. From the dataset config file
    if args.dataset_config_file:
        cfg.merge_from_file(args.dataset_config_file)

    # 2. From the method config file
    if args.config_file:
        cfg.merge_from_file(args.config_file)

    # 3. From input arguments
    reset_cfg(cfg, args)

    # 4. From optional input arguments
    cfg.merge_from_list(args.opts)

    cfg.freeze()

    return cfg


def main(args):
    cfg = setup_cfg(args)
    if cfg.SEED >= 0:
        print("Setting fixed seed: {}".format(cfg.SEED))
        set_random_seed(cfg.SEED)
    setup_logger(cfg.OUTPUT_DIR)

    if torch.cuda.is_available() and cfg.USE_CUDA:
        torch.backends.cudnn.benchmark = True

    print_args(args, cfg)
    print("Collecting env info ...")
    print("** System info **\n{}\n".format(collect_env_info()))

    trainer = build_trainer(cfg)

    if args.eval_only:
        trainer.load_model(args.model_dir, epoch=args.load_epoch)
        trainer.test()
        return

    if not args.no_train:
        trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="", help="path to dataset")
    parser.add_argument("--output-dir", type=str, default="", help="output directory")
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="checkpoint directory (from which the training resumes)",
    )
    parser.add_argument(
        "--seed", type=int, default=-1, help="only positive value enables a fixed seed"
    )
    parser.add_argument(
        "--source-domains", type=str, nargs="+", help="source domains for DA/DG"
    )
    parser.add_argument(
        "--target-domains", type=str, nargs="+", help="target domains for DA/DG"
    )
    parser.add_argument(
        "--transforms", type=str, nargs="+", help="data augmentation methods"
    )
    parser.add_argument(
        "--config-file", type=str, default="", help="path to config file"
    )
    parser.add_argument(
        "--dataset-config-file",
        type=str,
        default="",
        help="path to config file for dataset setup",
    )
    parser.add_argument("--trainer", type=str, default="", help="name of trainer")
    parser.add_argument("--backbone", type=str, default="", help="name of CNN backbone")
    parser.add_argument("--head", type=str, default="", help="name of head")
    parser.add_argument("--eval-only", action="store_true", help="evaluation only")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="",
        help="load model from this directory for eval-only mode",
    )
    parser.add_argument(
        "--load-epoch", type=int, help="load model weights at this epoch for evaluation"
    )
    parser.add_argument(
        "--no-train", action="store_true", help="do not call trainer.train()"
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="modify config options using the command-line",
    )
    parser.add_argument('--epsilon_types', type=int, nargs='*', default=[1, 2, 3, 4])
    parser.add_argument('--attack_iters_types', type=int, nargs='*', default=[1, 2, 3, 4])
    parser.add_argument('--step_size_types', type=int, nargs='*', default=[1, 2, 3, 4])
    parser.add_argument('--beta_types', type=int, nargs=4, default=[5, 6, 7, 8])
    args = parser.parse_args()
    main(args)
