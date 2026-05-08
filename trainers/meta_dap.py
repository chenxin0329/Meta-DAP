import os.path as osp
from collections import OrderedDict
import math
import copy
import torch
import torch.nn as nn
import torchvision.models
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from zsrobust.utils import clip_img_preprocessing as preprocessing
from attack.pgd import attack_pgd
from dassl.evaluation import build_evaluator
from tqdm import tqdm
from meta_learning import MAML
from torch.autograd import grad
from autoattack import AutoAttack
import os
import re
from .imagenet_templates_1 import IMAGENET_TEMPLATES
from attack.StrategyNet import *
from attack.policy_utils import *

_tokenizer = _Tokenizer()

CUSTOM_TEMPLATES = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "OxfordFlowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "{} texture.",
    "EuroSAT": "a centered satellite photo of {}.",
    "StanfordCars": "a photo of a {}.",
    "Food101": "a photo of {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a person doing {}.",
    "ImageNet": "a photo of a {}.",
    "ImageNetSketch": "a photo of a {}.",
    "ImageNetV2": "a photo of a {}.",
    "ImageNetA": "a photo of a {}.",
    "ImageNetR": "a photo of a {}.",
}

def load_clip_to_cpu(cfg, zero_shot_model=False):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    if not zero_shot_model:
        design_details = {"trainer": 'MaPLe',
                          "vision_depth": cfg.TRAINER.meta_dap.PROMPT_DEPTH,
                          "language_depth": cfg.TRAINER.meta_dap.PROMPT_DEPTH,
                          "vision_ctx": cfg.TRAINER.meta_dap.N_CTX,
                          "language_ctx": cfg.TRAINER.meta_dap.N_CTX,
                          "maple_length": cfg.TRAINER.meta_dap.N_CTX}
        model = clip.build_model(state_dict or model.state_dict(), design_details)
    else:
        design_details = {"trainer": 'IVLP',
                          "vision_depth": 0,
                          "language_depth": 0,
                          "vision_ctx": 0,
                          "language_ctx": 0,
                          "maple_length": 0}
        model = clip.build_model(state_dict or model.state_dict(), design_details)
        return model
    return model


# def gradient_update(model, loss1, loss2, loss3, grad_func=None):
#     diff_params = [p for p in model.parameters() if p.requires_grad]
#
#     grad_params1 = grad(loss1, diff_params, retain_graph=True, create_graph=True, allow_unused=True)
#     grad_params2 = grad(loss2, diff_params, retain_graph=True, create_graph=True, allow_unused=True)
#     grad_params3 = grad(loss3, diff_params, retain_graph=True, create_graph=True, allow_unused=True)
#
#     gradients = []
#     grad_counter = 0
#     # Handles gradients for non-differentiable parameters
#     for name, param in model.named_parameters():
#         if param.requires_grad:
#             gradient1 = grad_params1[grad_counter]
#             gradient2 = grad_params2[grad_counter]
#             gradient3 = grad_params3[grad_counter]
#
#
#             if grad_func:
#                 if gradient2 is None:
#                     gradient = grad_func(model, gradient1.type(grad_func.dtype), gradient2, gradient3.type(grad_func.dtype), name)
#                 elif gradient3 is None:
#                     gradient = grad_func(model, gradient1.type(grad_func.dtype), gradient2.type(grad_func.dtype), gradient3, name)
#                 elif gradient1 is not None and gradient2 is not None and gradient3 is not None:
#                     gradient = grad_func(model, gradient1.type(grad_func.dtype), gradient2.type(grad_func.dtype), gradient3.type(grad_func.dtype), name)
#                 else:
#                     raise NotImplementedError
#             grad_counter += 1
#         else:
#             gradient = None
#         gradients.append(gradient)
#
#     if gradients is not None:
#         params = list(model.parameters())
#         if not len(gradients) == len(list(params)):
#             msg = 'WARNING:maml_update(): Parameters and gradients have different length. ('
#             msg += str(len(params)) + ' vs ' + str(len(gradients)) + ')'
#             print(msg)
#
#         for p, g in zip(params, gradients):
#             if g is not None:
#                 p.grad = g.type(p.dtype)
#     else:
#         print("Gradients are not updated!")
#
#     return model



# class VNet(nn.Module):
#     def __init__(self, cfg, clip_model):
#         super().__init__()
#         self.dtype = clip_model.dtype
#         self.n_ctx = cfg.TRAINER.meta_dap.N_CTX
#         self.depth = cfg.TRAINER.meta_dap.PROMPT_DEPTH
#         self.dim_rate = cfg.TRAINER.meta_dap.DIM_RATE
#
#         # ctx_dim=512, vision_dim=768
#         ctx_dim = clip_model.ln_final.weight.shape[0] # 512
#         vision_dim = clip_model.visual.conv1.weight.size(0) # 768
#
#         # vision_ctx_dim = vision_dim * self.n_ctx
#         # text_ctx_dim = ctx_dim * self.n_ctx
#
#
#         self.linear_vision_gamma = nn.ModuleList([
#             nn.Sequential(
#                 nn.Linear(vision_dim * 3, vision_dim // self.dim_rate, bias=False),
#                 nn.Linear(vision_dim // self.dim_rate, vision_dim, bias=False)
#             ).to(self.dtype) for _ in range(self.depth - 1)
#         ])
#
#         self.linear_proj_back_gamma1 = nn.ModuleList([
#             nn.Sequential(
#                 nn.Linear(vision_dim * 3, vision_dim // self.dim_rate, bias=False),
#                 nn.Linear(vision_dim // self.dim_rate, vision_dim, bias=False)
#             ).to(self.dtype) for _ in range(self.depth - 1)
#         ])
#         self.linear_proj_back_gamma2 = nn.ModuleList([
#             nn.Sequential(
#                 nn.Linear(ctx_dim * 3, ctx_dim // self.dim_rate, bias=False),
#                 nn.Linear(ctx_dim // self.dim_rate, ctx_dim, bias=False)
#             ).to(self.dtype) for _ in range(self.depth - 1)
#         ])
#
#         self.linear_proj_gamma1 = nn.Sequential(
#             nn.Linear(ctx_dim * 3, ctx_dim // self.dim_rate, bias=False),
#             nn.Linear(ctx_dim // self.dim_rate, ctx_dim, bias=False)
#         ).to(self.dtype)
#
#         self.linear_proj_gamma2 = nn.Sequential(
#             nn.Linear(vision_dim * 3, vision_dim // self.dim_rate, bias=False),
#             nn.Linear(vision_dim // self.dim_rate, vision_dim, bias=False)
#         ).to(self.dtype)
#
#
#         self.linear_text_gamma = nn.Sequential(
#             nn.Linear(ctx_dim * 3, ctx_dim // self.dim_rate, bias=False),
#             nn.Linear(ctx_dim // self.dim_rate, ctx_dim, bias=False)
#         ).to(self.dtype)
#
#     def forward(self, model, grad1, grad2, grad3, param_name):
#         if grad1 is None or grad2 is None:
#             raise ValueError(f"Gradient is None for param: {param_name}")
#
#         if grad1.dim()==1:
#             grad1 = grad1.unsqueeze(0)
#             grad2 = grad2.unsqueeze(0)
#             grad3 = grad3.unsqueeze(0)
#             is_1d = True
#         else:
#             is_1d = False
#
#
#         if param_name == "prompt_learner.ctx":
#             gamma_net = self.linear_text_gamma
#
#         elif param_name == "prompt_learner.proj.weight":
#             gamma_net = self.linear_proj_gamma1
#
#         elif param_name == "prompt_learner.proj.bias":
#             gamma_net = self.linear_proj_gamma2
#
#         elif "prompt_learner.compound_prompts_image" in param_name:
#             idx = int(re.findall(r"\d+", param_name)[0])
#             gamma_net = self.linear_vision_gamma[idx]
#
#         elif "prompt_learner.compound_prompt_projections." in param_name:
#             idx = int(re.findall(r"\d+", param_name)[0])
#             if param_name.endswith(".weight"):
#                 gamma_net = self.linear_proj_back_gamma1[idx]
#             elif param_name.endswith(".bias"):
#                 gamma_net = self.linear_proj_back_gamma2[idx]
#         else:
#             raise NotImplementedError(f"Unsupported param_name: {param_name}")
#
#
#         d1, d2 = grad1.shape
#         if grad2 is None:
#             input_grads = torch.cat([grad1, grad3], dim=-1)
#             gamma = torch.sigmoid(gamma_net(input_grads))
#             change_grads = grad1 + gamma * grad3
#         elif grad3 is None:
#             input_grads = torch.cat([grad1, grad2], dim=-1)
#             gamma = torch.sigmoid(gamma_net(input_grads))
#             change_grads = grad1 + gamma * grad2
#         elif grad1 is not None and grad2 is not None and grad3 is not None:
#             input_grads = torch.cat([grad1, grad2, grad3], dim=-1)
#             gamma = torch.sigmoid(gamma_net(input_grads))
#             change_grads = grad1 + gamma * grad2 + gamma * grad3
#         else:
#             return NotImplementedError
#
#         if is_1d:
#             change_grads = change_grads.squeeze(0)
#
#         return change_grads


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, compound_prompts_deeper_text):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND 将
        # Pass as the list, as nn.sequential cannot process multiple arguments in the forward pass
        combined = [x, compound_prompts_deeper_text, 0]
        outputs = self.transformer(combined)
        x = outputs[0]
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class MultiModalPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.meta_dap.N_CTX
        ctx_init = CUSTOM_TEMPLATES[cfg.DATASET.NAME]
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        # Default is 1, which is compound shallow prompting
        assert cfg.TRAINER.meta_dap.PROMPT_DEPTH >= 1, "For MaPLe, PROMPT_DEPTH should be >= 1"
        self.compound_prompts_depth = cfg.TRAINER.meta_dap.PROMPT_DEPTH  # max=12, but will create 11 such shared prompts
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init and (n_ctx) <= 4:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = n_ctx
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            # random initialization
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
        print('MaPLe design: Multi-modal Prompt Learning')
        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of MaPLe context words (tokens): {n_ctx}")

        self.proj = nn.Linear(ctx_dim, 768)
        self.proj.half()
        self.ctx = nn.Parameter(ctx_vectors)

        self.compound_prompts_image = nn.ParameterList([nn.Parameter(torch.empty(n_ctx, 768))
                                                      for _ in range(self.compound_prompts_depth - 1)])
        for single_para in self.compound_prompts_image:
            nn.init.normal_(single_para, std=0.02)

        # Also make corresponding projection layers, for each prompt
        single_layer = nn.Linear(768,ctx_dim)
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
        # create frozen CLIP
        clip_model_temp = load_clip_to_cpu(cfg,True).float().cuda()
        clip_model_temp_image = load_clip_to_cpu(cfg,True)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
            self.ZS_image_encoder = clip_model_temp_image.visual
            # Now pre-compute the frozen VL embeddings
            all_teacher_features = []
            # Using multiple text templates to ensure textual diversity during training
            for single_template in IMAGENET_TEMPLATES:
                x = [single_template.replace("{}", name) for name in classnames]
                x_tokenized = torch.cat([clip.tokenize(p) for p in x])
                text_features = clip_model_temp.encode_text(x_tokenized.cuda())
                all_teacher_features.append(text_features.unsqueeze(1))

        self.fixed_embeddings = torch.cat(all_teacher_features, dim=1).mean(dim=1)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens

    def construct_prompts(self, ctx, prefix, suffix, label=None):


        if label is not None:
            prefix = prefix[label] # shape: (1, dim)
            suffix = suffix[label] # shape: (suffix_len, dim)

        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,  # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )

        return prompts

    def forward(self):
        ctx = self.ctx # [n_ctx, ctx_dim]

        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1) #copy for every input classes

        
        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = self.construct_prompts(ctx, prefix, suffix)

        text_deep_prompts = []
        for index, layer in enumerate(self.compound_prompt_projections):
            text_deep_prompts.append(layer(self.compound_prompts_image[index]))
        # Now the other way around
        return prompts, self.proj(self.ctx), text_deep_prompts ,self.compound_prompts_image  # pass here original, as for visual 768 is required


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = MultiModalPromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image, label=None, image_support=None, label_support=None, mix_ids=None, lam=None, mixup=False, return_logits=False):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision = self.prompt_learner() #shared takes from the first layer, and deep takes from second and later layer


    
        text_features = self.text_encoder(prompts, tokenized_prompts, deep_compound_prompts_text)
        image_features = self.image_encoder(image.type(self.dtype), shared_ctx, deep_compound_prompts_vision)
        if self.prompt_learner.training and mixup:
            b_size = image.size(0)
            image_features_support = self.image_encoder(image_support.type(self.dtype), shared_ctx, deep_compound_prompts_vision)
            image_features = lam.view(b_size, 1)*image_features+(1-lam).view(b_size, 1)*image_features_support[mix_ids]
            image_features = image_features.type(self.dtype)
            label_b = label_support[mix_ids]

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = logit_scale * image_features @ text_features.t()

        if return_logits:
            return logits

        if self.prompt_learner.training:
            # Now calculate the frozen pre-trained features
            fixed_embeddings = self.prompt_learner.fixed_embeddings  # precomputed pre-trained frozen textual features
            fixed_embeddings = fixed_embeddings / fixed_embeddings.norm(dim=-1, keepdim=True)
            with torch.no_grad():
                zero_shot_features = self.prompt_learner.ZS_image_encoder(image.type(self.dtype))
                zero_shot_features = zero_shot_features / zero_shot_features.norm(dim=-1, keepdim=True)
                # Compute pre-trained frozen visual features
                zero_shot_logits = logit_scale * zero_shot_features.cuda() @ fixed_embeddings.half().cuda().t()

            if mixup:
                ce_loss = (lam * F.cross_entropy(logits, label, reduce=False) + (1 - lam) * F.cross_entropy(logits,label_b,reduce=False)).mean()
            else:
                ce_loss = F.cross_entropy(logits, label)

            return logits, zero_shot_logits, ce_loss

        else:
            return logits

def calculate_elementwise_kl_div(output1, output2):
    kl_divs=F.kl_div(F.log_softmax(output1, dim=1),
                              F.softmax(output2, dim=1),
                              reduction='batchmean')
    return kl_divs


def _get_clones(module, N):

    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


@TRAINER_REGISTRY.register()
class meta_dap(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.FAP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        # self.vnet = VNet(cfg, clip_model)

        if cfg.TRAINER.FAP.PREC == "fp32" or cfg.TRAINER.FAP.PREC == "amp":
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        # self.tokenizer = BertTokenizer.from_pretrained('./bert-base-uncased')
        # self.model.set_tokenizer(self.tokenizer)
        # self.ref_model = BertForMaskedLM.from_pretrained('./bert-base-uncased').to(self.device)
        # self.bert_attacker = BertAttack(ref_net=self.ref_model, tokenizer=self.tokenizer)

        #ADD NORMALIZE
        self.preprocessing=preprocessing

        print("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"

        for name, param in self.model.named_parameters():
            if name_to_update not in name:
                # Make sure that VPT prompts are updated
                if "VPT" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)
            else:
                if "ZS_image_encoder" in name:
                    param.requires_grad_(False)

        # Double check
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        # self.vnet.to(self.device)

        
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("MultiModalPromptLearner", self.model, self.optim, self.sched)

        self.strategy_model = ResNet18_Strategy(cfg).to(self.device)  
        self.strategy_optim = build_optimizer(self.strategy_model, cfg.STRATEGY_OPTIM)  
        self.strategy_sched = build_lr_scheduler(self.strategy_optim, cfg.STRATEGY_OPTIM)
        self.register_model("StrategyModel", self.strategy_model, self.strategy_optim, self.strategy_sched)

        # self.optim_vnet = build_optimizer(self.vnet, cfg.OPTIM_VNET)
        # self.sched_vnet = build_lr_scheduler(self.optim_vnet, cfg.OPTIM_VNET)

        # self.total_epochs = cfg.OPTIM.MAX_EPOCH
        # self.step_counter = 1

        self.adapt_lr = cfg.TRAINER.FAP.ADAPT_LR
        self.lr_ratio = cfg.TRAINER.FAP.LR_RATIO

        self.fast_adaptation = cfg.TRAINER.FAP.FAST_ADAPTATION

        self.mixup_alpha = cfg.TRAINER.FAP.MIXUP_ALPHA
        self.mixup_belta = cfg.TRAINER.FAP.MIXUP_BETA

        self.scaler = GradScaler() if cfg.TRAINER.FAP.PREC == "amp" else None # 若使用AMP，则初始化梯度缩放器

        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch) # [bs,3,224,224]

        model = self.model
        optim = self.optim
        scaler = self.scaler
        # optim_vnet = self.optim_vnet

        strategy_model = self.strategy_model
        strategy_optim = self.strategy_optim

        self.set_model_mode("train", names="StrategyModel")

        state = self.preprocessing(image)

        action_list, curpolicy, prob_list, max_curpolicy = select_action(strategy_model, state, self.cfg)

        reward, R1, R2, R3, _ = Get_reward(state, label, model, curpolicy, self.preprocessing, self.cfg)
        reward = reward.detach()

        loss_items = []
        # entropy_term = 0.0
        for j in range(len(prob_list)):
            # action_list[j][0] is the tensor of shape (B,)
            log_prob = prob_list[j].log_prob(action_list[j][0])  # shape (B,)
            loss_items.append(-log_prob * reward)
            # probs = prob_list[j].probs  # may exist; 若无可计算 -sum p log p manually
            # entropy_term = entropy_term + (-(probs * torch.log(probs + 1e-8)).sum(dim=1)).mean()

        policy_loss = torch.mean(torch.stack([x.mean() for x in loss_items]))

        strategy_optim.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(strategy_model.parameters(), max_norm=1.0)
        strategy_optim.step()

        lam = None
        self.set_model_mode("train", names="MultiModalPromptLearner")
        # delta = attack_pgd(model, self.preprocessing, image, label, alpha=self.cfg.ATTACK.PGD.ALPHA, # alpha:步长 每一步更新对抗样本时扰动的大小
        #                    attack_iters=self.cfg.ATTACK.PGD.TRAIN_ITER, epsilon=self.cfg.ATTACK.PGD.EPS) # epsilon:扰动半径
        # image_adv = self.preprocessing(image + delta)
        policy_inputs = image.clone().to(self.device)
        self.set_model_mode("eval", names="StrategyModel")

        image_clean = self.preprocessing(image)
        output_clean, output_zs, _ = self.model(image_clean, label)

        image_adv, beta_batch = Get_delta(policy_inputs, label, model, curpolicy)

        image_adv = self.preprocessing(image_adv)
        output_adv,_,adv_loss = self.model(image_adv, label)

        loss_frz = calculate_elementwise_kl_div(output_adv, output_zs)
        loss_train = calculate_elementwise_kl_div(output_adv, output_clean)

        # optim.zero_grad()
        # model = gradient_update(model, adv_loss, loss_frz, loss_train, grad_func=self.vnet)
        # optim.step()

        maml = MAML(model, lr=self.adapt_lr, first_order=self.fast_adaptation)  # meta-learner

        loss = torch.tensor(0.0)
        unique_label = torch.unique(label)
        if len(unique_label) != 1:
            query_l = unique_label[torch.randperm(len(unique_label))][0]
            query_ids = torch.where(label == query_l)[0]
            support_ids = torch.where(label != query_l)[0]
            x_support, y_support = image[support_ids], label[support_ids]
            x_query, y_query = image[query_ids], label[query_ids]

            b_size = x_query.size(0)
            lam = torch.distributions.beta.Beta(self.mixup_alpha, self.mixup_belta).sample((b_size,)).to(image.device)
            mix_ids = torch.randint(x_support.size(0), (x_query.size(0),))

            task_model = maml.clone(allow_nograd=True)

            adaptation_output_clean, adaptation_zs, adaptation_nat_loss = task_model(x_support, y_support, mixup=False)

            delta_support = attack_pgd(task_model, self.preprocessing, x_support, y_support, alpha=self.cfg.ATTACK.PGD.ALPHA,
                               attack_iters=self.cfg.ATTACK.PGD.TRAIN_ITER, epsilon=self.cfg.ATTACK.PGD.EPS)
            x_support_adv = self.preprocessing(x_support + delta_support)
            adaptation_output_adv, _, adaptation_adv_loss = task_model(x_support_adv, y_support, mixup=False)
            adaptation_loss_frz = calculate_elementwise_kl_div(adaptation_output_adv, adaptation_zs)
            adaptation_loss_train = calculate_elementwise_kl_div(adaptation_output_adv, adaptation_output_clean)


            task_model.adapt(adaptation_adv_loss, adaptation_loss_frz, adaptation_loss_train, allow_nograd=True, grad_func=none, allow_unused=True)


            output_clean2, output2_zs, nat_loss2 = task_model(x_query, y_query, x_support, y_support, mix_ids, lam=lam, mixup=True)

            delta_query = attack_pgd(task_model, self.preprocessing, x_query, y_query, alpha=self.cfg.ATTACK.PGD.ALPHA,
                                     attack_iters=self.cfg.ATTACK.PGD.TRAIN_ITER, epsilon=self.cfg.ATTACK.PGD.EPS)
            image_adv_query = self.preprocessing(x_query + delta_query)
            output_adv2, _, adv_loss2 = task_model(image_adv_query, y_query, x_support, y_support, mix_ids, lam=lam, mixup=True)

            loss = (nat_loss2 + adv_loss2) * self.lr_ratio

            optim.zero_grad()
            # optim_vnet.zero_grad()
            loss.backward()
            optim.step()
            # optim_vnet.step()

        loss_summary = {
            "loss": loss.item(),
            # "Nat_loss": nat_loss.item(),
            # "Adv_loss": adv_loss.item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    
    def test(self, split=None):
        """A generic testing pipeline."""
        
        self.set_model_mode("eval",names="MultiModalPromptLearner")

        
        self.evaluator.reset() 
        self.evaluator_adv = build_evaluator(self.cfg, lab2cname=self.lab2cname)
        self.evaluator_adv.reset() 
        torch.cuda.empty_cache() 

        if split is None: 
            split = self.cfg.TEST.SPLIT

        
        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        else:
            split = "test"  # in case val_loader is None
            data_loader = self.test_loader

        print(f"Evaluate on the *{split}* set --Adversary")

        perform_adv_test = True

        
        for batch_idx, batch in enumerate(tqdm(data_loader)):

            
            with torch.no_grad():
                input, label = self.parse_batch_test(batch) 
                output = self.model(self.preprocessing(input)) 

                self.evaluator.process(output, label) 

            torch.cuda.empty_cache()

            if perform_adv_test: 
                delta = attack_pgd(self.model, self.preprocessing, input, label, alpha=self.cfg.ATTACK.PGD.ALPHA,
                                attack_iters=self.cfg.ATTACK.PGD.TEST_ITER, epsilon=self.cfg.ATTACK.PGD.EPS)
                tmp = self.preprocessing(input + delta) 
                # classnames = [c.replace("_", " ") for c in self.dm.dataset.classnames]
                # prompt_template = CUSTOM_TEMPLATES[self.cfg.DATASET.NAME]
                # clean_texts = [prompt_template.format(classnames[y]) for y in label.cpu().tolist()]

                torch.cuda.empty_cache()
                with torch.no_grad():
                    output_adv = self.model(tmp)
                    self.evaluator_adv.process(output_adv, label) 

        results = self.evaluator.evaluate() 
        results_adv = {}

        if perform_adv_test:
            results_adv = self.evaluator_adv.evaluate() 

        
        for k, v in results.items():
            tag = f"{split}/{k}"
            self.write_scalar(tag, v, self.epoch)

        if perform_adv_test:
            for k, v in results_adv.items():
                tag = f"{split}/{k}_adv"
                self.write_scalar(tag, v, self.epoch)


        if perform_adv_test: 
            return list(results.values())[0], list(results_adv.values())[0]
        else:
            return list(results.values())[0]


    def load_model(self, directory, epoch=None): 
        if not directory: 
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        # names = self.get_model_names() 
        names = ["MultiModalPromptLearner"]

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch) 

        for name in names: 
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path) 
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "prompt_learner.token_prefix" in state_dict:
                del state_dict["prompt_learner.token_prefix"]

            if "prompt_learner.token_suffix" in state_dict:
                del state_dict["prompt_learner.token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)


