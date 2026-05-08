import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy
import copy
from dassl.optim import build_optimizer, build_lr_scheduler
from torch.distributions import Categorical, Bernoulli
from zsrobust.utils import clip_img_preprocessing as preprocessing
import numpy as np


device = 'cuda' if torch.cuda.is_available() else 'cpu'


# 把策略网络输出的离散动作索引映射回具体超参数
def _get_all_policies(espilon_id_list, attack_iters_id_list, step_size_id_list, beta_id_list, cfg):
    policies = []
    espilon_id_list = espilon_id_list[0].cpu().numpy()
    attack_iters_id_list = attack_iters_id_list[0].cpu().numpy()
    step_size_id_list = step_size_id_list[0].cpu().numpy()
    beta_id_list = beta_id_list[0].cpu().numpy()

    for n in range(len(espilon_id_list)):
        sub_policy = {}
        all_policy = {}

        all_policy['epsilon'] = cfg.ATTACK.EPS_TYPES[espilon_id_list[n]]
        all_policy['attack_iters'] = cfg.ATTACK.TRAIN_ITERS_TYPES[attack_iters_id_list[n]]
        all_policy['step_size'] = cfg.ATTACK.ALPHA_TYPES[step_size_id_list[n]]
        all_policy['beta'] = cfg.ATTACK.BETA_TYPES[beta_id_list[n]]

        sub_policy[n] = all_policy
        policies.append(sub_policy)

    return policies

def select_action(policy_model, state, cfg):
    outputs = policy_model(state)
    espilon_id_list = []
    attack_iters_id_list = []
    step_size_id_list = []
    beta_id_list = []
    prob_list = []
    action_list = []

    max_espilon_id_list = []
    max_attack_iters_id_list = []
    max_step_size_id_list = []
    max_beta_id_list=[]
    temp_saved_log_probs = []
    for id in range(4):
        logits = outputs[id]
        # print("Logits:", logits.data)
        # # 检查 logits 是否有 NaN 或 Inf
        # print("Logits has NaN:", torch.isnan(logits).any())
        # print("Logits has Inf:", torch.isinf(logits).any())
        probs = F.softmax(logits, dim=-1)
        max_probs = probs.data.clone()
        m = Categorical(probs)

        prob_list.append(m)
        action = m.sample()

        max_action = max_probs.max(1)[1]
        # print(action.shape)
        mode = id % 5
        if mode == 0:
            espilon_id_list.append(action)
            max_espilon_id_list.append(max_action)
        elif mode == 1:
            attack_iters_id_list.append(action)
            max_attack_iters_id_list.append(max_action)
        elif mode == 2:
            step_size_id_list.append(action)
            max_step_size_id_list.append(max_action)
        elif mode == 3: # 正则权重
            beta_id_list.append(action)
            max_beta_id_list.append(max_action)
        temp_saved_log_probs.append(m.log_prob(action))
    # policy_model.saved_log_probs.append([lp.detach().cpu() for lp in temp_saved_log_probs])
    policy_model.saved_log_probs.append(temp_saved_log_probs)
    curpolicy = _get_all_policies(espilon_id_list, attack_iters_id_list, step_size_id_list, beta_id_list, cfg)
    max_curpolicy = _get_all_policies(max_espilon_id_list, max_attack_iters_id_list,
                                      max_step_size_id_list, max_beta_id_list, cfg)
    action_list.append(espilon_id_list)
    action_list.append(attack_iters_id_list)
    action_list.append(step_size_id_list)
    action_list.append(beta_id_list)

    return action_list, curpolicy, prob_list, max_curpolicy

def train_target_model(input_batch, delta, y_batch, copy_target_model, beta_batch, preprocessing, cfg):

    X, Y = input_batch.to(device), y_batch.to(device)
    criterion_kl_not_sum = nn.KLDivLoss(size_average=False, reduce=False)
    delta=delta.to(device)
    batch_size = len(X)
    # criterion_kl_not_sum = nn.KLDivLoss(size_average=False, reduce=False)
    # target_lr = FAP.sched.get_lr()[0]
    # optimizer = optim.SGD(copy_target_model.parameters(), lr=target_lr, momentum=0.9, weight_decay=args.weight_decay)
    # copy_target_model.to(device)
    optimizer = build_optimizer(copy_target_model, cfg.OPTIM)

    # 前向传播
    copy_target_model.train()
    optimizer.zero_grad()

    clean_outputs = copy_target_model(preprocessing(X), return_logits=True)

    loss_natural = F.cross_entropy(clean_outputs, Y)
    all_loss_robust = beta_batch * torch.sum(
        criterion_kl_not_sum(F.log_softmax(copy_target_model(X + delta, return_logits=True), dim=1),
                             F.softmax(copy_target_model(X, return_logits=True), dim=1)), dim=1)
    loss_robust = (1.0 / batch_size) * torch.sum(all_loss_robust, dim=0)
    loss = loss_natural + loss_robust
    loss.backward()
    optimizer.step()
    # awp_adversary.restore(awp)
    return copy_target_model

def Attack_policy_batch(input_batch, y_batch, target_model, policies):
    target_model.eval()
    criterion = nn.CrossEntropyLoss()
    X, y = input_batch.cuda(), y_batch.cuda()
    delta_batch = torch.zeros_like(X).cuda()
    std = torch.tensor((1.0, 1.0, 1.0)).view(3, 1, 1).cuda()
    alpha_batch = []
    epsilon_batch = []
    attack_iters_batch = []
    beta_batch = []
    for ii in range(len(policies)):
        epsilon = (policies[ii][ii]['epsilon'] / 255.)/std
        epsilon_batch.append(epsilon.cpu().numpy())

        alpha = (policies[ii][ii]['step_size'] / 255.)/std
        alpha_batch.append(alpha.cpu().numpy())
        attack_iters = policies[ii][ii]['attack_iters']
        temp_batch = torch.randint(attack_iters, attack_iters + 1, (3, 1, 1))
        attack_iters_batch.append(temp_batch.cpu().numpy())
        beta = policies[ii][ii]['beta']
        beta_batch.append(beta)
    alpha_batch = torch.from_numpy(numpy.array(alpha_batch)).cuda()
    epsilon_batch = torch.from_numpy(numpy.array(epsilon_batch)).cuda()
    attack_iters_batch = torch.from_numpy(numpy.array(attack_iters_batch)).cuda()
    beta_batch = torch.from_numpy(numpy.array(beta_batch)).cuda()


    max_attack_iters = torch.max(attack_iters_batch).cpu().numpy()
    delta_batch.uniform_(-1.0 / 255., 1.0 / 255.)
    delta_batch = clamp(delta_batch, lower_limit - X, upper_limit - X)
    delta_batch.requires_grad = True
    for _ in range(max_attack_iters):
        output = target_model(preprocessing(X + delta_batch), return_logits=True)
        output_clean = target_model(preprocessing(X), return_logits=True)
        mask_bacth = attack_iters_batch.ge(1).float()
        # loss = criterion(output, y)
        loss = F.kl_div(F.log_softmax(output, dim=1), F.softmax(output_clean, dim=1), reduction='batchmean')
        loss.backward()
        grad = delta_batch.grad.detach()
        delta_batch.data = clamp(delta_batch + mask_bacth * alpha_batch * torch.sign(grad), -epsilon_batch,
                                 epsilon_batch)
        delta_batch.data = clamp(delta_batch, lower_limit - X, upper_limit - X)
        attack_iters_batch = attack_iters_batch - 1
        delta_batch.grad.zero_()
    delta_batch = delta_batch.detach()

    return delta_batch,beta_batch


lower_limit, upper_limit = 0, 1
def clamp(X, lower_limit, upper_limit):
    return torch.max(torch.min(X, upper_limit), lower_limit)

def attack_pgd1(model, preprocessing, X, y, epsilon, alpha, attack_iters,
               norm= "l_inf"):

    delta = torch.zeros_like(X).cuda()
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0),-1)
        n = d_flat.norm(p=2,dim=1).view(delta.size(0),1,1,1)
        r = torch.zeros_like(n).uniform_(0, 1)
        delta *= r/n*epsilon
    else:
        raise ValueError
    delta = clamp(delta, lower_limit-X, upper_limit-X)
    delta.requires_grad = True

    for _ in range(attack_iters):
        output = model(preprocessing(X + delta), return_logits=True)

        # loss = F.cross_entropy(output, y)
        output_clean = model(preprocessing(X), return_logits=True)
        loss = F.kl_div(F.log_softmax(output, dim=1), F.softmax(output_clean, dim=1), reduction='batchmean')
        loss.backward()
        grad = delta.grad.detach()
        d = delta[:, :, :, :]
        g = grad[:, :, :, :]
        x = X[:, :, :, :]
        if norm == "l_inf":
            d = torch.clamp(d + alpha * torch.sign(g), min=-epsilon, max=epsilon)
        elif norm == "l_2":
            g_norm = torch.norm(g.view(g.shape[0],-1),dim=1).view(-1,1,1,1)
            scaled_g = g/(g_norm + 1e-10)
            d = (d + scaled_g*alpha).view(d.size(0),-1).renorm(p=2,dim=0,maxnorm=epsilon).view_as(d)
        d = clamp(d, lower_limit - x, upper_limit - x)
        delta.data[:, :, :, :] = d
        delta.grad.zero_()

    return delta

def Get_delta(input_batch, y_batch, target_model, action):
    target_model.eval()
    inputs, targets = input_batch.to(device), y_batch.to(device)
    delta,beta_batch = Attack_policy_batch(input_batch, y_batch, target_model, action)
    target_model.train()

    return inputs + delta,beta_batch

# 用于强化学习策略评估的奖励函数计算 R1:clean loss + β·KL R2:对抗准确率 R3:干净准确率
def Get_reward(input_batch, y_batch, target_model, action, preprocessing, cfg):
    target_model.eval()
    criterion_kl_not_sum = nn.KLDivLoss(size_average=False, reduce=False)
    inputs, targets = input_batch.to(device), y_batch.to(device)
    batch_size = len(inputs)
    # 生成对抗样本扰动
    delta,beta_batch = Attack_policy_batch(input_batch, y_batch, target_model, action) # 根据当前策略生成对抗样本
    # 计算当前模型对clean与adv的损失组合
    with torch.no_grad():
        ori_clean_output = target_model(preprocessing(inputs), return_logits=True) # clean
        output = target_model(preprocessing(inputs + delta), return_logits=True)   # adv
    loss_natural = F.cross_entropy(ori_clean_output, targets)
    all_loss_robust = beta_batch * torch.sum(
        criterion_kl_not_sum(F.log_softmax(output, dim=1), F.softmax(ori_clean_output, dim=1)), dim=1)
    loss_robust = (1.0 / batch_size) * torch.sum(all_loss_robust, dim=0)  # R1的奖励函数:自然+对抗

    R1 = loss_natural + loss_robust
    R1 = torch.clamp(R1, 0, 20)

    # 深拷贝模型 做一次更新
    copy_target_model = copy.deepcopy(target_model)
    copy_target_model.train()
    copy_target_model = train_target_model(inputs, delta, targets, copy_target_model, beta_batch, preprocessing, cfg)
    # 用固定 ε/α 做一次标准 PGD 测试
    epsilon = 1 / 255.
    alpha = 1 / 255.
    pgd_delta = attack_pgd1(copy_target_model, preprocessing, inputs, targets, epsilon, alpha, 2)
    # 测试 adapted 模型在对抗与干净样本上的准确率
    copy_target_model.eval()
    with torch.no_grad():
        R2_output = copy_target_model(preprocessing(inputs + pgd_delta), return_logits=True)
        clean_output = copy_target_model(preprocessing(inputs), return_logits=True)

    # R2:adv acc R3:clean acc
    R2 = (R2_output.max(1)[1] == targets).sum().item()
    R3 = (clean_output.max(1)[1] == targets).sum().item()

    test_n = targets.size(0)
    R2 = (R2) / test_n * 8
    # R3 = (R3) / test_n * 2

    R2 = torch.clamp(torch.tensor(R2), -20, 20)
    R3 = torch.clamp(torch.tensor(R3), -20, 20)

    return (R1 + R2), R1, R2, R3, inputs + delta





