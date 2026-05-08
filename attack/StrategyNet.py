import torch
import torch.nn as nn
import torch.nn.functional as F

'''
根据输入状态图像，预测出对抗攻击的参数策略
'''

# ResNet基础模块
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion *
                               planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)


        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        out += self.shortcut(x)
        out = F.relu(out)
        return out


# ResNet backbone + 多个线性头
class ResNet_Strategy(nn.Module):
    def __init__(self, block, num_blocks, cfg):
        super(ResNet_Strategy, self).__init__()

        self.in_planes = 64

        '''Backbone(特征提取部分)'''
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3,
                               stride=1, padding=1, bias=False) # 初始卷积提取低级特征
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1) # 基本残差堆叠
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2) # 下采样，提取中层语义
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2) # 更深层特征
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2) # 高级语义表示 若输入224 x 224,输出:28 x 28
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))


        # self.Attack_method = nn.Linear(512 * block.expansion, len(cfg.ATTACK.ATTACK_METHOD))
        '''四个独立的线性头，每个输出一个类别分布(softmax之后)'''
        self.Attack_epsilon = nn.Linear(512*block.expansion, len(cfg.ATTACK.EPS_TYPES))  # 对抗扰动范围
        self.Attack_iters = nn.Linear(512*block.expansion, len(cfg.ATTACK.TRAIN_ITERS_TYPES))  # 攻击迭代步数
        self.Attack_step_size = nn.Linear(512*block.expansion, len(cfg.ATTACK.ALPHA_TYPES))  # 每步扰动大小
        self.Attack_beta_size = nn.Linear(512 * block.expansion, len(cfg.ATTACK.BETA_TYPES))  # 正则
        self.saved_log_probs = []
        self.rewards = []
        self.R1s = []
        self.R2s = []
        self.R3s = []


    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        # out = F.avg_pool2d(out, 4) # 平均池化核大小为 4×4，相当于做一个粗略的降采样（从 28×28 → 7×7）
        out = self.avgpool(out)
        out = out.view(out.size(0), -1) # 展平后得到 [B, 512*7*7] = [B, 25088] 向量

        # Attack_method = self.Attack_method(out)
        Attack_epsilon = self.Attack_epsilon(out)
        Attack_iters = self.Attack_iters(out)
        Attack_step_size = self.Attack_step_size(out)
        Attack_beta=self.Attack_beta_size(out)
        return Attack_epsilon, Attack_iters, Attack_step_size, Attack_beta


def ResNet18_Strategy(cfg):
    return ResNet_Strategy(BasicBlock, [2, 2, 2, 2], cfg)






