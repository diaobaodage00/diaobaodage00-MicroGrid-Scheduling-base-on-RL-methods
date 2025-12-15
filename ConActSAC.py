import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
import warnings
import yaml
import collections
import random
import time
import os
warnings.filterwarnings("ignore")  # 忽略告警


def weights_init_(m, gain=1.0):  # 网络权重正交初始化
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.orthogonal_(m.weight, gain=gain)  # 权重矩阵双随机
        torch.nn.init.constant_(m.bias, 0)  # 偏置项
    return


class SACActorNet(nn.Module):
    def __init__(self, state_dim=0, hidden_dim=128, action_dim=1):
        super(SACActorNet, self).__init__()
        self.actor_mean = nn.Sequential(nn.Linear(state_dim, hidden_dim * 2), nn.ReLU(),
                                        nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
                                        nn.Linear(hidden_dim, action_dim))    # actor均值网络

        self.actor_std = nn.Sequential(nn.Linear(state_dim, hidden_dim * 2), nn.ReLU(),
                                       nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
                                       nn.Linear(hidden_dim, action_dim))    # actor方差网络
        self.apply(weights_init_)  # 正交初始化
        return

    def forward(self, x, train=True):
        if train:
            mu = self.actor_mean(x)  # 计算actor分布均值
            mu = torch.clamp(mu, -6, 6)
            std = self.actor_std(x)  # 计算actor分布的方差
            std = torch.clamp(std, -16, 2)
            std = std.exp()
            dist = torch.distributions.Normal(mu, std)  # 构建正态分布
            normal_sample = dist.rsample()  # 正态分布采样
            log_prob = dist.log_prob(normal_sample)  # 计算概率对数
            action = torch.tanh(normal_sample)  # 计算动作
            log_prob = log_prob - torch.log(1 - torch.tanh(action).pow(2) + 1e-7)  # 动作概率边界修正
            log_prob = torch.clamp(log_prob, -20, 2)
            return action, log_prob, mu, std
        else:
            mu = self.actor_mean(x)  # 计算actor分布均值
            mu = torch.clamp(mu, -6, 6)
            std = self.actor_std(x)  # 计算actor分布的方差
            std = torch.clamp(std, -16, 2)
            std = std.exp()
            dist = torch.distributions.Normal(mu, std)  # 构建正态分布
            log_prob = dist.log_prob(mu)  # 计算概率对数
            action = torch.tanh(mu)  # 计算动作
            log_prob = log_prob - torch.log(1 - torch.tanh(action).pow(2) + 1e-7)  # 动作概率边界修正
            log_prob = torch.clamp(log_prob, -20, 2)
            return action, log_prob, mu, std


class SACCriticNet(nn.Module):
    def __init__(self, state_dim=0, hidden_dim=128, action_dim=1):
        super(SACCriticNet, self).__init__()
        self.critic = nn.Sequential(nn.Linear(state_dim + action_dim, hidden_dim * 2), nn.ReLU(),
                                    nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
                                    nn.Linear(hidden_dim, 1))  # Critic网络
        self.apply(weights_init_)  # 正交初始化
        return

    def forward(self, x, a):
        cat = torch.cat([x, a], dim=1)
        return self.critic(cat)


class ReplayBuffer:
    def __init__(self, capacity=0):
        self.states_buffer = collections.deque(maxlen=capacity)    # 状态经验回放池
        self.actions_buffer = collections.deque(maxlen=capacity)    # 动作经验回放池
        self.log_probs_buffer = collections.deque(maxlen=capacity)    # 动作概率经验回放池
        self.rewards_buffer = collections.deque(maxlen=capacity)    # 奖励经验回放池
        self.next_states_buffer = collections.deque(maxlen=capacity)    # 下一状态经验回放池
        self.dones_buffer = collections.deque(maxlen=capacity)    # 是否结束经验回放池
        return

    def add(self, state=0, action=0, log_prob=0, reward=0, next_state=0, done=0):
        self.states_buffer.append(state)    # 添加状态
        self.actions_buffer.append(action)  # 添加动作
        self.log_probs_buffer.append(log_prob)  # 添加动作概率对数
        self.rewards_buffer.append(reward)  # 添加奖励
        self.next_states_buffer.append(next_state)  # 添加下一状态
        self.dones_buffer.append(done)  # 添加结束
        return

    def sample(self, index_list=np.array([0])):
        # 经验数据
        transitions = {'states': [], 'actions': [], 'log_probs': [], 'rewards': [], 'next_states': [], 'dones': []}
        for index in index_list:
            # 每一步经验
            transitions['states'].append(self.states_buffer[index])
            transitions['actions'].append(self.actions_buffer[index])
            transitions['log_probs'].append(self.log_probs_buffer[index])
            transitions['rewards'].append(self.rewards_buffer[index])
            transitions['next_states'].append(self.next_states_buffer[index])
            transitions['dones'].append(self.dones_buffer[index])
        # 列表转数组
        transitions['states'] = np.array(transitions['states'])
        transitions['actions'] = np.array(transitions['actions'])
        transitions['log_probs'] = np.array(transitions['log_probs'])
        transitions['rewards'] = np.array(transitions['rewards'])
        transitions['next_states'] = np.array(transitions['next_states'])
        transitions['dones'] = np.array(transitions['dones'])
        return transitions

    def size(self):
        return len(self.states_buffer)  # 返回经验回放池大小


class SACContinuous:
    def __init__(self, device='cpu', config='/config.yaml'):
        fileNamePath = os.path.split(os.path.realpath(__file__))[0]  # 程序路径
        f = open(fileNamePath + config, 'r', encoding='utf-8')  # 读取yaml文件
        cont = f.read()
        f.close()
        self.config = yaml.load(cont, Loader=yaml.FullLoader)
        hidden_dim = 128

        state_dim = self.config['ReinforcementLearning']['state_dim']  # 状态维度
        action_dim = self.config['ReinforcementLearning']['action_dim']  # 动作维度
        self.actor_lr = self.config['ReinforcementLearning']['actor_lr']  # actor网络学习率
        self.critic_lr = self.config['ReinforcementLearning']['critic_lr']  # critic网络学习率
        self.alpha_lr = self.config['ReinforcementLearning']['alpha_lr']  # alpha学习率
        self.buffer_size = self.config['ReinforcementLearning']['buffer_size']  # 经验回放池大小

        self.actor = SACActorNet(state_dim, hidden_dim, action_dim).to(device)  # actor网络
        self.critic_1 = SACCriticNet(state_dim, hidden_dim, action_dim).to(device)  # 第一个Q网络
        self.critic_2 = SACCriticNet(state_dim, hidden_dim, action_dim).to(device)  # 第二个Q网络
        self.target_critic_1 = SACCriticNet(state_dim, hidden_dim, action_dim).to(device)  # 第一个目标Q网络
        self.target_critic_2 = SACCriticNet(state_dim, hidden_dim, action_dim).to(device)  # 第二个目标Q网络
        self.replay_buffer = ReplayBuffer(self.buffer_size)  # 经验回放池

        # 令目标Q网络的初始参数和Q网络一样
        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=self.critic_lr)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=self.critic_lr)

        # 使用alpha的log值,可以使训练结果比较稳定
        self.log_alpha = torch.tensor(-1, dtype=torch.float32)
        self.log_alpha.requires_grad = True  # 可以对alpha求梯度
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.alpha_lr)

        self.gamma = self.config['ReinforcementLearning']['gamma']  # 强化学习折扣率
        self.tau = self.config['ReinforcementLearning']['tau']  # 强化学习软更新率
        self.target_entropy = -torch.tensor(action_dim, dtype=torch.float)  # 目标熵的大小
        self.reward_range = self.config['ReinforcementLearning']['reward_range']  # 奖励范围
        self.reward_mean = self.config['ReinforcementLearning']['reward_mean']  # 奖励范围
        self.device = device
        return

    def take_action(self, state, train=True):  # 计算动作
        state = torch.tensor(np.array(state), dtype=torch.float).to(self.device)  # 观测状态
        action, log_prob, mu, std = self.actor(state, train)  # 计算动作、概率
        return action.item(), log_prob.item(), mu.item(), std.item()

    def calc_target(self, rewards, next_states, dones):  # 计算目标Q值
        next_actions, log_prob, mu, std = self.actor(next_states)    # 计算下一状态动作、概率
        entropy = -log_prob  # 计算熵
        q1_value = self.target_critic_1(next_states, next_actions)  # 计算网络1的动作价值函数
        q2_value = self.target_critic_2(next_states, next_actions)  # 计算网络2的动作价值函数
        next_value = torch.min(q1_value, q2_value) + self.log_alpha.exp() * entropy  # 计算下一状态价值
        td_target = rewards + self.gamma * next_value * (1 - dones)  # 计算目标价值
        return td_target

    def soft_update(self, net, target_net):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)   # 软更新参数
        return

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions'], dtype=torch.float).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        rewards = (rewards - self.reward_mean) / self.reward_range  # 奖励放缩，利于训练
        r_max, r_mean, r_min = torch.max(rewards), torch.mean(rewards), torch.min(rewards)

        # 更新两个Q网络
        td_target = self.calc_target(rewards, next_states, dones)  # TD的误差
        critic_1_loss = torch.mean(torch.pow(self.critic_1(states, actions) - td_target.detach(), 2))
        critic_2_loss = torch.mean(torch.pow(self.critic_2(states, actions) - td_target.detach(), 2))
        self.critic_1.train()
        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_1_optimizer.param_groups[0]["params"], 0.5)  # actor梯度裁剪
        self.critic_1_optimizer.step()
        self.critic_1.eval()

        self.critic_2.train()
        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_2_optimizer.param_groups[0]["params"], 0.5)  # actor梯度裁剪
        self.critic_2_optimizer.step()
        self.critic_2.eval()

        q_max = torch.max(torch.min(self.critic_1(states, actions), self.critic_2(states, actions)))
        q_mean = torch.mean(torch.min(self.critic_1(states, actions), self.critic_2(states, actions)))
        q_min = torch.min(torch.min(self.critic_1(states, actions), self.critic_2(states, actions)))

        # 更新策略网络
        actions, log_probs, mu, std = self.actor(states)  # 随机计算动作和概率
        entropy = -log_probs  # 计算熵
        q1_value = self.critic_1(states, actions)
        q2_value = self.critic_2(states, actions)
        actor_loss = torch.mean(-self.log_alpha.exp() * entropy - torch.min(q1_value, q2_value))  # 最大化动作价值函数
        self.actor.train()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_optimizer.param_groups[0]["params"], 0.5)  # actor梯度裁剪
        self.actor_optimizer.step()
        self.actor.eval()

        # 更新alpha值
        alpha_loss = torch.mean((entropy - self.target_entropy).detach() * self.log_alpha.exp())  # 计算alpha的损失函数
        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.log_alpha_optimizer.param_groups[0]["params"], 0.5)  # actor梯度裁剪
        self.log_alpha_optimizer.step()

        # 价值函数软更新
        self.soft_update(self.critic_1, self.target_critic_1)
        self.soft_update(self.critic_2, self.target_critic_2)

        return (critic_1_loss.item() + critic_2_loss.item()) / 2, actor_loss.item(), alpha_loss.item(), \
               q_max.item(), q_mean.item(), q_min.item(), r_max, r_mean, r_min, torch.mean(entropy).item(), \
               torch.mean(mu).item(), torch.mean(std).item()

    def save_model(self, filenamepath='/model/', agent_name=''):
        fileNamePath = os.path.split(os.path.realpath(__file__))[0]
        try:
            # 保存网络参数
            torch.save({'actor': self.actor.state_dict(),
                        'critic_1': self.critic_1.state_dict(),
                        'critic_2': self.critic_2.state_dict()},
                       fileNamePath + filenamepath + agent_name + '.h5')
            create_time = os.path.getctime(fileNamePath + filenamepath + agent_name + '.h5')
            print('保存时间: ', time.localtime(create_time))
        except:
            print('无路径，未保存')
        return

    def load_model(self, filenamepath='/model/', agent_name=''):
        fileNamePath = os.path.split(os.path.realpath(__file__))[0]
        try:
            create_time = os.path.getctime(fileNamePath + filenamepath + agent_name + '.h5')
            print('保存时间: ', time.localtime(create_time))
            # 下载网络参数
            model = torch.load(fileNamePath + filenamepath + agent_name + '.h5')
            self.actor.load_state_dict(model['actor'])
            self.critic_1.load_state_dict(model['critic_1'])
            self.critic_2.load_state_dict(model['critic_2'])
            self.target_critic_1.load_state_dict(model['critic_1'])
            self.target_critic_2.load_state_dict(model['critic_2'])
        except:
            print('无路径，随机初始化')
        return

    def lr_decay(self, step=0, episodes=10000):  # 学习率衰减
        actor_lr = self.actor_lr * (1 - step / episodes)  # 计算actor的学习率
        self.actor_optimizer.param_groups[0]['lr'] = actor_lr

        critic_lr = self.critic_lr * (1 - step / episodes)  # 计算critic的学习率
        self.critic_1_optimizer.param_groups[0]['lr'] = critic_lr
        self.critic_2_optimizer.param_groups[0]['lr'] = critic_lr

        alpha_lr = self.alpha_lr * (1 - step / episodes)  # 计算alpha的学习率
        self.log_alpha_optimizer.param_groups[0]['lr'] = alpha_lr

        return