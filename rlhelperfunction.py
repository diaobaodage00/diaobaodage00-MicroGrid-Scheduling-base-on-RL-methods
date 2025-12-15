from tqdm import tqdm
import numpy as np
from copy import deepcopy
import os
import wandb
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")  # 忽略告警


def train_and_test(env=None, agent=None, num_episodes=10000, logs=None, batch_size=24, epoch=10, train=True):
    fileNamePath = os.path.split(os.path.realpath(__file__))[0]
    if train:
        return_list = []
        best_return = None  # 最优的回报
        for i in range(100):
            with tqdm(total=int(num_episodes / 100), desc='Iteration %d' % i) as pbar:
                for i_episode in range(int(num_episodes / 100)):
                    episode_return, state_SOC ,show_action, e_buy,e_curt= explore(env, agent, train)
                    return_list.append(episode_return)
                    train_agent(episode_return=episode_return, env=env, agent=agent, epoch=epoch, batch_size=batch_size,
                                logs=logs, step=int(num_episodes / 100 * i + i_episode + 1))
                    pbar.update(1)  # 更新进度条
                    reward ,state_SOC, show_action, e_buy,e_curt= explore(env, agent, train=False)
                    logs.log({'Test rewards': reward}, step=int(num_episodes / 100 * i + i_episode + 1))
                    if not os.path.exists(fileNamePath + '/run state/SAC.npy'):  # 检测是否运行
                        print('未检测到文件')
                        return return_list, best_return
                    if len(return_list) % 10 == 0:  # 输出训练过程
                        pbar.set_postfix({'episode': '%d' % (num_episodes / 100 * i + i_episode + 1),
                                          'return': '%.3f' % np.mean(return_list[-10:])})
                    agent.lr_decay(step=num_episodes / 100 * i + i_episode + 1, episodes=num_episodes)
                    if best_return is None or best_return <= reward:  # 获得最优奖励
                        best_return = reward
                        agent.save_model(agent_name='fast')  # 保存最优的快时间尺度模型
                        print('\n', num_episodes / 100 * i + i_episode + 1, best_return, ' save best model\n')
        return return_list, best_return,state_SOC,show_action, e_buy,e_curt
    else:
        episode_return, state_SOC, show_action, e_buy,e_curt = explore(env, agent, train)
        return episode_return, state_SOC, show_action, e_buy,e_curt


def explore(env=None, agent=None, train=True):
    episode_return = 0
    state = env.reset()
    done = False
    step = 0
    state_SOC = []
    show_action=[]
    e_buy = []
    e_curt = []
    while not done:
        action, log_prob, mu, std = agent.take_action(state, train)
        show_action.append(action)
        FTS = env.action_mapping(action)
        reward, next_state, done = env.step(FTS)
        state_SOC.append(env.states[step][3])
        e_buy.append(env.states[step][1])
        e_curt.append(env.states[step][2])
        if train:
            agent.replay_buffer.add(state, action, log_prob, reward, next_state, done)
        state = deepcopy(next_state)
        episode_return += reward
        step += 1
    return episode_return,state_SOC, show_action,e_buy,e_curt


def train_agent(episode_return=0, env=None, agent=None, epoch=10, batch_size=128, logs=None, step=0):
    critic_loss, actor_loss, alpha_loss = 0, 0, 0
    q_max, q_mean, q_min, entropy = 0, 0, 0, 0
    r_max, r_mean, r_min = 0, 0, 0
    mu, std = 0, 0
    for i in range(epoch):
        if agent.replay_buffer.size() > batch_size:
            index = np.random.randint(0, agent.replay_buffer.size(), batch_size)
            transition_dict = agent.replay_buffer.sample(index)  # 经验回放
            critic_loss_step, actor_loss_step, alpha_loss_step, \
            q_max_step, q_mean_step, q_min_step, r_max_step, r_mean_step, r_min_step, \
            entropy_step, mu_step, std_step = agent.update(transition_dict)

            critic_loss += critic_loss_step / epoch
            actor_loss += actor_loss_step / epoch
            alpha_loss += alpha_loss_step / epoch
            q_max += q_max_step / epoch
            q_mean += q_mean_step / epoch
            q_min += q_min_step / epoch
            r_max += r_max_step / epoch
            r_mean += r_mean_step / epoch
            r_min += r_min_step / epoch
            entropy += entropy_step / epoch
            mu += mu_step / epoch
            std += std_step / epoch

    logs.log({'rewards': episode_return}, step=step)

    logs.log({'critic loss': critic_loss}, step=step)
    logs.log({'actor loss': actor_loss}, step=step)
    logs.log({'alpha loss': alpha_loss}, step=step)

    logs.log({'alpha log': agent.log_alpha}, step=step)

    logs.log({'q max': q_max}, step=step)
    logs.log({'q mean': q_mean}, step=step)
    logs.log({'q min': q_min}, step=step)
    logs.log({'r max': r_max}, step=step)
    logs.log({'r mean': r_mean}, step=step)
    logs.log({'r min': r_min}, step=step)
    logs.log({'entropy': entropy}, step=step)
    logs.log({'mu': mu}, step=step)
    logs.log({'std': std}, step=step)

    return


def draw_result(env=None, logs=None, show=False):
    states = np.array(env.states)  # 过程中状态
    times = np.arange(1, len(states) + 1) / env.data_period  #

    x = []
    y = {'BS': [], 'buy': [], 'curt': [], 'wt': [], 'pv': [], 'e_price': [], 'e_load': [], 'unbalance': []}
    for i in range(states.shape[0]):
        x.append(times[i])
        y['BS'].append(states[i][0])
        y['buy'].append(states[i][1])
        y['curt'].append(states[i][2])
        y['wt'].append(states[i][4])
        y['pv'].append(states[i][5])
        y['e_price'].append(states[i][6])
        y['e_load'].append(states[i][7])
        y['unbalance'].append(states[i][8])

        if i < states.shape[0] - 1:
            x.append(times[i + 1])
            y['BS'].append(states[i][0])
            y['buy'].append(states[i][1])
            y['curt'].append(states[i][2])
            y['wt'].append(states[i][4])
            y['pv'].append(states[i][5])
            y['e_price'].append(states[i][6])
            y['e_load'].append(states[i][7])
            y['unbalance'].append(states[i][8])

    frames = []
    fig = plt.figure()
    plt.grid()
    plt.plot(x, y['BS'])
    plt.title('Charging and discharging power')
    frames.append(wandb.Image(fig, caption='Charging and discharging power'))

    fig = plt.figure()
    plt.grid()
    plt.plot(x, y['buy'])
    plt.title('Buying power')
    frames.append(wandb.Image(fig, caption='Buying power'))

    fig = plt.figure()
    plt.grid()
    plt.plot(x, y['curt'])
    plt.title('Abandoned power')
    frames.append(wandb.Image(fig, caption='Abandoned power'))

    fig = plt.figure()
    plt.grid()
    plt.plot(x, y['unbalance'])
    plt.title('Power imbalance')
    frames.append(wandb.Image(fig, caption='Power imbalance'))

    fig = plt.figure()
    plt.grid()
    plt.plot(times, states[:, 3])
    plt.title('SoC')
    frames.append(wandb.Image(fig, caption='SoC'))

    fig = plt.figure()
    plt.grid()
    plt.plot(x, y['wt'])
    plt.title('WT power')
    frames.append(wandb.Image(fig, caption='WT power'))

    fig = plt.figure()
    plt.grid()
    plt.plot(x, y['pv'])
    plt.title('pv power')
    frames.append(wandb.Image(fig, caption='pv power'))

    fig = plt.figure()
    plt.grid()
    plt.plot(x, y['e_load'])
    plt.title('power load')
    frames.append(wandb.Image(fig, caption='power load'))

    fig = plt.figure()
    plt.grid()
    plt.plot(x, y['e_price'])
    plt.title('power price')
    frames.append(wandb.Image(fig, caption='power price'))

    if show:
        plt.show()
    logs.log({'matplotlib img': frames})
    return