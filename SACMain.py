import numpy as np
import os
import random
import torch
import shutil
import argparse
import wandb
import datetime
import warnings
import sys
fileNamePath = os.path.split(os.path.realpath(__file__))[0]
fileNamePath = os.path.split(fileNamePath)[0]
sys.path.append(fileNamePath + '/src')
from env import env
from ConActSAC import SACContinuous
from rlhelperfunction import train_and_test, draw_result
warnings.filterwarnings("ignore")  # 忽略告警
import matplotlib.pyplot as plt

import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

if __name__ == '__main__':
    fileNamePath = os.path.split(os.path.realpath(__file__))[0]

    num_episodes = 10000
    epoch = 10
    batch_size = 96
    seed = 0

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    current_time = datetime.datetime.now()  # 读取时间
    logs = wandb.init(project="TwoTimescaleSACTest",
                      name='One Agent Baseline' + '-' + str(current_time.year) + '-' + str(current_time.month) + '-'
                           + str(current_time.day) + '-' + str(current_time.hour) + '-' + str(current_time.minute),
                      tags=[str(current_time.year) + '-' + str(current_time.month) + '-' + str(current_time.day) + '-'
                            + str(current_time.hour) + '-' + str(current_time.minute), os.path.split(fileNamePath)[1]]
                      )
    filename = 'SAC'
    if not os.path.exists(fileNamePath + '/run state'):
        os.makedirs(fileNamePath + '/run state')
    if not os.path.exists(fileNamePath + '/logs'):
        os.makedirs(fileNamePath + '/logs')
    if not os.path.exists(fileNamePath + '/model'):
        os.makedirs(fileNamePath + '/model')
    np.save(fileNamePath + '/run state/' + filename, current_time)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    env = env(time=96)  # 环境

    x = np.arange(len(env.data['wt']))
    width=0.5
    plt.figure(figsize=(50,20))
    plt.bar(x, [value * 1.0e6 for value in env.data['wt']],width,  color='blue')
    plt.xlabel('time',fontsize=50)
    plt.ylabel('WT/1e6W',fontsize=50)
    plt.legend()
    plt.tick_params(axis='both', which='major', labelsize=50)
    plt.show()
    #
    plt.figure(figsize=(50, 20))
    plt.bar(x, [value * 1.0e6 for value in env.data['pv']],width,  color='gold')
    plt.xlabel('time',fontsize=50)
    plt.ylabel('PV/1e6W',fontsize=50)
    plt.legend()
    plt.tick_params(axis='both', which='major', labelsize=50)
    plt.show()
    #
    plt.figure(figsize=(50, 20))
    h3=plt.bar(x, [value * 1.0e6 for value in env.data['e_load']],width, color='red')
    plt.xlabel('time',fontsize=50)
    plt.ylabel('load/1e6W',fontsize=50)
    plt.legend()
    plt.tick_params(axis='both', which='major', labelsize=50)
    plt.show()
    plt.figure(figsize=(8, 6))  # 定义图的大小
    plt.xlabel("time")  # X轴标签
    plt.ylabel("price/dollar")  # Y轴坐标标签
    plt.plot(x, [value * 3/1.0e6 for value in env.data['e_load']], 'green', marker='o', linewidth='3')
    plt.show()


    agent = SACContinuous(device, '/config/config.yaml')
    return_list, best_return ,state_SOC, show_action,e_buy,e_curt= train_and_test(env=env, agent=agent, num_episodes=num_episodes, epoch=epoch,
                                              batch_size=batch_size, train=True, logs=logs)

    print('best mean reward:', best_return)
    action_x = np.arange(len(show_action))
    fig, ax1 = plt.subplots()
    ax1.bar(action_x, state_SOC, width=0.5, color='grey')
    ax1.set_xlabel('time',fontsize=5)
    ax1.set_ylabel('SOC')
    ax1.tick_params(axis='both', which='major', labelsize=5)
    ax2 = ax1.twinx()
    ax2.plot(action_x, show_action, 'r-', label='P_BS/W')
    ax2.set_ylabel('P_BS')
    ax2.tick_params('y',labelsize=5)
    # 添加图例
    fig.legend(loc='upper left', bbox_to_anchor=(0.1, 0.9))
    # 显示图形
    plt.show()

    buy_curt_x = np.arange(len(e_buy))
    plt.figure()
    ax = plt.gca()
    ax.plot(buy_curt_x,e_buy,label='e_buy',color='red',linewidth=1)
    ax.plot(buy_curt_x,e_curt,label='e_curt',color='black',linewidth=1)
    plt.xlabel('time')
    plt.ylabel('power')
    plt.legend()
    plt.show()

    agent.load_model(agent_name='fast')
    rewards ,state_SOC, show_action, e_buy, e_curt= train_and_test(env=env, agent=agent, num_episodes=num_episodes, epoch=epoch,
                             batch_size=batch_size, train=False, logs=logs)

    print('rewards:', rewards)
    logs.log({'total rewards': rewards})
    logs.finish()
