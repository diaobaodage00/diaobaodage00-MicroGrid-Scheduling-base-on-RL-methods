import numpy as np
import os
import yaml
import random
import gym
import warnings
warnings.filterwarnings("ignore")  # 忽略告警



class DataGenerate:
    def __init__(self):
        # 风力发电，单位W
        # 风力发电均值
        self.wt_mu = np.array([1.5]) * 1.0e6
        # 风力发电方差
        self.wt_std = np.array([1.0e5])

        # 光伏发电，单位W
        # 光伏发电均值
        self.pv_mu = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.038, 0.09, 0.2, 0.4, 0.8, 1.5, 2.5,
                               3.2, 3.3, 3.0, 2.3, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0]) * 1.0e6
        # 光伏发电方差
        self.pv_std = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.02, 0.5, 1, 0.2, 3.5, 5,
                                5, 5, 4.5, 3.5, 2.35, 0.0, 0, 0, 0, 0]) * 1.0e5

        # 电力负载，单位W
        # 电力负载均值
        self.eload_mu = np.array([2.3, 2.3, 2.2, 2.2, 2.2, 2.25, 2.5, 2.5, 2.6, 2.6, 2.5, 2.6,
                                  2.75, 3.0, 3.4, 3.5, 3.5, 3.4, 3.2, 3.0, 2.8, 2.7, 2.6, 2.5]) * 1.0e6
        # 电力负载方差
        self.eload_std = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.15, 0.15, 0.18, 0.2, 0.25,
                                   0.36, 0.46, 0.5, 0.45, 0.35, 0.27, 0.18, 0.12, 0.1, 0.1, 0.1, 0.1]) * 1.0e6

        # 电力价格，单位$
        # 电力价格均值
        self.eprice_mu = np.array([60, 60, 60, 60, 60, 60, 100, 120, 130, 140, 120, 100,
                                   140, 140, 100, 100, 100, 120, 140, 140, 120, 100, 60, 60]) * 3 / 1.0e6
        # 电力价格方差
        self.eprice_std = np.array([5, 5, 5, 5, 5, 5, 10, 10, 10, 10, 10, 10,
                                    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 5, 5]) * 3 / 1.0e6

        # 快时间情况下的波动
        self.ft_wt = self.wt_std / 5
        self.ft_pv = self.pv_std / 5
        self.ft_eload = self.eload_std / 5
        self.ft_eprice = self.eprice_std / 5
        return

    def hour_sample(self, t=0):
        wt = np.max([random.gauss(self.wt_mu[0], self.wt_std[0]), 0])  # 风力发电量
        pv = np.max([random.gauss(self.pv_mu[t], self.pv_std[t]), 0])  # 光伏发电量
        e_price = np.max([random.gauss(self.eprice_mu[t], self.eprice_std[t]), 0])  # 电力价格
        e_load = np.max([random.gauss(self.eload_mu[t], self.eload_std[t]), 0])  # 电力负载
        return wt, pv, e_price, e_load

    def min_sample(self, st_wt=0, st_pv=0, st_eload=0, st_eprice=0, t=0):
        wt = np.max([random.gauss(st_wt, self.ft_wt[0]), 0])  # 风力发电量
        pv = np.max([random.gauss(st_pv, self.ft_pv[t]), 0])  # 光伏发电量
        e_price = np.max([random.gauss(st_eprice, self.ft_eprice[t]), 0])  # 电力价格
        e_load = np.max([random.gauss(st_eload, self.ft_eload[t]), 0])  # 电力负载
        return wt, pv, e_price, e_load

    def sample(self, t=96, data_period=4):
        st_data = {'wt': [], 'pv': [], 'e_price': [], 'e_load': []}
        ft_data = {'wt': [], 'pv': [], 'e_price': [], 'e_load': []}
        for step in range(t + 1):
            if step % data_period == 0:
                wt, pv, e_price, e_load = self.hour_sample(int(step / data_period) % 24)
                st_data['wt'].append(wt)
                st_data['pv'].append(pv)
                st_data['e_price'].append(e_price)
                st_data['e_load'].append(e_load)
            wt, pv, e_price, e_load = self.min_sample(st_data['wt'][-1], st_data['pv'][-1], st_data['e_load'][-1],
                                                      st_data['e_price'][-1], int(step / data_period) % 24)
            # wt, pv, e_price, e_load = 0, 0, 1.0e-4, 1.0e6
            ft_data['wt'].append(wt)
            ft_data['pv'].append(pv)
            ft_data['e_price'].append(e_price)
            ft_data['e_load'].append(e_load)

        return ft_data


class env(gym.Env):
    def __init__(self, time=96, filename='/config/env.yaml'):
        # 读取yaml表
        fileNamePath = os.path.split(os.path.realpath(__file__))[0]
        f = open(fileNamePath + filename, 'r', encoding='utf-8')
        cont = f.read()
        f.close()
        self.config = yaml.load(cont, Loader=yaml.FullLoader)  # 配置参数

        self.delta_t = self.config['System']['delta_t']  # 快时间尺度的间隔
        self.data_period = self.config['System']['data_period']  # 数据采样时间尺度的间隔
        self.SoC = self.config['Battery']['SoCinit']  # 初始化SoC
        self.time = time  # 总运行时间
        self.t = 0

        self.P_BS, self.P_curt, self.P_buy = 0, 0, 0  # 电池充放电功率、弃电功率、购电量

        self.data_generation = DataGenerate()
        self.data = self.data_generation.sample(time, self.data_period)

        self.states = []  # 动作轨迹
        return

        # 状态重置

    def reset(self):
        self.SoC = self.config['Battery']['SoCinit']  # 初始化SoC
        self.t = 0
        self.states = []  # 重置轨迹
        return self.get_state()  # 获得观测状态

    def get_state(self):
        wt, pv, e_price, e_load = self.data['wt'][self.t], self.data['pv'][self.t], self.data['e_price'][self.t], self.data['e_load'][self.t]
        return np.array([2 * (self.SoC - 0.5), (wt + pv - e_load - 1.0e6) / 3.0e6,
                         (e_price - (330 / 1.0e6)) / (210 / 1.0e6), 2 * (self.t - 0.5 * self.time) / self.time])   # SOC状态

    def step(self, action=0):
        reward = 0
        done = 0  # 是否达到目标
        wt, pv, e_price, e_load = self.data['wt'][self.t], self.data['pv'][self.t], self.data['e_price'][self.t], self.data['e_load'][self.t]
        self.P_BS = action  # 电池充放电功率
        self.P_buy = np.max([e_load + self.P_BS - wt - pv, 0])  # 购电量
        self.P_curt = np.max([wt + pv - self.P_BS - e_load, 0])  # 弃电量
        self.states.append([self.P_BS, self.P_buy, self.P_curt, self.SoC, wt, pv, e_price, e_load, wt + pv - e_load])
        # SoC变化
        self.SoC = self.SoC + self.config['Battery']['eta_BSChg'] * np.max([self.P_BS, 0]) / (self.data_period * self.config['Battery']['Q_BS']) \
                   + np.min([self.P_BS, 0]) / (self.data_period * self.config['Battery']['eta_BSDhg'] * self.config['Battery']['Q_BS'])
        reward += e_price * self.P_buy / self.data_period \
                  + self.config['Objection']['O_BS'] * abs(self.P_BS) / self.data_period \
                  + self.config['Objection']['lambda_Res'] * self.P_curt / self.data_period
        if np.round(self.SoC, 6) < self.config['Battery']['SoCmin'] \
                or np.round(self.SoC, 6) > self.config['Battery']['SoCmax']:    # SoC越界惩罚
            reward += 150
        if self.t == self.time - 1:  # 当达到最后时刻
            done = 1
        self.t += 1
        return -reward, self.get_state(), done

    def action_mapping(self, action=0):
        if action >= 0:  # 快时间尺度动作映射
            FTS = np.min([action, 1]) * self.config['Battery']['Pmax_BSChg']   # 电池充电功率
        else:
            FTS = np.max([action, -1]) * self.config['Battery']['Pmax_BSDhg']  # 电池放电功率
        return FTS