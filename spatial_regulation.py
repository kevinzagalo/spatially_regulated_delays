import numpy as np  # NumPy package for arrays, random number generation, etcs
import matplotlib.pyplot as plt
import os

import numpy.random
from scipy.spatial import Voronoi, voronoi_plot_2d
import json

dB = lambda x: 10 * np.log10(x)
lin = lambda x: 10 ** (x / 10)
norm = lambda x: np.sqrt(x[0] ** 2 + x[1] ** 2)

def num_z(rr, PP):
    return sum([norm(x) < rr for x in PP])


rng = np.random.default_rng()

class SpatialReg:

    def __init__(self, dict_params):
        self.path = dict_params["path"]
        self.K = dict_params['K']
        self.noise = lin(dict_params['noise'])
        self.emission_power = lin(dict_params['emission_power'])
        self.bandwith = dict_params['W']
        self.SNR = self.emission_power/(self.noise*self.bandwith)
        self.delta = dict_params['delta']
        self.beta_star = dict_params['beta']
        self.gamma_star = dict_params['gamma_star']
        self.source_path = dict_params['matern']
        self.m = dict_params['message_size']

        print("SNR = ", dB(self.SNR))
        self.zz = (0, 0, 0)
        if not os.path.exists(os.path.join(os.environ['HOME'], self.path)):
            os.mkdir(os.path.join(os.environ['HOME'], self.path))
        if not os.path.exists(os.path.join(os.environ['HOME'], self.path, self.source_path)):
            os.mkdir(os.path.join(os.environ['HOME'], self.path, self.source_path))

        radius_core = float(self.source_path.split('_')[-1])
        print('radius_core = ', radius_core)
        self.Phi_list = []
        self.R_max = 0
        m = 0
        for f in os.listdir(os.path.join(os.curdir, self.source_path)):
            if 'txt' not in f:
                continue
            Phi = np.loadtxt(os.path.join(os.curdir, self.source_path, f))
            self.zz = (2 * np.pi, Phi[0][0] * np.pi, Phi[0][1] * np.pi / 2)
            self.zz = (2 * np.pi, np.pi**2/(np.sqrt(3)*radius_core), np.pi**2 / (2 * np.sqrt(12) * radius_core**2))
            #self.zz = (1, Phi[0][0] * np.pi, Phi[0][1] * np.pi / 2)
            #self.zz = (2 * np.pi, *Phi[0])
            Phi = sorted(Phi[1:], key=norm)
            m = max(m, len(Phi))
            self.Phi_list.append(np.array(Phi))
            self.R_max = max(self.R_max, norm(Phi[-1]))
        if os.path.isfile(f'./lattice/lattice_{self.source_path}_{self.gamma_star}.txt'):
            self.receivers = np.loadtxt(f'./lattice/lattice_{self.source_path}_{self.gamma_star}.txt')
        a = 2 * self.zz[2] / (self.beta_star - 2)
        b = self.zz[1] / (1 - self.beta_star)
        c = self.zz[0] - 1 / (self.K ** self.beta_star * lin(self.gamma_star))
        self.tau = .5 * (b + np.sqrt(b ** 2 - 4 * a * c)) / a
        self.wc_delay = self.m / np.log(1+lin(self.gamma_star))
        self.channel = np.ones((len(self.Phi_list), m, self.receivers.shape[0]))

        if dict_params['fading']:
            for n, PP in enumerate(self.Phi_list):
                for i, x in enumerate(PP):
                    for j, y in enumerate(self.receivers):
                        self.channel[n,i,j] = rng.exponential(1) * self.power(norm(x-y))
        else:
            for n, PP in enumerate(self.Phi_list):
                for i, x in enumerate(PP):
                    for j, y in enumerate(self.receivers):
                        self.channel[n,i,j] = self.power(norm(x-y))


    def N_z(self, rr):
        return self.zz[0] + self.zz[1]*rr + self.zz[2]*rr**2


    def loss(self, rr, beta=None):
        if beta is None:
            beta = self.beta_star
        return (1 + self.K * rr) ** (-beta)

    def power(self, rr, beta=None):
        if beta is None:
            beta = self.beta_star
        return self.emission_power * self.loss(rr, beta)

    def loss_inv(self, x, beta=None):
        if beta is None:
            beta = self.beta_star
        return x**(-1/beta)/self.K

    def sic_shot_noise(self, PP, rr, beta=None, with_fading=False):
        if beta is None:
            beta = self.beta_star
        if type(rr) == np.ndarray:
            return np.array([self.sic_shot_noise(PP, rrr, beta=beta) for rrr in rr])
        if with_fading:
            return sum([x[0] * self.power(norm(x[1]), beta=beta) if norm(x) >= rr else 0 for x in PP])
        else:
            return sum([self.power(norm(x), beta=beta) if norm(x) >= rr else 0 for x in PP])

    def sic_shot_noise_with_activation(self, t, PP, rr, beta=None):
        if beta is None:
            beta = self.beta_star
        tmp = [self.power(norm(x), beta=beta) if norm(x) > rr and a <= t else 0 for a, x in PP]
        return 1/ self.SNR + sum(tmp)

    def shot_noise(self, PP, rr, beta=None):
        if beta is None:
            beta = self.beta_star
        if type(rr) == np.ndarray:
            return np.array([self.shot_noise(PP, rrr, beta=beta) for rrr in rr])
        return sum([self.power(norm(x), beta=beta) for x in PP]) - self.power(rr)

    def joint_power(self, PP, r, R, beta=None):
        if beta is None:
            beta = self.beta_star
        if r == R:
            return 0
        if R == -1:
            R = np.inf
        return sum([self.power(norm(x), beta=beta) if r < norm(x) < R else 0 for x in PP])

    def C(self, y):
        return self.bandwith * np.log(1 + y/self.bandwith)

    def delay(self, sinr):
        return self.m / self.C(sinr)

    def delay_bound(self, r, beta=None):
        if beta is None:
            beta = self.beta_star
        return self.m / self.C(self.SINR(r, I=self.interference_bound(r, beta=beta)))

    def interference_bound(self, r, R=-1, beta=None):
        if beta is None:
            beta = self.beta_star
        if type(r) == np.ndarray:
            return np.array([self.interference_bound(rr, R, beta=beta) for rr in r])
        sigma, rho, nu = self.zz
        r = max(1/self.K, r)
        if r == R:
            return sigma * self.power(r, beta=beta)
        if R == -1:
            return self.power(r, beta=beta) * (sigma + rho * r / (beta - 1) + 2 * nu * r ** 2 / (beta - 2))
        return self.emission_power * (sigma * self.loss(r, beta=beta)
                + rho * (r ** (1 - beta) - R ** (1 - beta)) / (self.K ** beta * (beta - 1))
                + 2 * nu * (r ** (2 - beta) - R ** (2 - beta)) / (self.K ** beta * (beta - 2)))

    def SINR(self, r, I):
        return self.power(r) / (I + self.noise)

    #def R_star(self, eta):
    #    a = 2 * self.zz[2] / (self.beta_star - 2)
    #    b = self.zz[1] / (1 - self.beta_star)
    #    c = self.zz[0] - 1 / (self.K ** self.beta_star * eta)
    #    return .5 * (b + np.sqrt(b ** 2 - 4 * a * c)) / a


    def SIR_bound(self, r, beta=None):
        if beta is None:
            beta = self.beta_star
        if type(r) == np.ndarray:
            return np.array([self.SIR_bound(rr, beta=beta) for rr in r])
        bound = self.zz[0] + self.zz[1]*r/(beta-1) + 2*self.zz[2]*r**2/(beta-2)
        return 1/bound


    def SIR(self, r, Phi, beta=None):
        if beta is None:
            beta = self.beta_star
        if type(r) == np.ndarray:
            return np.array([self.SIR(rr, Phi, beta=beta) for rr in r])
        sir = self.power(r, beta=beta) / self.sic_shot_noise(Phi, r, beta=beta)
        return sir



if __name__ == '__main__':
    with open("./params.json") as f:
        dict_params = json.load(f)
        network = SpatialReg(dict_params)
    fig, ax = plt.subplots()
    vor = Voronoi(network.receivers)
    fig = voronoi_plot_2d(vor, show_points=False, show_vertices=False)
    plt.scatter(network.receivers[:, 0], network.receivers[:, 1], marker='^', color='red')
    Phi = network.Phi_list[0]
    plt.scatter(Phi[:, 0], Phi[:, 1], marker='.', facecolors='none', edgecolors='blue')
    plt.gca().set_aspect('equal', 'box')
    plt.xlim(-50, 50)
    plt.ylim(-50, 50)
    plt.savefig(os.path.join(os.environ['HOME'], network.path, network.source_path, 'cellular_network.pdf'))
    plt.show()

    r_range = np.linspace(0, 50)
    N_tot = np.zeros((len(network.Phi_list), len(r_range)))

    for n, PP in enumerate(network.Phi_list):
        for i, r in enumerate(r_range):
            N_tot[n, i] = sum([1 if norm(x) <= r else 0 for x in PP])

    ######### BALL REGULATION
    plt.fill_between(r_range, np.percentile(N_tot, q=10, axis=0), np.percentile(N_tot, q=90, axis=0), alpha=.5)
    plt.plot(r_range, np.mean(N_tot, axis=0), linestyle='dotted', label=r'$\Phi(b(o,r))$')#, label=r'$y_{{}}$'.format(j))
    plt.plot(r_range, network.N_z(r_range), color='red', label=r'$\sigma + \rho r + \nu r^2$')
    plt.xlabel('r')
    #handles, labels = ax_.get_legend_handles_labels()
    #fig.legend(handles, labels, loc='upper center')

    plt.legend(ncol=2)

    plt.savefig(os.path.join(os.environ['HOME'], network.path, network.source_path, 'ball_regulation.pdf'))
    plt.show()
    plt.close('all')
