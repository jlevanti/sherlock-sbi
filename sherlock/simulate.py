
"""
simulate.py

creates observed simulations by running get_lines()
which utilizes pyneb to retrize line emissivinites 
given some temp, density, etc

"""

# ============================================================

import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import argparse
import logging
logging.getLogger().setLevel(logging.ERROR)

# ============================================================

import pyneb as pn

pn.atomicData.setDataFile('o_iii_coll_AK99.dat') 

O2 = pn.Atom('O', 2)
S2 = pn.Atom('S', 2)
O3 = pn.Atom('O', 3, NLevels=6)
H1 = pn.RecAtom('H', 1)

# ============================================================

def redden(ratio_int=1, wave=5007, ebv=0.1):
    rc = pn.RedCorr(E_BV=ebv, law='CCM89')
    return ratio_int / rc.getCorrHb(wave)

# ============================================================

def get_lines(tem=1e4, logn=2, OH=7.5, f_O3tot=0.8, ebv=0.1): 

    den = 10**logn

    O3toH = f_O3tot * 10**(OH - 12) # 
    O2toH  = (1 - f_O3tot) * 10**(OH - 12)
    tem_O2 = 0.7 * tem + 3000 # Garnett (1992) T(O II)

    # emissivities - is the light given off per ion
    O3_1666_Em = O3.getEmissivity(tem, den, wave=1666)
    O3_4363_Em = O3.getEmissivity(tem, den, wave=4363)
    O3_4959_Em = O3.getEmissivity(tem, den, wave=4959)
    O3_5007_Em = O3.getEmissivity(tem, den, wave=5007)

    O2_3726_Em = O2.getEmissivity(tem_O2, den, wave=3726)
    O2_3729_Em = O2.getEmissivity(tem_O2, den, wave=3729)

    Hg_Em = H1.getEmissivity(tem, den, wave=4341)
    Hb_Em = H1.getEmissivity(tem, den, wave=4861)
    Ha_Em = H1.getEmissivity(tem, den, wave=6563)

    # obs (reddened, relative to Hb) - total brightness of a line depends on how many ions are emitting: multiply by O to H ratio
    O3_1666_obs = redden(O3toH * O3_1666_Em / Hb_Em, wave=1666, ebv=ebv) 
    O3_4363_obs = redden(O3toH * O3_4363_Em / Hb_Em, wave=4363, ebv=ebv)
    O3_4959_obs = redden(O3toH * O3_4959_Em / Hb_Em, wave=4959, ebv=ebv)
    O3_5007_obs = redden(O3toH * O3_5007_Em / Hb_Em, wave=5007, ebv=ebv)

    O2_3726_obs = redden(O2toH * O2_3726_Em / Hb_Em, wave=3726, ebv=ebv)
    O2_3729_obs = redden(O2toH * O2_3729_Em / Hb_Em, wave=3729, ebv=ebv)

    Hg_obs = redden(Hg_Em / Hb_Em, wave=4341, ebv=ebv)
    Ha_obs = redden(Ha_Em / Hb_Em, wave=6563, ebv=ebv)

    dict = {
        "1666": O3_1666_obs,
        "3726": O2_3726_obs,
        "3729": O2_3729_obs,
        "4341": Hg_obs,
        "4363": O3_4363_obs,
        "4959": O3_4959_obs,
        "5007": O3_5007_obs,
        "6563": Ha_obs,

    }

    return dict

# ============================================================

LINE_ORDER = ['1666', '3726', '3729', '4341', '4363', '4959', '5007', '6563']

def simulate_obs(theta, HBsnr=50.0):
    tem, logn, OH, f_O3tot, ebv = theta
    lines = get_lines(tem, logn, OH, f_O3tot, ebv)
    mu = np.array([lines[k] for k in LINE_ORDER])

    sigma = 1 / HBsnr
    x = mu + np.random.normal(0, sigma, size=mu.shape)
    return np.append(x, np.log10(sigma))

# ============================================================

def get_prior_bounds():

    bounds = {
            "temp":     [7000, 30000],
            "logn":     [1, 7],
            "12logoh":  [6.8, 8.7],
            "f_O3tot":  [0.3, 0.95],
            "ebv":      [0.0, 0.3] 
        }

    return bounds

# ============================================================


def get_theta(seed=0, N=10000):
    np.random.seed(seed)                 # training-set parameters and S/N

    # priors
    bounds = get_prior_bounds()
    lims = np.array(list(bounds.values()))
    thetas = np.random.uniform(lims[:, 0], lims[:, 1], size=(N, len(lims)))
    return thetas

# ============================================================

def phys_only(T_set, Z_set):

    T_spread = 5757.983364443299 # desi fit intercept

    for i, (Z, T) in enumerate(zip(Z_set, T_set)):

        T_line = (4000.9833 * Z**2) + (-75476.6892 * Z) + (361290.2278) # desi fit curve

        T_hi, T_lo = T_line + T_spread, T_line - T_spread

        if (T < T_lo) or (T > T_hi):

            T_new = np.random.uniform(T_lo, T_hi)
            while (T_new > 30000) or (T_new < 7000):
                T_new = np.random.uniform(T_lo, T_hi)
            T_set[i] = T_new    

        else:
            continue
    return T_set

# ============================================================

def prior_plot(train_dat, test_dat, output_dir, label_names=None, savename="corner.png"):

    # imported here (not at the top) so importing simulate.py in a notebook
    # doesn't change the notebook's plotting backend
    import corner
    import matplotlib.pyplot as plt

    fig = corner.corner(train_dat, color='#2a78d6', hist_kwargs={"density":True}, labels=label_names)
    corner.corner(test_dat, fig=fig, color='#d6472a', hist_kwargs={"density":True})

    fig.legend(handles=[plt.Line2D([], [], color='#2a78d6', lw=3, label=r'training'),
                    plt.Line2D([], [], color='#d6472a', lw=3, label=r'testing')],
                    loc='upper right', frameon=False, fontsize=12)

    fig.savefig(os.path.join(output_dir, savename), dpi=300)
    plt.close(fig)


# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=100000, help="number of training galaxies")
    parser.add_argument("--n-test", type=int, default=1000, help="number of testing galaxies")
    parser.add_argument("--hb-snr", nargs=2, type=float, default=[2, 200], help="the range of Hb snr that sets the noise for all lines")
    args = parser.parse_args()

    N_train = args.n_train
    N_test = args.n_test

    print("\nsimulate.py -- simulating {} training and {} testing observations\n".format(N_train, N_test))

    # ============================================================

    temp_idx = 0
    met_idx = 2
    HBsnr_lo, HBsnr_hi = args.hb_snr

    # ============================================================

    np.random.seed(0)
    theta_train = get_theta(seed=0, N=N_train)
    theta_train[:, temp_idx] = phys_only(theta_train[:, temp_idx], theta_train[:, met_idx])

    np.random.seed(1)
    HBsnr = 10**np.random.uniform(np.log10(HBsnr_lo), np.log10(HBsnr_hi), size=N_train)
    x_train = np.empty((N_train, len(LINE_ORDER) + 1))
    for i in range(N_train):
        x_train[i] = simulate_obs(theta_train[i], HBsnr=HBsnr[i])
        if (i + 1) % 10000 == 0:
            print(f'  simulated {i + 1}/{N_train} training observations', flush=True)

    # ============================================================

    np.random.seed(2)
    theta_test = get_theta(seed=2, N=N_test)
    theta_test[:, temp_idx] = phys_only(theta_test[:, temp_idx], theta_test[:, met_idx])

    np.random.seed(3)
    HBsnr_test = 10**np.random.uniform(np.log10(HBsnr_lo), np.log10(HBsnr_hi), size=N_test)
    x_test = np.array([simulate_obs(theta_test[i], HBsnr=HBsnr_test[i]) for i in range(N_test)])
    print(f'  simulated {N_test} testing observations', flush=True)
    # ============================================================

    param_names = ['Te', 'logn', '12logoh', 'f_O3tot', 'ebv']

    meta = dict(param_names=np.array(param_names), line_order=np.array(LINE_ORDER))

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
    os.makedirs(output_dir, exist_ok=True)

    np.savez_compressed(os.path.join(output_dir, 'train.npz'), theta=theta_train, x=x_train, HBsnr=HBsnr, seeds=np.array([0, 1]), **meta)
    np.savez_compressed(os.path.join(output_dir, 'test.npz'), theta=theta_test, x=x_test, HBsnr=HBsnr_test, seeds=np.array([2, 3]), **meta)

    print(f'\nsaved {N_train} training and {N_test} test simulations to {output_dir}/\n')

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        prior_plot(theta_train, theta_test, output_dir, label_names=param_names, savename='thetas.png')
        prior_plot(x_train, x_test, output_dir, label_names=[rf"$\lambda${line}" for line in LINE_ORDER] + [r'log $\sigma$'], savename='xs.png')

    # ============================================================

# ============================================================


if __name__ == "__main__":
    main()