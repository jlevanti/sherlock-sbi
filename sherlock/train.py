
"""
train.py

trains the model and saves posteriors

"""

# ============================================================

import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import torch
from sbi.inference import NPE
from sbi.utils import BoxUniform

try:
    from .simulate import get_prior_bounds      # imported as part of the sherlock package
except ImportError:
    from simulate import get_prior_bounds       # run as a script: python sherlock/train.py

# ============================================================

def main():

    print("\ntrain.py -- training the model and saving posteriors")

    # ============================================================

    repo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    data_dir = os.path.join(repo_dir, 'data')
    out_dir = os.path.join(repo_dir, 'training_outs')
    os.makedirs(out_dir, exist_ok=True)

    data = np.load(os.path.join(data_dir, 'train.npz'))
    theta_train = data['theta']
    x_train = data['x']

    # ============================================================

    bounds = get_prior_bounds()
    lims = np.array(list(bounds.values()))

    prior = BoxUniform(low=torch.tensor(lims[:, 0], dtype=torch.float32), 
                       high=torch.tensor(lims[:, 1], dtype=torch.float32))


    # ============================================================

    torch.manual_seed(0) 

    print(f'\ntraining NPE configuration A with {theta_train.shape[0]} simulations and {x_train.shape[1]} emission lines each...', flush=True)

    maf_npe_A = NPE(prior=prior, density_estimator='maf')
    maf_npe_A.append_simulations(
                torch.tensor(theta_train, dtype=torch.float32),
                torch.tensor(x_train, dtype=torch.float32)
            ).train()

    posterior_A = maf_npe_A.build_posterior()
    torch.save(posterior_A, os.path.join(out_dir, 'posterior_A.pt'))
    print(f'\n    saved {out_dir}/posterior_A.pt\n', flush=True)

    # ============================================================
    
    torch.manual_seed(0) 

    maf_npe_B = NPE(prior=prior, density_estimator='maf')
    x_train_B = x_train[:, 1:]

    print(f'\ntraining NPE configuration B with {theta_train.shape[0]} simulations and {x_train_B.shape[1]} emission lines each', flush=True)


    maf_npe_B.append_simulations(
                torch.tensor(theta_train, dtype=torch.float32),
                torch.tensor(x_train_B, dtype=torch.float32)
            ).train()

    posterior_B = maf_npe_B.build_posterior()
    torch.save(posterior_B, os.path.join(out_dir, 'posterior_B.pt'))
    print(f'\n    saved {out_dir}/posterior_B.pt\n', flush=True)

    # ============================================================

    print("done")

# ============================================================


if __name__ == "__main__":
    main()