# Sherlock-SBI: Catching Dense "Metal-Poor Impostors" with Simulation-Based "Interrogation"

*AST 384C Computational Astrophysics Final Project - Julianna Levanti*

## The problem

The **direct method** measures a galaxy's oxygen abundance (metallicity) from the [O III] $\lambda4363/\lambda5007$ ratio, which gives the electron temperature $T_e$. To do that, it has to **assume** a low electron density $n_e$.

In dense gas ($n_e \gtrsim 10^5~\mathrm{cm^{-3}}$), collisions suppress $\lambda5007$. The ratio then looks "hot", so the metallicity comes out too low, by up to $\sim 1$ dex. Normal galaxies can then look extremely metal-poor. Hsiao et al. (2026) call these **metal-poor impostors**.

The UV line **O III] $\lambda1666$** is not affected by density at these values, so it can break this temperature–density degeneracy.

## What I did

1. **Simulator** (`sherlock/simulate.py`):
   - **Inputs:** five parameters $\theta$:
     - $T_e$
     - $\log n_e$
     - $12+\log(\mathrm{O/H})$
     - $f_\mathrm{O3} = \mathrm{O^{2+}/O}$
     - $E(B-V)$
   - **Lines:** it uses `PyNeb` atomic data to compute 8 lines relative to $\mathrm{H}\beta$: $\lambda1666$, [O II] $\lambda\lambda3726, 3729$, $\mathrm{H}\gamma$, [O III] $\lambda\lambda4363, 4959, 5007$, $\mathrm{H}\alpha$.
   - **Dust:** the lines are reddened with the CCM89 law.
   - **Noise:** Gaussian, with $\sigma = 1/(\mathrm{S/N})_{\mathrm{H}\beta}$, and $\mathrm{H}\beta$ S/N drawn log-uniformly from 2 to 200. The noise level $\log\sigma$ is appended as a 9th input.
2. **Priors:**
   - All five parameters are uniform:
     - $T_e \in [7000, 30000]$ K
     - $\log n_e \in [1, 7]$
     - $12+\log(\mathrm{O/H}) \in [6.8, 8.7]$
     - $f_\mathrm{O3} \in [0.3, 0.95]$
     - $E(B-V) \in [0, 0.3]$
   - $T_e$ is then redrawn into a band around the observed $T_e$–metallicity relation. This removes unphysical hot, metal-rich gas.
3. **Neural posterior estimation** (`sherlock/train.py`):
   - Trained with `sbi` using a masked autoregressive flow on $10^5$ simulations.
   - Two networks:
     - **Config A:** with $\lambda1666$.
     - **Config B:** without $\lambda1666$, like most ground-based optical spectra.
4. **Validation** (`nb/sample_and_plot.ipynb`), on 1000 held-out test galaxies:
   - **Calibration:** TARP coverage test and per-parameter 68% coverage.
   - **Accuracy and precision:** RMSE and median 68% posterior width, split into low-density ($\log n_e \le 5$) and dense ($\log n_e > 5$) gas.
   - **Baseline:** the standard direct method ([O II] $\lambda3726/\lambda3729$ density + [O III] $\lambda4363/\lambda5007$ temperature).

## Results

- **Both networks are calibrated.** TARP ATC $\approx 0$ and KS $p = 1$. The 68% intervals contain the truth 64–70% of the time.
- **The direct method fails in dense gas.** [O II] saturates above $\log n_e \approx 4$, so O/H is underestimated by up to $\sim 1$ dex. NPE recovers $n_e$ where [O II] can't.
- **$\lambda1666$ sharpens the answer.** In dense gas, Config A vs. Config B:

  | | RMSE | 68% width |
  |---|---|---|
  | $T_e$ | −26% | −37% |
  | $12+\log(\mathrm{O/H})$ | −22% | −24% |

- **The gain grows with $\lambda1666$ S/N.** It is small at $\mathrm{S/N} < 3$ and largest at $\mathrm{S/N} > 30$.
- **NPE is fast.** Once trained, posteriors for all 1000 test galaxies take $\sim 20$ s.

**Caveats:**
- The simulator is a single gas zone with one $T_e$ and no temperature fluctuations.
- Noise is set only by $\mathrm{H}\beta$ S/N.
- The results depend on the priors.

## Repository layout

```
sherlock/                   Python package
  simulate.py               simulator + makes training/test sets   → data/
  train.py                  trains NPE for Config A and B           → training_outs/
nb/sample_and_plot.ipynb    samples posteriors, validation, figures → images/
requirements.txt            pinned package versions
```

The simulator can be imported as a package, which is how the notebook uses it:

```python
import sys; sys.path.append('..')     # from nb/, point to the repo root
import sherlock

sherlock.get_lines(tem=15000, logn=6, OH=7.5)   # line fluxes relative to Hβ
sherlock.get_prior_bounds()                     # prior ranges
sherlock.O3                                     # PyNeb [O III] atom
```

## Reproduce it

```bash
# 1. environment (Python 3.12)
conda create -n sherlock python=3.12
conda activate sherlock
pip install -r requirements.txt

# 2. simulate 10^5 training + 1000 test galaxies (~7 min)
python sherlock/simulate.py

# 3. train Config A and B (a few minutes each on a laptop CPU)
python sherlock/train.py
```

4. Make the figures: open `nb/sample_and_plot.ipynb` and run all cells.

**Random seeds are fixed:**
- training $\theta$ = 0, training noise = 1
- test $\theta$ = 2, test noise = 3
- `torch.manual_seed(0)` for training

Rerunning the steps above gives the same data, networks and figures. `data/` and `training_outs/` are not tracked in git; the scripts recreate them. The `images/` folder is in the repo but its contents aren't, so the notebook can save figures there right away.

Options for `simulate.py`: `--n-train`, `--n-test`, `--hb-snr LOW HIGH`.

## References

- Hsiao et al. 2026: metal-poor impostors and $\lambda1666$ in JWST galaxies
- Martinez et al. 2025
- James et al. 2009
- Mingozzi et al. 2022
- Luridiana, Morisset & Shaw 2015 (`PyNeb`)
- Tejero-Cantero et al. 2020 (`sbi`)
- Papamakarios et al. 2017 (MAF)
- Greenberg et al. 2019 (NPE)
- Lemos et al. 2023 (TARP)
- Cardelli, Clayton & Mathis 1989

## Citation

If you use any part of this repository, please cite it:

> Levanti, J. (2026). *Sherlock-SBI*. GitHub. https://github.com/jlevanti/sherlock-sbi
