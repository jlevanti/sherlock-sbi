# AST 384C Final Project: Catching Dense "Metal-Poor Impostors" with Simulation-Based "Interrogation"

## Project Summary

In metal-poor galaxies, gas-phase oxygen abundances are measured with the direct method, which derives the electron temperature (*T*<sub>e</sub>) from the [O III] λ4363/λ5007 ratio under an assumed low electron density (*n*<sub>e</sub>). This assumption breaks down when the gas is dense: assuming *n*<sub>e</sub> ~ 10² cm⁻³ when the true density is ≳ 10⁵ cm⁻³ overestimates *T*<sub>e</sub> by up to ~1800 K (Martinez et al. 2025), and at *n*<sub>e</sub> ~ 10⁵–10⁶ cm⁻³ collisional de-excitation of [O III] λ5007 can underestimate metallicity by up to ~1.1 dex, producing extremely metal-poor galaxy "impostors" (Hsiao et al. 2026). Hsiao et al. (2026) showed that including O III] λ1666 can break the temperature–density degeneracy in four JWST galaxies at *z* ≳ 5. High densities are also found in some local galaxies: the nucleus of the blue compact dwarf Mrk 996 requires *n*<sub>e</sub> ~ 10⁷ cm⁻³ to reconcile its [O III] and O III] line ratios (James et al. 2009), and UV diagnostics of local star-forming galaxies yield densities ~1–2 dex higher than the [S II] doublet density diagnostic (Mingozzi et al. 2022).

I built a simple emission-line simulator with `PyNeb` (Luridiana et al. 2015). Given five parameters (*T*<sub>e</sub>, log *n*<sub>e</sub>, 12+log(O/H), the doubly ionized oxygen fraction *f*<sub>O3</sub> = O²⁺/O, and dust reddening *E*(*B*−*V*)), it uses `PyNeb`'s atomic data to compute eight line fluxes relative to Hβ: O III] λ1666, [O II] λλ3726, 3729, Hγ, [O III] λλ4363, 4959, 5007, and Hα. It reddens them with the Cardelli et al. (1989) extinction law, then adds Gaussian noise set by the Hβ signal-to-noise ratio. Because I choose the input values, I always know the true answer for every set of modeled line ratios.

The priors are uniform: *T*<sub>e</sub> ∈ [7000, 30000] K, log *n*<sub>e</sub> ∈ [1, 7], 12+log(O/H) ∈ [6.8, 8.7], *f*<sub>O3</sub> ∈ [0.3, 0.95], and *E*(*B*−*V*) ∈ [0, 0.3]. A first version of the prior allowed unphysical hot, metal-rich gas with λ1666 S/N > 1000. To exclude it, I restricted *T*<sub>e</sub> to a band around the observed *T*<sub>e</sub>–metallicity relation.

I generated 10⁵ simulations with Hβ S/N drawn log-uniformly from 2 to 200, and appended the noise level to each observation. I used them to train a neural posterior estimator (NPE; Greenberg et al. 2019; Papamakarios et al. 2018) with a masked autoregressive flow (MAF; Papamakarios et al. 2017) in the `sbi` package (Tejero-Cantero et al. 2020). Once trained, the network takes a set of line ratios and returns the full probability distribution (the posterior) of all five parameters instead of a single best-fit value. I trained two versions: **Config A**, which includes the UV line O III] λ1666, and **Config B**, which uses only optical lines, as in most ground-based surveys. Comparing the two shows how much λ1666 helps break the temperature–density degeneracy as a function of density and signal-to-noise.

## Validation

I validated both networks on 1000 held-out simulated galaxies that were not used in training (Hβ S/N 10–200):

- **Calibration:**
  - TARP coverage test (Lemos et al. 2023): ATC = 0.010 for A and −0.006 for B; KS *p* = 1.0 for both.
  - Per-parameter 68% credible-interval coverage is 0.65–0.71.
  - Both networks' error bars are neither too narrow nor too wide.
- **Accuracy and precision:** recovered vs. true values for every parameter, with the RMSE and the median 68% posterior width computed separately for low-density (log *n*<sub>e</sub> ≤ 5) and dense (log *n*<sub>e</sub> > 5) gas.
- **Baseline:** NPE was compared with the standard direct method, which takes the density from [O II] λ3726/λ3729 and the temperature from [O III] λ4363/λ5007 using `PyNeb`.

I originally planned to also compare against MCMC posteriors from `emcee` and to run simulation-based calibration (SBC). TARP replaced SBC as the calibration test, and the `emcee` comparison is left for future work.

## Results

- **The direct method fails in dense gas.** [O II] saturates above log *n*<sub>e</sub> ≈ 4, so the assumed density is far too low. This underestimates O/H by up to more than 1 dex at log *n*<sub>e</sub> ≳ 6, which is the impostor effect. NPE recovers *n*<sub>e</sub> where [O II] fails.
- **λ1666 tightens the constraints in dense gas.** Comparing Config A with Config B:

  | Parameter | RMSE | 68% posterior width |
  |---|---|---|
  | *T*<sub>e</sub> | 5190 → 3050 K (41% lower) | 10600 → 4550 K (57% narrower) |
  | 12+log(O/H) | 0.45 → 0.29 dex (35% lower) | 0.85 → 0.52 dex (38% narrower) |

- **It also helps at low density.** λ1666 narrows the *T*<sub>e</sub> posterior by 43%, because its high excitation energy makes λ1666/λ5007 strongly temperature-sensitive.
- **The gain grows with λ1666 S/N.** In dense gas, the median A/B width ratio for *T*<sub>e</sub> is 0.82 at λ1666 S/N < 3, 0.53 at S/N 3–10, 0.29 at S/N 10–30, and 0.16 at S/N > 30.
- **NPE is fast.** Once trained, it returns full posteriors for 1000 galaxies in seconds.

**Caveats:**
- The simulator has a single gas zone with one *T*<sub>e</sub> and no temperature fluctuations.
- Noise is Gaussian and set only by the Hβ S/N.
- The results depend on the chosen priors.

## How to run

```bash
conda create -n sherlock python=3.12
conda activate sherlock
pip install -r requirements.txt
```

Open `project_setup.ipynb` in Jupyter or VS Code with this environment's kernel, then run all cells in order. Random seeds are fixed. Figures are written to `images/`.
