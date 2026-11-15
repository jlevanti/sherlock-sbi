# AST 384C Final Project

Simulation-based inference (SBI) of nebular physical conditions from emission-line ratios.
A forward model built with [PyNeb](https://github.com/Morisset/PyNeb_devel) simulates line
ratios given electron temperature, density, O/H abundance, O++ fraction, and dust reddening
E(B−V); [`sbi`](https://github.com/sbi-dev/sbi) (NPE) is trained to recover those parameters.

## Contents
- `project_setup.ipynb` — simulator, training, and sanity checks
- `sanity_*.png` — sanity-check figures

## Requirements
```
pip install numpy matplotlib corner torch sbi pyneb sympy
```
