# Geant4 Particle Transport Simulation

## Overview

This project investigates proton-induced particle transport using Geant4 and BDSIM, with an emphasis on energy deposition and secondary-particle fluence.

The repository currently contains the control-rod geometry, BDSIM simulation configuration, Python analysis scripts and selected sample plots.

## Repository Contents

- `geometry/` – GDML geometry definition.
- `simulation/` – BDSIM GMAD simulation configuration.
- `analysis/` – Python scripts for energy-deposition and particle-fluence analysis.
- `visualisations/` – Selected plots and the geometry visualisation generated from the simulations.

## Geometry and Simulation

The geometry is defined in GDML and loaded through the BDSIM GMAD configuration.

The supplied GMAD configuration specifies a 10 GeV proton beam and includes energy-deposition scorers for total energy, neutrons, photons, electrons, positrons and protons.

## Analysis and Sample Plots

The Python scripts process BDSIM output to produce:

- Longitudinal energy-deposition profiles.
- Differential particle-fluence spectra.
- Geant4 and FLUKA comparisons, including fluence ratios and uncertainties.

## Software

- Geant4
- BDSIM
- Python
- NumPy
- pandas
- Matplotlib
- pybdsim
