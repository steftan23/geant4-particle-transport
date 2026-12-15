# FLUKA Particle Transport Simulation

## Overview

This section of the repository allows users to generate plots of energy deposition and particle fluence using pyflubl as a method to read USRBIN and USRBDX scorers.

- `.png` and `.csv` files for the combined plot of individual detectors is saved by default, however saving of individual detectors can be configured on.
- Sample `.flair` files are provided as examples to test that the `.py` files work.
- Errors on graphs are displayed.

Comparison of energy deposited in a common geometry is possible, provided generated `.csv` files using the respective Geant4 and FLUKA scripts.

- Ensure all csv files are 

## Repository Contents

- `PythonScripts/` – Collection of pythons scripts to use for the combination and comparison of plots.
- `SampleFlairFiles/` - Collection of simple flair scripts to ensure the code works.
- `SamplePlots/` - Collection of respective plots to allow for benchmark to check if code works as intended.

## Geometry and Simulation

Whilst there are sample `.flair` files provided, as long as the beam and geometry is correctly defined, you can use the python scripts on any geometry you define (as long as ENERGY is chosen for USRBIN in the case of energy deposited).

Simulation and processing must be perfomed using FLUKA, with the option to use Flair to simulate the particles.
- All codes were tested using Flair-simulated data.

## Analysis and Sample Plots

Any valid `.flair` file that contains any number of USRBIN or USRBDX cards will, using the provided scripts, separate each detector that you define into numbered sections, with the name you give each detector saved also.
To ensure that the plot isn't too cluttered, you can set different cards to a different numbered BIN (binary) value, allowing analysis of different particles in their own groups by changing the input `_XX.bnn`, or `_XX.bnx` and `_XX_tab.lis` files. 

The Python scripts process BDSIM output to produce:

- Longitudinal energy-deposition profiles.
- Differential particle-fluence spectra.
- Geant4 and FLUKA comparisons, including fluence ratios and uncertainties.

## Software

- FLUKA
- Python
- NumPy
- pandas
- Matplotlib
- pyflubl
