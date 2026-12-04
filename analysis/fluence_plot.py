import pybdsim
import numpy as np
import pandas as pd
from pylab import *

PRIMARY_EVENTS = 10000  # number of primary events
SAMPLER_AREA = 4900  # plane surface area of sampler
LOG_BINS = np.logspace(-12, 0, num=151)  # generate 150 logarithmically-spaced bin edges
ENERGY_BIN_WIDTH = np.diff(LOG_BINS)  # calculate energy bin width
ENERGY_BIN_CENTRES = np.sqrt(LOG_BINS[:-1] * LOG_BINS[1:])  # calculate bin centres
PARTICLE = 2112  # particle ID (proton: 2212, neutron: 2112, photon: 22, electron: 11, positron: -11)
FLUKA_DECTECTOR_NAME = "SpectraNeu"
PLOT1_TITLE = "Neutron kinetic energy spectrum at water-shielding interface (10 GeV beam for iron rod)"
PLOT2_TITLE = "Neutron kinetic energy (GeV)"
LOWER_X_LIMIT = LOG_BINS[0]  # lower limit of x-scale (kinetic energy in GeV)


def g4_spectrum(filename):
    # Load data and select sampler s1
    d = pybdsim.DataPandas.Load(filename)
    s = d.get_sampler("s1.")

    # Select only particles travelling in the forward direction ("zp" denotes longitudinal direction cosine)
    # because FLUKA USRBDX used one-way fluence scoring
    direction_mask = s["zp"] > 0

    mask = (s["partID"] == PARTICLE) & direction_mask

    # Three parameters used
    kinetic_energy = s["kineticEnergy"][mask]
    weight = s["weight"][mask]
    zp = s["zp"][mask]

    # Only use entries where the three parameters are finite and kinetic energy is
    # within the required energy range
    valid = (
        np.isfinite(kinetic_energy)
        & np.isfinite(weight)
        & np.isfinite(zp)
        & (kinetic_energy > 0)
        & (kinetic_energy >= LOG_BINS[0])
        & (kinetic_energy <= LOG_BINS[-1])
    )

    kinetic_energy = kinetic_energy[valid]

    # Inverse-cosine fluence correction
    weight = weight[valid] / zp[valid]

    # Weighted histogram for kinetic energy
    counts, bin_edges = np.histogram(kinetic_energy, bins=LOG_BINS, weights=weight)

    # Variance of the weighted counts in each energy bin
    counts_var, dummy = np.histogram(kinetic_energy, bins=LOG_BINS, weights=weight**2)

    normalisation_factor = PRIMARY_EVENTS * SAMPLER_AREA * ENERGY_BIN_WIDTH

    # Convert the weighted histogram into differential fluence
    fluence = counts / normalisation_factor
    fluence_var = counts_var / (normalisation_factor**2)
    fluence_std_error = np.sqrt(fluence_var)

    return fluence, fluence_std_error


def fluka_spectrum(filename):
    data = pd.read_csv(filename)

    # Extract data corresponding to chosen particle type and arrange in ascending order according to lower boundary of
    # energy bin
    particle_data = (
        data[data["Detector_Name"] == FLUKA_DECTECTOR_NAME]
        .sort_values("Energy_Low_GeV")
        .copy()
    )

    energy_low = particle_data[
        "Energy_Low_GeV"
    ].to_numpy()  # Lower boundaries of energy bins converted into np array
    energy_high = particle_data[
        "Energy_High_GeV"
    ].to_numpy()  # Upper boundaries of energy bins converted into np array
    fluence = particle_data["Differential_Spectrum"].to_numpy()

    fluence_err = particle_data["Absolute_Error"].to_numpy()

    return energy_low, energy_high, fluence, fluence_err


def plot(g4_filename, fluka_filename):
    g4_fluence, g4_fluence_std_error = g4_spectrum(g4_filename)

    fluka_low, fluka_high, fluka_fluence, fluka_fluence_std_err = fluka_spectrum(
        fluka_filename
    )

    # Create array with the same dimensions as g4_fluence, fill all entries with NaN and set it to store floats
    ratio = np.full_like(g4_fluence, np.nan, dtype=float)
    ratio_std_err = np.full_like(g4_fluence, np.nan, dtype=float)

    valid_index = (
        np.isfinite(g4_fluence)
        & np.isfinite(fluka_fluence)
        & (g4_fluence > 0)
        & (fluka_fluence > 0)
    )

    # Calculate ratio of Geant4 to FLUKA's fluence for index where there is no zero division error
    ratio[valid_index] = g4_fluence[valid_index] / fluka_fluence[valid_index]

    ratio_std_err[valid_index] = ratio[valid_index] * np.sqrt(
        (g4_fluence_std_error[valid_index] / g4_fluence[valid_index]) ** 2
        + (fluka_fluence_std_err[valid_index] / fluka_fluence[valid_index]) ** 2
    )

    # Calculated the weighted average ratio and its associated standard error
    valid_weights = valid_index & np.isfinite(ratio_std_err) & (ratio_std_err > 0)
    weights = 1.0 / (ratio_std_err[valid_weights] ** 2)

    weighted_avg_ratio = np.average(ratio[valid_weights], weights=weights)

    weighted_avg_ratio_std_err = np.sqrt(1.0 / (np.sum(weights)))

    fig, (ax1, ax2) = subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.stairs(
        g4_fluence,
        LOG_BINS,
        color="royalblue",
        linestyle="-",
        linewidth=1.8,
        label="Geant4",
    )

    ax1.stairs(
        fluka_fluence,
        append(fluka_low, fluka_high[-1]),
        color="darkorange",
        linestyle="--",
        linewidth=1.8,
        label="FLUKA",
    )

    ax1.set_xlim(LOWER_X_LIMIT, LOG_BINS[-1])

    ax1.set_xscale("log")
    ax1.set_yscale("log")

    ax1.set_ylabel(r"Differential fluence " r"(cm$^{-2}$ GeV$^{-1}$ primary$^{-1}$)")

    ax1.set_title(PLOT1_TITLE)

    ax1.legend(loc="upper right")
    ax1.grid(True, which="both", alpha=0.25)

    ax2.stairs(ratio, LOG_BINS, color="black", linewidth=1.5, label="Geant4 / FLUKA")

    ax2.errorbar(
        ENERGY_BIN_CENTRES,
        ratio,
        yerr=ratio_std_err,
        fmt="none",
        ecolor="black",
        capsize=4,
    )

    # Reference line: ratio = 1
    ax2.axhline(1, color="red", linestyle="--", linewidth=1.2, label="Ratio = 1")

    ax2.set_xlim(LOWER_X_LIMIT, LOG_BINS[-1])

    ax2.set_xscale("log")

    ax2.set_xlabel(PLOT2_TITLE)
    ax2.set_ylabel("Geant4 / FLUKA")

    ax2.legend(loc="upper right")

    stats_text = f"Weighted Avg: {weighted_avg_ratio:.3f} $\\pm$ {weighted_avg_ratio_std_err:.3f}"
    ax2.text(
        0.985,
        0.76,
        stats_text,
        transform=ax2.transAxes,
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor="lightgray",
            alpha=0.8,
        ),
    )

    ax2.grid(True, which="both", alpha=0.25)

    tight_layout()
    show()
