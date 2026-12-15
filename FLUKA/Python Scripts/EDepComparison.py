import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


GEANT4_CSV = "EDepG4Errors.csv"
FLUKA_CSV = "FastEDepFlukaErrors.csv"


# ===============================
# Extract CSV files
# ===============================

def extract_csv(csvg4, csvfluka):

    csv_g4 = pd.read_csv(csvg4)
    csv_fluka = pd.read_csv(csvfluka)

    return csv_g4, csv_fluka


# ===============================
# Extract total energy detector
# ===============================

def tot_e_dep(csv_g4, csv_fluka):

    # Select FLUKA total energy detector
    fluka_total = csv_fluka[
        csv_fluka["Detector"] == 0
    ].copy()

    if fluka_total.empty:

        print("Total Energy Detector Not Found")
        return None

    # Sort both datasets by spatial position
    csv_g4 = csv_g4.sort_values("# x_position_cm")
    fluka_total = fluka_total.sort_values("X_cm")

    # Geant4 data
    x_g4 = csv_g4["# x_position_cm"].to_numpy()
    tot_dep_g4 = csv_g4["Total"].to_numpy()
    error_g4 = csv_g4["Total_error"].to_numpy()

    # FLUKA data
    x_fluka = fluka_total["X_cm"].to_numpy()
    tot_dep_fluka = fluka_total["Energy_Deposition"].to_numpy()
    error_fluka = fluka_total["Absolute_Error"].to_numpy()

    # Check that both datasets contain the same number of bins
    if len(x_g4) != len(x_fluka):

        raise ValueError(
            "Geant4 and FLUKA have different numbers of spatial bins."
        )

    # Check that each spatial bin is unique
    if (
        len(np.unique(x_g4)) != len(x_g4)
        or len(np.unique(x_fluka)) != len(x_fluka)
    ):

        raise ValueError("Duplicate spatial bins detected.")

    # Check that the spatial bins correspond
    if not np.allclose(x_g4, x_fluka, rtol=0, atol=1e-8):

        raise ValueError(
            "Geant4 and FLUKA spatial bins do not align."
        )

    return (
        x_g4,
        tot_dep_g4,
        error_g4,
        x_fluka,
        tot_dep_fluka,
        error_fluka
    )


# ===============================
# Calculate ratio and propagate
# statistical uncertainties
# ===============================

def calculate_ratio(
    tot_dep_g4,
    error_g4,
    tot_dep_fluka,
    error_fluka
):

    # Initialise arrays with NaN values
    ratio = np.full_like(tot_dep_g4, np.nan, dtype=float)

    ratio_error = np.full_like(
        tot_dep_g4, np.nan, dtype=float
    )

    # Select only physically and statistically valid bins
    valid = (
        np.isfinite(tot_dep_g4)
        & np.isfinite(tot_dep_fluka)
        & np.isfinite(error_g4)
        & np.isfinite(error_fluka)
        & (tot_dep_g4 >= 0)
        & (tot_dep_fluka > 0)
        & (error_g4 >= 0)
        & (error_fluka >= 0)
    )

    # Calculate Geant4 / FLUKA ratio
    ratio[valid] = (
        tot_dep_g4[valid] / tot_dep_fluka[valid]
    )

    # Propagate statistical uncertainties
    ratio_error[valid] = np.sqrt(

        (
            error_g4[valid] / tot_dep_fluka[valid]
        )**2

        +

        (
            tot_dep_g4[valid] * error_fluka[valid]
            / tot_dep_fluka[valid]**2
        )**2
    )

    return ratio, ratio_error


# ===============================
# Calculate inverse-variance
# weighted average and uncertainty
# ===============================

def weighted_average(ratio, ratio_error):

    # Exclude invalid ratios and zero uncertainties
    valid = (
        np.isfinite(ratio)
        & np.isfinite(ratio_error)
        & (ratio_error > 0)
    )

    if not np.any(valid):

        raise ValueError(
            "No valid ratios available for weighted averaging."
        )

    valid_ratio = ratio[valid]
    valid_error = ratio_error[valid]

    # Inverse-variance weights
    weights = 1.0 / valid_error**2

    # Weighted average
    weighted_mean = (
        np.sum(weights * valid_ratio)
        / np.sum(weights)
    )

    # Statistical uncertainty on weighted average
    weighted_error = np.sqrt(
        1.0 / np.sum(weights)
    )

    return weighted_mean, weighted_error


# ===============================
# Calculate chi-squared and
# reduced chi-squared
# ===============================

def calculate_chi_squared(
    ratio,
    ratio_error,
    weighted_mean
):

    valid = (
        np.isfinite(ratio)
        & np.isfinite(ratio_error)
        & (ratio_error > 0)
    )

    # Number of valid spatial bins
    n_bins = np.sum(valid)

    # Calculate chi-squared
    chi_squared = np.sum(
        (
            (ratio[valid] - weighted_mean)
            / ratio_error[valid]
        )**2
    )

    # Degrees of freedom
    dof = n_bins - 1

    # Calculate reduced chi-squared
    if dof > 0:

        reduced_chi_squared = chi_squared / dof

    else:

        reduced_chi_squared = np.nan

    return chi_squared, reduced_chi_squared, dof


# ===============================
# Plot comparison graph
# ===============================

def comparison_plotter(
    x_g4,
    tot_dep_g4,
    error_g4,
    x_fluka,
    tot_dep_fluka,
    error_fluka
):

    # Calculate ratio and propagated uncertainties
    ratio, ratio_error = calculate_ratio(
        tot_dep_g4,
        error_g4,
        tot_dep_fluka,
        error_fluka
    )

    # Calculate weighted average and uncertainty
    weighted_mean, weighted_error = weighted_average(
        ratio,
        ratio_error
    )

    # Calculate chi-squared
    chi_squared, reduced_chi_squared, dof = (
        calculate_chi_squared(
            ratio,
            ratio_error,
            weighted_mean
        )
    )

    # ===============================
    # Print numerical results
    # ===============================

    print("\n========================================")
    print("Geant4 / FLUKA Statistical Comparison")
    print("========================================")

    print(f"Number of valid bins: {dof + 1}")

    print(
        f"Weighted average ratio: "
        f"{weighted_mean:.6f} +/- {weighted_error:.6f}"
    )

    print(
        f"Percentage ratio: "
        f"{100 * weighted_mean:.4f} "
        f"+/- {100 * weighted_error:.4f} %"
    )

    print(
        f"Difference from unity: "
        f"{100 * (weighted_mean - 1):.4f} %"
    )

    print(f"Chi-squared: {chi_squared:.4f}")
    print(f"Degrees of freedom: {dof}")

    print(
        f"Reduced chi-squared: "
        f"{reduced_chi_squared:.4f}"
    )

    print("========================================\n")

    # ===============================
    # Initialise figure
    # ===============================

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]}
    )

    # ===============================
    # Upper plot: energy deposition
    # ===============================

    ax1.step(
        x_g4,
        tot_dep_g4,
        where="mid",
        label="Geant4",
        linewidth=2,
        color="tab:blue"
    )

    ax1.errorbar(
        x_g4,
        tot_dep_g4,
        yerr=error_g4,
        fmt="none",
        ecolor="tab:blue",
        elinewidth=1,
        capsize=2,
        alpha=0.7
    )

    ax1.step(
        x_fluka,
        tot_dep_fluka,
        where="mid",
        label="FLUKA",
        linewidth=2,
        linestyle="--",
        color="tab:orange"
    )

    ax1.errorbar(
        x_fluka,
        tot_dep_fluka,
        yerr=error_fluka,
        fmt="none",
        ecolor="tab:orange",
        elinewidth=1,
        capsize=2,
        alpha=0.7
    )

    ax1.set_ylabel(
        "Total Energy Deposition (GeV/cm$^{3}$/primary)"
    )

    ax1.set_title(
        "Geant4 vs FLUKA: Total Energy Deposition in Geometry"
    )

    ax1.minorticks_on()
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    # ===============================
    # Lower plot: ratio
    # ===============================

    # Reference line at unity
    ax2.axhline(
        1,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label="Ratio = 1"
    )

    # Weighted average uncertainty band
    ax2.axhspan(
        weighted_mean - 3*weighted_error,
        weighted_mean + 3*weighted_error,
        color="tab:green",
        alpha=0.2,
        label=r"Weighted Mean $\pm 3\sigma$"
    )

    # Weighted average line
    ax2.axhline(
        weighted_mean,
        color="tab:green",
        linestyle="--",
        linewidth=1.5,
        label=(
            f"Weighted Mean = {weighted_mean:.4f}"
            f" $\\pm$ {weighted_error:.4f}"
        )
    )

    # Ratio step plot
    ax2.step(
        x_g4,
        ratio,
        where="mid",
        color="black",
        linewidth=1.5,
        label="Geant4 / FLUKA"
    )

    # Propagated ratio uncertainties
    ax2.errorbar(
        x_g4,
        ratio,
        yerr=ratio_error,
        fmt="none",
        ecolor="black",
        elinewidth=1,
        capsize=2,
        alpha=0.7
    )

    ax2.set_xlabel("Position in x (cm)")
    ax2.set_ylabel("Geant4 / FLUKA")

    ax2.minorticks_on()
    ax2.legend(fontsize=8)
    ax2.grid(True, which="both", alpha=0.25)

    # ===============================
    # Save and display figure
    # ===============================

    plt.tight_layout()

    fig.savefig(
        "ComparisonPlot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ===============================
# Main
# ===============================

def main():

    csv_g4, csv_fluka = extract_csv(
        GEANT4_CSV,
        FLUKA_CSV
    )

    data = tot_e_dep(csv_g4, csv_fluka)

    if data is not None:

        comparison_plotter(*data)


if __name__ == "__main__":

    main()