import matplotlib.pyplot as plt
import numpy as np
import pyflubl
import pandas as pd


# =====================
# Extract FLUKA Files
# =====================

def fluka_edep_extraction(filename):
    """
    Extract FLUKA energy deposition data and
    statistical uncertainties from a processed .bnn file.
    """

    usrbin = pyflubl.Analysis.openFile(filename, "usrbin")

    print("Number of detectors:", len(usrbin.detector))

    return usrbin


# =====================
# Separate the Detectors
# =====================

def detector_separation(usrbin):
    """
    Separate all n Cartesian detectors into individual arrays.
    """

    detectors = {}

    for i, det in enumerate(usrbin.detector):

        # Extract 3D energy deposition data
        data = det.data.copy()

        # Extract FLUKA relative statistical uncertainties (%)
        relative_error = det.errors.copy()

        # Check that data and uncertainties have matching shapes
        if data.shape != relative_error.shape:
            raise ValueError(
                f"Detector {det.name}: "
                "Data and uncertainty shapes do not match."
            )

        # Calculate bin edges
        x_edges = np.linspace(
            det.e1low, det.e1high, det.e1n + 1
        )

        y_edges = np.linspace(
            det.e2low, det.e2high, det.e2n + 1
        )

        z_edges = np.linspace(
            det.e3low, det.e3high, det.e3n + 1
        )

        # Calculate bin centres
        x = (x_edges[:-1] + x_edges[1:]) / 2
        y = (y_edges[:-1] + y_edges[1:]) / 2
        z = (z_edges[:-1] + z_edges[1:]) / 2

        # Store detector data
        detectors[i] = {
            "name": det.name,
            "data": data,
            "relative_error": relative_error,
            "x": x,
            "y": y,
            "z": z,
            "x_edges": x_edges
        }

        print(f"Detector {i}: {det.name}")
        print(f"Data shape: {data.shape}")
        print(f"Error shape: {relative_error.shape}")


    return detectors


# =====================
# Energy Deposition Profile
# =====================

def energy_profile(detector):
    """
    Calculate mean energy deposition along X.
    Beam direction is X.
    """

    data = detector["data"]

    # Average over Y and Z
    energy = np.mean(data, axis=(1, 2))

    return energy


# =====================
# Statistical Error Profile
# =====================

def error_profile(detector):
    """
    Extract FLUKA relative statistical uncertainties
    from the .bnn file and propagate them through
    the transverse averaging over Y and Z.

    Assumes statistically independent voxels.
    """

    data = detector["data"].astype(np.float64)

    # FLUKA relative statistical uncertainties (%)
    errors = detector["relative_error"].astype(np.float64)

    # Number of transverse bins
    Ny = data.shape[1]
    Nz = data.shape[2]

    N = Ny * Nz

    # Convert relative voxel uncertainties to absolute
    voxel_absolute_error = np.abs(data) * errors

    # Propagate uncertainties through transverse averaging
    absolute_error = np.sqrt(
        np.sum(voxel_absolute_error**2, axis=(1, 2))
    ) / N

    # Obtain mean energy deposition profile
    energy = energy_profile(detector)

    # Convert projected absolute error to relative error (%)
    relative_error = np.full_like(
        energy, np.nan, dtype=np.float64
    )

    np.divide(
        100 * absolute_error,
        np.abs(energy),
        out=relative_error,
        where=energy != 0
    )

    return relative_error, absolute_error


# =====================
# Plotting Detectors
# =====================

def detector_plotter(detectors, plot_filename,
                     save_individual_plots=False):
    """
    Plot individual detector histograms along X
    with FLUKA statistical uncertainties.

    True  = Save individual graphs
    False = Display without saving
    """

    for i, detector in detectors.items():

        # Extract energy deposition
        energy = energy_profile(detector)

        # Extract statistical uncertainties
        relative_error, absolute_error = error_profile(detector)

        fig, ax = plt.subplots(figsize=(10, 6))

        # Histogram outline instead of filled bars
        histogram = ax.stairs(
            energy,
            detector["x_edges"],
            label=detector["name"],
            linewidth=1.5
        )

        # Plot statistical error bars
        ax.errorbar(
            detector["x"],
            energy,
            yerr=absolute_error,
            fmt="none",
            ecolor=histogram.get_edgecolor(),
            elinewidth=0.8,
            capsize=2
        )

        ax.set_xlabel("X [cm]")
        ax.set_ylabel("Mean Energy Deposition")
        ax.set_title(f"{detector['name']} Energy Deposition")

        ax.grid(True, alpha=0.3)
        ax.legend()

        fig.tight_layout()

        # Save only when requested
        if save_individual_plots:

            filename = f"{plot_filename}_{i}.png"

            fig.savefig(filename, dpi=300)

            print(f"Saved plot: {filename}")

        plt.show()
        plt.close(fig)


# =====================
# Combined Graph
# =====================

def combined_graph(detectors, plot_filename):
    """
    Combine all detector histograms into one graph,
    including FLUKA statistical uncertainties.
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, detector in detectors.items():

        # Extract energy deposition
        energy = energy_profile(detector)

        # Extract statistical uncertainties
        relative_error, absolute_error = error_profile(detector)

        # Plot histogram
        histogram = ax.stairs(
            energy,
            detector["x_edges"],
            label=detector["name"],
            linewidth=1.5
        )

        # Plot statistical error bars
        ax.errorbar(
            detector["x"],
            energy,
            yerr=absolute_error,
            fmt="none",
            ecolor=histogram.get_edgecolor(),
            elinewidth=0.8,
            capsize=2
        )

    ax.set_xlabel("X [cm]")
    ax.set_ylabel("Mean Energy Deposition")
    ax.set_title("Combined Energy Deposition")

    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(plot_filename, dpi=300)

    print(f"Saved combined graph: {plot_filename}")

    plt.show()
    plt.close(fig)


# =====================
# Saving Data to CSV
# =====================

def save_to_csv(detectors, csv_filename, combined_csv_filename):
    """
    Save individual and combined energy deposition
    profiles and statistical uncertainties to CSV.
    """

    combined_data = []

    for i, detector in detectors.items():

        # Beam direction coordinates
        x = detector["x"]

        # Energy deposition profile
        energy = energy_profile(detector)

        # Statistical uncertainties
        relative_error, absolute_error = error_profile(detector)

        # Create DataFrame
        df = pd.DataFrame({
            "X_cm": x,
            "Energy_Deposition": energy,
            "Relative_Error_Percent": relative_error,
            "Absolute_Error": absolute_error
        })

        # Save individual detector CSV
        filename = f"{csv_filename}_{i}.csv"

        df.to_csv(filename, index=False)

        print(f"Saved CSV: {filename}")

        # Store detector information
        df["Detector"] = i
        df["Detector_Name"] = detector["name"]

        combined_data.append(df)

    # Save combined CSV
    if combined_data:

        combined_df = pd.concat(
            combined_data,
            ignore_index=True
        )

        combined_df.to_csv(
            combined_csv_filename,
            index=False
        )

        print(f"Saved combined CSV: {combined_csv_filename}")


# =====================
# Main Programme
# =====================

def main():

    # ---------------------
    # Input FLUKA File
    # ---------------------

    fluka_energy = "FastWeek71cmBin_22.bnn"

    # ---------------------
    # Choose Plot Filenames
    # ---------------------

    individual_plot_name = "FastEnergy_Deposition"

    combined_plot_name = "FastCombined_Energy_Deposition.png"

    # ---------------------
    # Choose CSV Filenames
    # ---------------------

    individual_csv_name = "Energy_Data"

    combined_csv_name = "Combined_Energy_Data.csv"

    # ---------------------
    # Plot Settings
    # ---------------------

    save_individual_plots = False

    # ---------------------
    # Extract FLUKA Data
    # ---------------------

    flukafile = fluka_edep_extraction(fluka_energy)

    # ---------------------
    # Separate Detectors
    # ---------------------

    detectors = detector_separation(flukafile)

    # ---------------------
    # Plot Individual Detectors
    # ---------------------

    detector_plotter(
        detectors,
        individual_plot_name,
        save_individual_plots
    )

    # ---------------------
    # Plot Combined Graph
    # ---------------------

    combined_graph(
        detectors,
        combined_plot_name
    )

    # ---------------------
    # Save Data to CSV
    # ---------------------

    save_to_csv(
        detectors,
        individual_csv_name,
        combined_csv_name
    )


# =====================
# Run Programme
# =====================

if __name__ == "__main__":
    main()