import matplotlib.pyplot as plt
import numpy as np
import pyflubl
import pandas as pd


# =====================
# Extract FLUKA Files
# =====================

def fluka_espect_extraction(filename):
    """
    Extract FLUKA USRBDX energy-spectrum data.
    """

    usrbdx = pyflubl.Analysis.openFile(filename, "usrbdx")

    print("Number of detectors:", len(usrbdx.detector))

    return usrbdx


# =====================
# Separate the Detectors
# =====================

def detector_separation(usrbdx,
                        energy_binning="linear",
                        angle_binning="linear"):
    """
    Separate all USRBDX detectors into individual arrays.

    energy_binning:
        "linear" or "log"

    angle_binning:
        "linear" or "log"
    """

    detectors = {}

    for i, det in enumerate(usrbdx.detector):

        # Extract 2D energy-angle distribution
        data = det.data.copy()

        # Number of energy and angular bins
        ne = int(det.ne)
        na = int(det.na)

        if data.shape != (ne, na):
            raise ValueError(
                f"Detector {i}: Unexpected data shape {data.shape}"
            )

        # ---------------------
        # Energy Bin Edges
        # ---------------------

        if energy_binning == "log":

            if det.elow <= 0:
                raise ValueError(
                    "Logarithmic energy bins require E_min > 0"
                )

            energy_edges = np.geomspace(
                det.elow,
                det.ehigh,
                ne + 1
            )

        elif energy_binning == "linear":

            energy_edges = np.linspace(
                det.elow,
                det.ehigh,
                ne + 1
            )

        else:
            raise ValueError(
                "energy_binning must be 'linear' or 'log'"
            )

        # ---------------------
        # Angular Bin Edges
        # ---------------------

        if angle_binning == "linear":

            angle_edges = np.linspace(
                det.alow,
                det.ahigh,
                na + 1
            )

        elif angle_binning == "log":

            # FLUKA's first logarithmic angular bin
            # starts at zero solid angle.

            if na == 1:
                angle_edges = np.array([0.0, det.ahigh])

            else:
                if det.alow <= 0:
                    raise ValueError(
                        "Log angular binning requires "
                        "a positive first-bin upper boundary"
                    )

                angle_edges = np.concatenate((
                    [0.0],
                    np.geomspace(
                        det.alow,
                        det.ahigh,
                        na
                    )
                ))

        else:
            raise ValueError(
                "angle_binning must be 'linear' or 'log'"
            )

        # ---------------------
        # Energy Bin Centres
        # ---------------------

        if energy_binning == "log":

            energy = np.sqrt(
                energy_edges[:-1] * energy_edges[1:]
            )

        else:

            energy = (
                energy_edges[:-1] + energy_edges[1:]
            ) / 2

        # ---------------------
        # Decode Detector Name
        # ---------------------

        name = det.name

        if isinstance(name, bytes):
            name = name.decode(
                "ascii",
                errors="replace"
            ).strip()

        # ---------------------
        # Store Detector Data
        # ---------------------

        detectors[i] = {
            "name": name,
            "data": data,
            "energy": energy,
            "energy_edges": energy_edges,
            "angle_edges": angle_edges,
            "energy_binning": energy_binning,
            "ne": ne,
            "na": na
        }

        print(
            f"Detector {i}: {name}, "
            f"Energy bins: {ne}, "
            f"Angular bins: {na}"
        )

    return detectors


# =====================
# Spectra Profile
# =====================

def spect_profile(detector):
    """
    Calculate the differential energy spectrum
    integrated over solid angle.
    """

    data = detector["data"]

    angle_edges = detector["angle_edges"]

    # Width of each angular bin in steradians
    angle_widths = np.diff(angle_edges)

    # Integrate over solid angle
    spectrum = np.sum(
        data * angle_widths[np.newaxis, :],
        axis=1
    )

    return spectrum


# =====================
# Extract USRBDX Errors
# =====================

def extract_usrbdx_errors(filename):
    """
    Read FLUKA's angle-integrated spectrum and percentage
    uncertainties from the matching _tab.lis file.
    No regular expressions or uncertainty propagation.
    """

    results = {}
    current_detector = None

    with open(filename, "r") as file:

        for line in file:

            line = line.strip()
            text = " ".join(line.lstrip("#").split())
            lower = text.lower()

            # Identify the angle-integrated detector header
            if lower.startswith("detector n"):

                current_detector = None

                if "integrated over solid angle" in lower:

                    header = text.split(":", 1)[1]
                    fields = header.split("(", 1)[0].split()
                    current_detector = int(fields[0]) - 1
                    name = " ".join(fields[1:])

                    if current_detector in results:
                        raise ValueError(
                            f"Duplicate detector {current_detector + 1} "
                            f"in {filename}"
                        )

                    results[current_detector] = {
                        "name": name,
                        "rows": []
                    }

                continue

            # Stop before angular distributions (including
            # single-angle blocks, which also have four columns).
            if lower.startswith(("double differential",
                                 "number of solid angle intervals",
                                 "block n")):
                current_detector = None
                continue

            if current_detector is None or not line:
                continue

            if line.startswith("#"):
                continue

            columns = line.split()

            if len(columns) != 4:
                raise ValueError(
                    f"Expected four columns in integrated spectrum: {line}"
                )

            values = [
                float(value.replace("D", "E").replace("d", "e"))
                for value in columns
            ]

            results[current_detector]["rows"].append(values)

    if not results:
        raise ValueError(
            f"No angle-integrated USRBDX spectra found in {filename}."
        )

    for result in results.values():
        result["rows"] = np.asarray(result["rows"], dtype=np.float64)

    return results


# =====================
# Assign Statistical Errors
# =====================

def assign_statistical_errors(detectors, filename):
    """
    Match FLUKA's stored integrated errors to the binary
    spectra loaded using pyflubl.
    """

    results = extract_usrbdx_errors(filename)

    if results.keys() != detectors.keys():
        raise ValueError("Detector numbers differ between .bnx and _tab.lis.")

    for i, detector in detectors.items():

        result = results[i]
        rows = result["rows"]
        name = detector["name"].strip()
        energy_edges = detector["energy_edges"]

        if result["name"] != name:
            raise ValueError(
                f"Detector {i}: Name mismatch: {name!r} vs {result['name']!r}."
            )

        if rows.shape != (detector["ne"], 4):
            raise ValueError(f"Detector {name}: Energy bin counts do not match.")

        # ASCII values are rounded by FLUKA. Allow a small
        # relative tolerance when comparing with binary values.
        if not (
            np.allclose(rows[:, 0], energy_edges[:-1], rtol=1e-3, atol=0)
            and np.allclose(rows[:, 1], energy_edges[1:], rtol=1e-3, atol=0)
        ):
            raise ValueError(f"Detector {name}: Energy bin edges do not match.")

        spectrum = spect_profile(detector)

        if not np.allclose(spectrum, rows[:, 2], rtol=1e-3, atol=0):
            raise ValueError(
                f"Detector {name}: Binary and ASCII spectra do not match. "
                "Check the files, angular binning and normalisation."
            )

        relative_error = rows[:, 3].copy()

        if not np.all(np.isfinite(relative_error) & (relative_error >= 0)):
            raise ValueError(f"Detector {name}: Invalid relative uncertainties.")

        detector["relative_error"] = relative_error

        print(f"Loaded FLUKA statistical uncertainties: {name}")

    return detectors


# =====================
# Statistical Error Profile
# =====================

def error_profile(detector):
    """
    Return FLUKA's relative statistical uncertainty (%)
    and the absolute uncertainty of the integrated spectrum.
    """

    relative_error = detector["relative_error"]
    spectrum = spect_profile(detector)

    absolute_error = np.abs(spectrum) * relative_error / 100

    return relative_error, absolute_error


# ====================================
# Plot Spectra Individually (optional)
# ====================================

def detector_plotter(detectors,
                     plot_filename,
                     save_individual_plots=False,
                     show_plots=True,
                     log_y=False):
    """
    Plot individual USRBDX energy spectra.

    save_individual_plots:
        True = Save individual plots
        False = Do not save individual plots
    """

    for i, detector in detectors.items():

        spectrum = spect_profile(detector)
        relative_error, absolute_error = error_profile(detector)

        energy_edges = detector["energy_edges"]

        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot histogram outline
        histogram = ax.stairs(
            spectrum,
            energy_edges,
            label=detector["name"],
            linewidth=1.5,
            baseline=None
        )

        # Plot FLUKA statistical uncertainties at the bin centres.
        # Zero-valued scores cannot be displayed on a log axis.
        valid = np.isfinite(spectrum) & np.isfinite(absolute_error)
        if log_y:
            valid &= spectrum > 0

        ax.errorbar(
            detector["energy"][valid],
            spectrum[valid],
            yerr=absolute_error[valid],
            fmt="none",
            ecolor=histogram.get_edgecolor(),
            elinewidth=0.8,
            capsize=2
        )

        # Logarithmic energy axis if requested
        if detector["energy_binning"] == "log":
            ax.set_xscale("log")

        if log_y:
            ax.set_yscale("log")

        ax.set_xlabel("Energy [GeV]")

        ax.set_ylabel("Differential Spectrum")

        ax.set_title(
            f"{detector['name']} Energy Spectrum"
        )

        ax.grid(True, alpha=0.3)

        ax.legend()

        fig.tight_layout()

        # ---------------------
        # Save Individual Plot
        # ---------------------

        if save_individual_plots:

            filename = f"{plot_filename}_{i}.png"

            fig.savefig(
                filename,
                dpi=300
            )

            print(f"Saved plot: {filename}")

        if show_plots:
            plt.show()

        plt.close(fig)


# =====================
# Combined Graph
# =====================

def combined_plot(detectors,
                  plot_filename,
                  save_plot=True,
                  show_plots=True,
                  log_y=False):
    """
    Combine all detector energy spectra
    into one histogram-style graph.
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, detector in detectors.items():

        spectrum = spect_profile(detector)
        relative_error, absolute_error = error_profile(detector)

        energy_edges = detector["energy_edges"]

        histogram = ax.stairs(
            spectrum,
            energy_edges,
            label=detector["name"],
            linewidth=1.5,
            baseline=None
        )

        # Plot FLUKA statistical uncertainties at the bin centres.
        # Zero-valued scores cannot be displayed on a log axis.
        valid = np.isfinite(spectrum) & np.isfinite(absolute_error)
        if log_y:
            valid &= spectrum > 0

        ax.errorbar(
            detector["energy"][valid],
            spectrum[valid],
            yerr=absolute_error[valid],
            fmt="none",
            ecolor=histogram.get_edgecolor(),
            elinewidth=0.8,
            capsize=2
        )

    # Use log energy axis when all detectors
    # have logarithmic energy binning.
    if detectors and all(
        det["energy_binning"] == "log"
        for det in detectors.values()
    ):
        ax.set_xscale("log")

    if log_y:
        ax.set_yscale("log")

    ax.set_xlabel("Energy [GeV]")

    ax.set_ylabel("Differential Spectrum")

    ax.set_title("Combined Energy Spectra")

    ax.grid(True, alpha=0.3)

    ax.legend()

    fig.tight_layout()

    # ---------------------
    # Save Combined Graph
    # ---------------------

    if save_plot:

        fig.savefig(
            plot_filename,
            dpi=300
        )

        print(f"Saved combined graph: {plot_filename}")

    if show_plots:
        plt.show()

    plt.close(fig)


# =====================
# Save to CSV
# =====================

def save_to_csv(detectors,
                csv_filename,
                combined_csv_filename):
    """
    Save individual energy spectra and
    combined spectra to CSV files.
    """

    combined_data = []

    for i, detector in detectors.items():

        # Energy bin centres
        energy = detector["energy"]

        # Energy bin boundaries
        energy_edges = detector["energy_edges"]

        # Differential energy spectrum
        spectrum = spect_profile(detector)

        # FLUKA statistical uncertainties
        relative_error, absolute_error = error_profile(detector)

        # Width of each energy bin
        energy_widths = np.diff(energy_edges)

        # Spectrum integrated over each energy bin
        spectrum_per_bin = spectrum * energy_widths

        # Absolute uncertainty on the bin-integrated spectrum
        absolute_error_per_bin = absolute_error * energy_widths

        # ---------------------
        # Create DataFrame
        # ---------------------

        df = pd.DataFrame({
            "Energy_Low_GeV": energy_edges[:-1],
            "Energy_High_GeV": energy_edges[1:],
            "Energy_GeV": energy,
            "Differential_Spectrum": spectrum,
            "Spectrum_Per_Bin": spectrum_per_bin,
            "Relative_Error_Percent": relative_error,
            "Absolute_Error": absolute_error,
            "Absolute_Error_Per_Bin": absolute_error_per_bin
        })

        # ---------------------
        # Save Individual CSV
        # ---------------------

        filename = f"{csv_filename}_{i}.csv"

        df.to_csv(
            filename,
            index=False
        )

        print(f"Saved CSV: {filename}")

        # Add detector information
        df["Detector"] = i
        df["Detector_Name"] = detector["name"]

        combined_data.append(df)

    # ---------------------
    # Save Combined CSV
    # ---------------------

    if combined_data:

        combined_df = pd.concat(
            combined_data,
            ignore_index=True
        )

        combined_df.to_csv(
            combined_csv_filename,
            index=False
        )

        print(
            f"Saved combined CSV: {combined_csv_filename}"
        )


# =====================
# Main Programme
# =====================

def main():

    # ---------------------
    # Input FLUKA File
    # ---------------------

    fluka_spectra = "FastWeek6ESpect_32.bnx"
    fluka_errors = "FastWeek6ESpect_32_tab.lis"

    # ---------------------
    # Scoring Configuration
    # ---------------------

    # Match these settings to your FLUKA USRBDX cards
    energy_binning = "log"
    angle_binning = "linear"

    # ---------------------
    # Choose Plot Filenames
    # ---------------------

    individual_plot_name = "Energy_SpectrumErrors"

    combined_plot_name = "Combined_Energy_Spectra_Errors.png"

    # ---------------------
    # Choose CSV Filenames
    # ---------------------

    individual_csv_name = "Spectra_DataErrors"

    combined_csv_name = "Combined_Spectra_Data_Errors.csv"

    # ---------------------
    # Plot Settings
    # ---------------------

    save_individual_plots = False

    save_combined_plot = True

    show_plots = True

    log_y = True

    # ---------------------
    # Extract FLUKA Data
    # ---------------------

    flukafile = fluka_espect_extraction(
        fluka_spectra
    )

    # ---------------------
    # Separate Detectors
    # ---------------------

    detectors = detector_separation(
        flukafile,
        energy_binning=energy_binning,
        angle_binning=angle_binning
    )

    # ---------------------
    # Load FLUKA Statistical Errors
    # ---------------------

    detectors = assign_statistical_errors(detectors, fluka_errors)

    # ---------------------
    # Plot Individual Spectra
    # ---------------------

    detector_plotter(
        detectors,
        individual_plot_name,
        save_individual_plots=save_individual_plots,
        show_plots=show_plots,
        log_y=log_y
    )

    # ---------------------
    # Combined Spectrum
    # ---------------------

    combined_plot(
        detectors,
        combined_plot_name,
        save_plot=save_combined_plot,
        show_plots=show_plots,
        log_y=log_y
    )

    # ---------------------
    # Save Spectra to CSV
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

