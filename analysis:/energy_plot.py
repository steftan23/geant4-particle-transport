import pybdsim
import numpy as np
from pylab import *

AREA = (
    70**2
)  # 2D surface area normalisation factor used to calculate energy per unit volume


def plot(filename):

    d = pybdsim.Data.Load(filename)

    # Extract histograms
    total = d.histograms3d["Event/MergedHistograms/EnergyMesh-totalDep"]
    neutron = d.histograms3d["Event/MergedHistograms/EnergyMesh-neutronDep"]
    photon = d.histograms3d["Event/MergedHistograms/EnergyMesh-photonDep"]
    electron = d.histograms3d["Event/MergedHistograms/EnergyMesh-electronDep"]
    proton = d.histograms3d["Event/MergedHistograms/EnergyMesh-protonDep"]

    # Project histograms onto z-axis
    p_total = total.ProjectionZ("total_z")
    p_neutron = neutron.ProjectionZ("neutron_z")
    p_photon = photon.ProjectionZ("photon_z")
    p_electron = electron.ProjectionZ("electron_z")
    p_proton = proton.ProjectionZ("proton_z")

    projections = {
        "Total": p_total,
        "Neutron": p_neutron,
        "Photon": p_photon,
        "Electron": p_electron,
        "Proton": p_proton,
    }

    plt.figure(figsize=(10, 6))

    data = {}

    for name, hist in projections.items():

        n = hist.GetNbinsX()

        # Create array containing centre of each bin
        z = np.array([hist.GetBinCenter(i) for i in range(1, n + 1)])

        # Create array containing values for energy deposited in each bin
        energy = np.array([hist.GetBinContent(i) for i in range(1, n + 1)])

        # Create array containing std error for energy deposited in each bin
        energy_err = np.array([hist.GetBinError(i) for i in range(1, n + 1)])

        x = z * 100 + 15  # x-coordinate correction to match FLUKA

        # For each particle species, store the longitudinal position, normalised energy value and the associated error in data dict
        data["x_position_cm"] = x
        data[name] = energy / AREA
        data[name + "_error"] = energy_err / AREA

        # Plot energy deposited against longitudinal position for each particle type
        lines = plt.step(x, energy / AREA, where="mid", label=name)
        color = lines[0].get_color()

        plt.errorbar(
            x,
            energy / AREA,
            yerr=energy_err / AREA,
            fmt="none",
            ecolor=color,
            capsize=4,
        )

    plt.xlabel("Longitudinal position (cm)")
    plt.ylabel("Energy deposited (GeV / cm\u207b\u00b3 / primary)")
    plt.title("Energy deposition profile (Geant4)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    headers = [
        "x_position_cm",
        "Total",
        "Total_error",
        "Neutron",
        "Neutron_error",
        "Photon",
        "Photon_error",
        "Electron",
        "Electron_error",
        "Proton",
        "Proton_error",
    ]

    dataset = np.column_stack([data[column] for column in headers])

    # Create CSV file from energy deposition dataset
    np.savetxt(
        "energy_deposition_g4_1GeV.csv",
        dataset,
        delimiter=",",
        header=",".join(headers),
    )

    plt.show()
