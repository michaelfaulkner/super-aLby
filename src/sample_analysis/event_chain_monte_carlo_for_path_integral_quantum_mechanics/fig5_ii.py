import numpy as np
import os
import importlib
import matplotlib.pyplot as plt
import sample_getter
import sys
from markov_chain_diagnostics import get_sample_mean_and_error
import matplotlib

this_directory = os.path.dirname(os.path.abspath(__file__))
src_directory = os.path.abspath(this_directory + "/../")
sys.path.insert(0, src_directory)
helper_methods = importlib.import_module("helper_methods")
parsing = importlib.import_module("base.parsing")
strings = importlib.import_module("base.strings")

matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.use('Agg')
def analytical_x2(mass, omega, N_tau, timestep):
    """
    Returns the analytical value of <x^2>.

    Parameters
    ----------
    mass : float
        The mass of the quantum particle.
    omega : float
        The frequency of oscillation.
    N_tau : int
        The number of timeslices that the system is split into.
    timestep : float
        The discretisation parameter.
    Returns
    -------
    The analytical value of <x^2>
    """
    auxilliary = 1.0 + 0.5 * timestep**2 * omega**2 - timestep * \
        omega * np.sqrt(1 + 0.25 * timestep**2 * omega**2)

    return (1.0 / (2.0 * mass * omega * np.sqrt(1.0 + 0.25 * timestep**2 * omega**2))) * ((1 + auxilliary**N_tau) /
                                                                                          (1 - auxilliary**N_tau))


def main(x2_data_path, x2_data_path_metrop, N, propertime, mass, omega):
    r"""
    Produces plots comparing the numerical and analytical values of <x^2> for the 1D quantum harmonic oscillator
    potential.

    Parameters
    ----------
    x2_data_path : str 
        Filepath for the ECMC x^2 data.
    x2_data_path_metrop : str
        Filepath for the Metropolis x^2 data
    N : int
        Number of independent simulation runs to average over.
      
    mass : float
        The mass of the quantum particle.
    omega : float
        The frequency of oscillation.
    
    Returns
    -------
    None
    """

    N = int(N)
    propertime = float(propertime)
    mass = float(mass)
    omega = float(omega)

    timestep_data = np.load(os.path.join(x2_data_path, "x2_ecmc_0.npy"))[:, 1]
    storage_arr = np.zeros((len(timestep_data), N))
    sorted_timestep = timestep_data[np.argsort(timestep_data)]

    for index in range(N):
        x2_timestep = np.load(os.path.join(
            x2_data_path, f"x2_ecmc_{index}.npy"))
        x2_data = x2_timestep[:, 0]
        timestep_data = x2_timestep[:, 1]
        argsorted_data = np.argsort(timestep_data)
        timestep_argsorted = timestep_data[argsorted_data]
        x2_data = x2_data[argsorted_data]
        storage_arr[:, index] = x2_data

    x2_mean_arr = np.mean(storage_arr, axis=1)

    x2_mean_arr = x2_mean_arr[sorted_timestep >= 0.01]
    err = np.std(storage_arr, axis=1)
    err = err[sorted_timestep >= 0.01]
    sorted_timestep = sorted_timestep[sorted_timestep >= 0.01]
    sorted_N = propertime / sorted_timestep
    analytical_data = np.zeros(len(x2_mean_arr))

    for t_index, timestep in enumerate(sorted_timestep):
        print(timestep)
        analytical_x2_val = analytical_x2(
            mass, omega, propertime/timestep, timestep)
        analytical_data[t_index] = analytical_x2_val


    timestep_data = np.load(os.path.join(x2_data_path_metrop, "x2_ecmc_0.npy"))[:, 1]
    storage_arr = np.zeros((len(timestep_data), N))
    sorted_timestep = timestep_data[np.argsort(timestep_data)]

    for index in range(N):
        x2_timestep = np.load(os.path.join(
            x2_data_path_metrop, f"x2_ecmc_{index}.npy"))
        x2_data = x2_timestep[:, 0]
        timestep_data = x2_timestep[:, 1]
        argsorted_data = np.argsort(timestep_data)
        timestep_argsorted = timestep_data[argsorted_data]
        x2_data = x2_data[argsorted_data]
        storage_arr[:, index] = x2_data

    x2_mean_arr_metrop = np.mean(storage_arr, axis=1)

    x2_mean_arr_metrop = x2_mean_arr_metrop[sorted_timestep >= 0.01]
    metrop_err = np.std(storage_arr, axis=1)
    metrop_err = metrop_err[sorted_timestep >= 0.01]
    sorted_timestep = sorted_timestep[sorted_timestep >= 0.01]
    sorted_N = propertime / sorted_timestep
    analytical_data = np.zeros(len(x2_mean_arr_metrop))

    for t_index, timestep in enumerate(sorted_timestep):
        print(timestep)
        analytical_x2_val = analytical_x2(
            mass, omega, propertime/timestep, timestep)
        analytical_data[t_index] = analytical_x2_val    


    ratio_numerical_analytical_metrop = x2_mean_arr_metrop / analytical_data
    ratio_err_metrop = metrop_err / analytical_data
    ratio_numerical_analytical_ecmc = x2_mean_arr / analytical_data
    ratio_err_ecmc = err / analytical_data

    fig, ax = plt.subplots(1,1)

    ax.errorbar(sorted_N, ratio_numerical_analytical_ecmc, ratio_err_ecmc, color = "#f55f74",
                label = "ECMC", fmt='o', capsize=3, markersize=10)
    ax.errorbar(sorted_N, ratio_numerical_analytical_metrop, ratio_err_metrop, color = "#0d7d87",
                label = "Metropolis MC", fmt='^', capsize=3, markersize=8)

    ax.tick_params(direction="in", left="off",labelleft="off", axis='both', which='both', labelsize=17)
    legend = ax.legend(loc='lower left', fontsize=15)
    legend.get_frame().set_edgecolor('k')
    legend.get_frame().set_lw(2.0)
    ax.set_yticks([0.85, 0.9, 0.95, 1.0])
    ax.set_xscale("log")

    ax.set_xlabel(r"$N_{\tau}$", fontsize = 30)
    ax.set_ylabel(r"$\overline{\langle x^2_j\rangle}_{\rm MC, \it n}/\overline{\langle x^2_j \rangle}_{\rm E}$", fontsize = 30)
    plt.setp(ax.spines.values(), lw=1.5, color='black')

    plt.tight_layout()
    plt.savefig("qho_numerical_analytical_ratio.pdf")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
