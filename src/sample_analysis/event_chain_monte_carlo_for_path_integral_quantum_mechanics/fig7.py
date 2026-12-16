import numpy as np
import os
import importlib
import matplotlib.pyplot as plt
import sample_getter
import sys
from markov_chain_diagnostics import get_cumulative_distribution
import matplotlib
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.use('Agg')

this_directory = os.path.dirname(os.path.abspath(__file__))
src_directory = os.path.abspath(this_directory + "/../")
sys.path.insert(0, src_directory)
helper_methods = importlib.import_module("helper_methods")
parsing = importlib.import_module("base.parsing")
strings = importlib.import_module("base.strings")


def main(metrop_data, ecmc_data):
    """
    Plots traces of x^2 for Metropolis and ECMC.
    Parameters
    ----------
    metrop_data : str
        Filepath to the Metropolis x^2 data.
    ecmc_data : str
        Filepath to the ECMC x^2 data.
    Returns
    -------
    None

    """

    metrop_mean_squared_sample = np.load(metrop_data)

    ecmc_mean_squared_sample = np.load(ecmc_data)

    fig, ax = plt.subplots(1,1, figsize=(7,5))
    sample_index_cutoff = 10000
    ax.plot(np.arange(sample_index_cutoff), metrop_mean_squared_sample[:sample_index_cutoff], color = "#0d7d87", label ="Metropolis")

    ax.plot(np.arange(sample_index_cutoff), ecmc_mean_squared_sample[:sample_index_cutoff], color = "#f55f74", label = "ECMC")
    ax.tick_params(direction="in", left="off",labelleft="off", axis='both', which='both', labelsize=13)
    ax.set_xlabel("Sample index", fontsize = 25, weight = "bold")
    ax.set_ylabel(r"$|\mathbf{x}/r_0|^2$", fontsize = 25, weight = "bold")
    legend_properties = {}
    legend = fig.legend(loc  = (0.73, 0.21), prop=legend_properties)
    legend.get_frame().set_edgecolor('k')
    legend.get_frame().set_lw(1.5)
    
    plt.tight_layout()
    plt.savefig("trace.pdf")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

