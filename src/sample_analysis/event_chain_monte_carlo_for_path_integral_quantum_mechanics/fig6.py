from configparser import NoOptionError
from markov_chain_diagnostics import get_cumulative_distribution, get_sample_mean_and_error
import importlib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os
import sample_getter
import sys
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.use('Agg')

# Add the directory that contains the module plotting_functions to sys.path
this_directory = os.path.dirname(os.path.abspath(__file__))
src_directory = os.path.abspath(this_directory + "/../")
sys.path.insert(0, src_directory)
helper_methods = importlib.import_module("helper_methods")
parsing = importlib.import_module("base.parsing")
strings = importlib.import_module("base.strings")
matplotlib.use('Agg')
matplotlib.rcParams['text.latex.preamble'] = r"\usepackage{amsmath}"

def main(qho_config_file_string, qah_config_file_string, qho_metrop_config_file_string, qah_metrop_config_file_string):

    """
    Plots CDFs of Metropolis and ECMC for the QHO and QAH.
    Parameters
    ----------
    qho_config_file_string : str
        Filepath to the config file for the QHO for ECMC.
    qah_config_file_string : str
        Filepath to the config file for the QAH for ECMC.
    qho_metrop_config_file_string : str
        Filepath to the config file for the QHO for Metropolis.
    qah_metrop_config_file_string : str
        Filepath to the config file for the QAH for Metropolis.
    Returns
    -------
    None
    """
   

    config = parsing.read_config(parsing.parse_options([qho_metrop_config_file_string]).config_file)
    (config_file_mediator, potential, _, samplers, qho_sample_directory, temperature, qho_number_of_equilibration_iterations,
     _, qho_number_of_particles, qho_size_of_particle_space) = helper_methods.get_basic_config_data(qho_metrop_config_file_string)

    config = parsing.read_config(parsing.parse_options([qah_metrop_config_file_string]).config_file)
    (config_file_mediator, potential, _,  samplers, qah_sample_directory, temperature, qah_number_of_equilibration_iterations,
     _, qah_number_of_particles, qah_size_of_particle_space) = helper_methods.get_basic_config_data(qah_metrop_config_file_string)
    

    
    
    qho_reference_sample = sample_getter.get_mean_squared_positions(qho_sample_directory, temperature, 0,
                                                              qho_number_of_particles, qho_number_of_equilibration_iterations
                                                              ).flatten()

    qah_reference_sample = sample_getter.get_mean_squared_positions(qah_sample_directory, temperature, 0,
                                                              qho_number_of_particles, qho_number_of_equilibration_iterations
                                                              ).flatten()
    
    config = parsing.read_config(parsing.parse_options([qho_config_file_string]).config_file)
    (config_file_mediator, potential, _, samplers, qho_sample_directory, temperature, qho_number_of_equilibration_iterations,
     _, qho_number_of_particles, qho_size_of_particle_space) = helper_methods.get_basic_config_data(qho_config_file_string)

    config = parsing.read_config(parsing.parse_options([qah_config_file_string]).config_file)
    (config_file_mediator, potential, _,  samplers, qah_sample_directory, temperature, qah_number_of_equilibration_iterations,
     _, qah_number_of_particles, qah_size_of_particle_space) = helper_methods.get_basic_config_data(qah_config_file_string)
    

    qho_reference_cdf = get_cumulative_distribution(qho_reference_sample)
    qah_reference_cdf = get_cumulative_distribution(qah_reference_sample)
       

    qho_sample = sample_getter.get_mean_squared_positions(qho_sample_directory, temperature, 0,
                                                              qho_number_of_particles, qho_number_of_equilibration_iterations
                                                              ).flatten()
    qah_sample = sample_getter.get_mean_squared_positions(qah_sample_directory, temperature, 0,
                                                            qah_number_of_particles, qah_number_of_equilibration_iterations
                                                            ).flatten()

    qho_sample_cdf = get_cumulative_distribution(qho_sample)
    qah_sample_cdf = get_cumulative_distribution(qah_sample)
    
        
    fig, ax = plt.subplots(1,2, sharey=True)
    ax[0].plot(qho_reference_cdf[0], qho_reference_cdf[1], color="#f55f74", linewidth=4, linestyle='-',
                label=f'Metrop')
    ax[0].plot(qho_sample_cdf[0], qho_sample_cdf[1], color="#0d7d87", linewidth=3, linestyle='-',
                label=f'ECMC')
    ax[1].plot(qah_reference_cdf[0], qah_reference_cdf[1], color="#8cc5e3", linewidth=3, linestyle='-',
                label=f'Metrop')
    ax[1].plot(qah_sample_cdf[0], qah_sample_cdf[1], color="#4a2377", linewidth=3, linestyle='-',
                label=f'ECMC')
   

    ax[0].set_xlabel(r"$y$", fontsize=40, labelpad=-10)
    ax[1].set_xlabel(r"$y$", fontsize=40, labelpad=-12)
    ax[0].set_ylabel(r"$ F_n \left( Y < y \right)$", fontsize=25)
    ax[0].tick_params(axis='both', which='major', labelsize=16)
    ax[1].tick_params(axis='x', which='major', labelsize=16)



    legend = ax[0].legend(fontsize=14, loc = "lower right")
    legend.get_frame().set_edgecolor('k')
    legend = ax[1].legend(fontsize=14)
    legend.get_frame().set_edgecolor('k')
    
    plt.tight_layout()


    ax[0].tick_params(direction="in", left="off",labelleft="off")
    plt.tight_layout()
    plt.savefig("convergence_paper.pdf")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])