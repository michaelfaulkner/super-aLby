import json
import os
import importlib
import sys
import pandas as pd
import numpy as np

this_directory = os.path.dirname(os.path.abspath(__file__))
src_directory = os.path.abspath(this_directory + "/../")
sys.path.insert(0, src_directory)
helper_methods = importlib.import_module("helper_methods")
parsing = importlib.import_module("base.parsing")
strings = importlib.import_module("base.strings")

def main(config_folder, min_N, max_N, min_iter, max_iter, savefile):

    min_N = int(min_N)
    max_N = int(max_N)
    min_iter = float(min_iter)
    max_iter = float(max_iter)

    mean_events_data = np.zeros((max_N+1, len(os.listdir(config_folder))))


    for N_index in range(min_N, max_N):

        for index, folder in enumerate(os.listdir(config_folder)):
            config_file_string = os.path.join(
                config_folder, folder, f"{N_index}.ini")
            print(config_file_string)
            config = parsing.read_config(
                parsing.parse_options([config_file_string]).config_file)
            (config_file_mediator, potential, _, samplers, sample_directory, temperature,
            number_of_equilibration_iterations, number_of_observations, number_of_particles,
            size_of_particle_space) = helper_methods.get_basic_config_data(config_file_string)

            timestep = parsing.get_value(
                            config, strings.to_camel_case(potential), "timestep")
            mean_events_data[index, 0] =  timestep

            filepath = os.path.join(f"{sample_directory}", "sim_params.json")
            with open(filepath, "r") as file:
                data = json.load(file)

 
            mean_events_data[index, N_index + 1] = data["mean_event_rate"].copy()

    np.savetxt(os.path.join(sample_directory, f"{savefile}.csv"), mean_events_data, delimiter = ",")


