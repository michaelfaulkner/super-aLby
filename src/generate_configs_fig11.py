import sys
import os
import errno

def generate_configs(timestep, N, equilibrium, samples, mass, total_T, sampling_dist, anharmonicity,
         omega_squared, input_save_str, dir, lifting_scheme, output):

    for i in range(N):
        output_dir = f"config_files/event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig11/{output}/{input_save_str}/{i}.ini"
        print(f"{output_dir}")
        if not os.path.exists(output_dir):
            try:
                os.makedirs(os.path.dirname(output_dir))
            except OSError as exc: # Guard against race condition
                if exc.errno != errno.EEXIST:
                    raise

        with open(output_dir, "w") as f:
            f.write("[Run] \n" \
            "mediator = event_chain_mediator \n" \
            "number_of_jobs = 1 \n" \
            "max_number_of_cpus = 1 \n" \
            "\n" \
            "[EventChainMediator] \n" \
            "potential = quantum_harmonic_oscillator_potential \n" \
            "samplers = standard_mean_position_sampler \n" \
            "factor_field = no_factor_field \n" \
            "temperature = 1.0 \n" \
            f"number_of_equilibration_iterations = {equilibrium} \n" \
            f"number_of_observations = {samples} \n" \
            f"normalised_distance_between_measurements = {sampling_dist} \n" \
            f"refreshment_distribution = constant_refreshment_distribution \n" \
            f"output_directory = output/{dir}/{output}/{input_save_str}/{i} \n" \
            "\n" \
            "[QuantumHarmonicOscillatorPotential] \n" \
            f"mass = {mass} \n" \
            f"timestep = {timestep} \n" \
            f"anharmonicity = {anharmonicity} \n" \
            f"omega_squared = {omega_squared} \n" \
            f"x_shift = 0.0 \n" \
            f"fixed_lifting_scheme = {lifting_scheme} \n" \
            "\n" \
            "[NoFactorField] \n" \
            "\n" \
            "[StandardMeanPositionSampler] \n" \
            "\n" \
            "[ConstantRefreshmentDistribution] \n" \
            f"normalised_refreshment_distance = inf \n " \
            "\n" \
            "[ModelSettings] \n" \
            "number_of_quantum_particles = 1 \n" \
           f"number_of_timeslices = {int(total_T / timestep)} \n" \
            "size_of_particle_space = 1 \n" \
            f"range_of_initial_particle_positions = 0.0 \n")

def generate_configs_metrop(timestep, N, equilibrium, samples, mass, total_T, initial_position, anharmonicity,
         omega_squared, input_save_str, dir, output):
    for i in range(N):
        output_dir = f"config_files/event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig11/{output}/{input_save_str}/{i}.ini"
        print(f"{output_dir}")
        if not os.path.exists(output_dir):
            try:
                os.makedirs(os.path.dirname(output_dir))
            except OSError as exc: # Guard against race condition
                if exc.errno != errno.EEXIST:
                    raise

        with open(output_dir, "w") as f:
            f.write("[Run] \n" \
            "mediator = metropolis_mediator \n" \
            "number_of_jobs = 1 \n" \
            "max_number_of_cpus = 1 \n" \
            "\n" \
            "[MetropolisMediator] \n" \
            "potential = quantum_harmonic_oscillator_potential \n" \
            "samplers = standard_mean_position_sampler \n" \
            "noise_distribution = unbounded_gaussian_noise_distribution\n" \
            "temperature = 1.0 \n" \
            f"number_of_equilibration_iterations = {equilibrium} \n" \
            f"number_of_observations = {samples} \n" \
            f"proposal_dynamics_adaptor_is_on = True \n" \
            f"output_directory = output/{dir}/metrop/{input_save_str}/{i} \n" \
            "\n" \
            "[QuantumHarmonicOscillatorPotential] \n" \
            f"mass = {mass} \n" \
            f"timestep = {timestep} \n" \
            f"anharmonicity = {anharmonicity} \n" \
            f"omega_squared = {omega_squared} \n" \
            f"x_shift = 0.0 \n" \
            "\n" \
            "[StandardMeanSPositionSampler] \n" \
            "\n" \
            "[UnboundedGaussianNoiseDistribution] \n" \
            "\n" \
            "[ModelSettings] \n" \
            "number_of_quantum_particles = 1 \n" \
           f"number_of_timeslices = {int(total_T / timestep)} \n" \
            "size_of_particle_space = 1 \n" \
            f"range_of_initial_particle_positions = {initial_position} \n")
        
     




def main():
    timesteps_list = [0.01, 0.015, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 0.9, 0.95, 1.0, 2.0, 3.0]
    timesteps_str = ["001", "0015", "0025", "005", "0075", "01", "015", "02", "03", "04", "05", "075", "09", "095", "1", "2", "3"]

    for index, timestep in enumerate(timesteps_list):
        generate_configs(timestep, 10, 10000, 1000000, 1.0, 120, 500.0, 0.0,
         1.0, timesteps_str[index], "event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig11" , True, "qho/event_chain")
        generate_configs(timestep, 10, 10000, 1000000, 1.0, 120, 500.0, 0.0,
         1.0, timesteps_str[index], "event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig11" , False, "qho/event_chain_symm")
        generate_configs_metrop(timestep, 10, 10000, 1000000, 1.0, 120, 0.0, 0.0,
         1.0, timesteps_str[index], "event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig11", "qho/metrop")

        generate_configs(timestep, 10, 10000, 1000000, 1.0, 120, 500.0, 1.0,
         -5.0, timesteps_str[index], "event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig11" , True, "qah/event_chain")
        generate_configs(timestep, 10, 10000, 1000000, 1.0, 120, 500.0, 1.0,
         -5.0, timesteps_str[index], "event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig11" , False, "qah/event_chain_symm")
        generate_configs_metrop(timestep, 10, 10000, 1000000, 1.0, 120, 0.0, 1.0,
         -5.0, timesteps_str[index], "event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig11", "qah/metrop")

if __name__ == '__main__':
    main()