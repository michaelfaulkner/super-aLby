import sys
import os
import errno

def generate_configs(timestep, N, equilibrium, samples, mass, total_T, sampling_dist, anharmonicity,
         omega_squared, input_save_str, dir, lifting_scheme):

    for i in range(N):
        output_dir = f"config_files/event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig9/{input_save_str}/{i}.ini"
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
            "samplers = standard_position_sampler \n" \
            "factor_field = no_factor_field \n" \
            "temperature = 1.0 \n" \
            f"number_of_equilibration_iterations = {equilibrium} \n" \
            f"number_of_observations = {samples} \n" \
            f"normalised_distance_between_measurements = {sampling_dist} \n" \
            f"refreshment_distribution = constant_refreshment_distribution \n" \
            f"output_directory = output/{dir}/{input_save_str}/{i} \n" \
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
            "[StandardPositionSampler] \n" \
            "\n" \
            "[ConstantRefreshmentDistribution] \n" \
            f"normalised_refreshment_distance = inf \n " \
            "\n" \
            "[ModelSettings] \n" \
            "number_of_quantum_particles = 1 \n" \
           f"number_of_timeslices = {int(total_T / timestep)} \n" \
            "size_of_particle_space = 1 \n" \
            f"range_of_initial_particle_positions = 0.0 \n")

     
def main():
    timesteps_list = [0.025, 0.05, 0.1, 0.2]
    timesteps_str = ["0025", "005", "01", "02"]

    for index, timestep in enumerate(timesteps_list):
        generate_configs(timestep, 10, 10000, 50000, 1.0, 120, 500.0, 0.0,
         1.0, timesteps_str[index], "event_chain_mote_carlo_for_path_integral_quantum_mechanics/fig9" , True)

if __name__ == '__main__':
    main()