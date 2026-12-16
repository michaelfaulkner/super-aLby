"""Module for the QuantumHardDiskPotential class"""
import numpy as np
from .worldline_potential import WorldlinePotential
from base.exceptions import ConfigurationError, MediatorError
from base.vectors import get_shortest_vectors_on_torus
from model_settings import size_of_particle_space, number_of_quantum_particles, number_of_timeslices
from model_settings import number_of_particles
from helper_methods import get_east_worldline_neighbour, get_west_worldline_neighbour

class QuantumHardDiskPotential(WorldlinePotential):
    r"""
    This class implements the quantum hard disk model in the worldline formalism.

    The Boltzmann potential corresponds to the dimensionless action,
        \delta\tau \sum_{i=1}^{N_{\tau}}[0.5 * m(x_{i+1} - x_i)^2 / (\delta\tau)^2 + V(r)],
        where m and \omega are the mass and frequency, respectively, and V(r) is the hard disk potential.

    N.B. The behaviour of the quantum hard-disk model is not yet well understood. At present there are issues with
        both Metropolis and event-chain mixing at low disk density.  We think this is due to the quantum kinetic energy
        dominating.  Factor fields along the position dimension may fix the issue.
    """

    def __init__(self, prefactor: float = 1.0, lattice_dimensionality: int = 1, mass: float = 1.0,
                 timestep: float = 0.1, disk_radius: float = 1.0, packing_fraction: float = 0.5):
        r"""
        The constructor of the QuantumHarmonicHardDiskPotential class

        Parameters
        ----------
        prefactor : float, optional
            The prefactor k of the potential.
        lattice_dimensionality : int
            The number of Cartesian dimensions of the lattice.
        mass : float
            The mass of the particle.
        timestep : float
            The size of the time step, \delta \tau.
        disk_radius : float, optional
            The radius of each disk.
        packing_fraction : float, optional
            The packing fraction of the disks (i.e. the quantum particles).  This corresponds to the mean disk density.
        """
        super().__init__(prefactor=prefactor, lattice_dimensionality=lattice_dimensionality, mass=mass,
                         timestep=timestep)
        if prefactor != 1.0:
            raise ConfigurationError(f"Give a value of 1.0 for prefactor in {self.__class__.__name__} - functionality "
                                     f"for other values is not yet provided.")
        if not (0.0 < packing_fraction <= 0.999999):
            raise ConfigurationError(f"Give a value not less than 0.1 and not greater than 1.0 for packing_fraction in "
                                     f"{self.__class__.__name__}.")
        self._disk_radius = disk_radius
        self._packing_fraction = packing_fraction
        print(f"System length is {size_of_particle_space}.")

    def get_initial_positions(self):
        """
        Returns the initial positions array.  Creates an equidistant configuration.

        Returns
        -------
        numpy.ndarray
            A two-dimensional numpy array of size (number_of_particles, dimensionality_of_particle_space); each element
            is a float and represents one Cartesian component of the position of a single particle, e.g. three
            particles (confined to two-dimensional space) at positions (0.0, 1.0), (2.0, 3.0) and (- 1.0, - 2.0) is
            represented by [[0.0 1.0] [2.0 3.0] [-1.0 -2.0]].
        """
        positions = np.zeros((number_of_particles, 1))
        distance_between_particles = size_of_particle_space / number_of_quantum_particles
        if distance_between_particles < 2 * self._disk_radius + 10e-3:
            raise ConfigurationError(f"Cannot fit {number_of_quantum_particles} of radius {self._disk_radius} on "
                                     f"particle space of size {size_of_particle_space}. N.B. particles may not touch in"
                                     "initial configuration.")
        for particle_index in range(number_of_particles):
            quantum_particle_index = particle_index % number_of_quantum_particles
            positions[particle_index] = get_shortest_vectors_on_torus(quantum_particle_index *
                                                                      distance_between_particles)
        return positions

    @staticmethod
    def get_random_event_chain_velocity():
        """
        Uniformly samples a direction of motion for the active particle from the chosen velocity distribution.

        Returns
        ----------
        random_event_chain_velocity : int or numpy.ndarray
            The uniformly sampled event-chain velocity of the active particle.  If the state space of each particle is
            a subset of the real line, the method should output an integer; otherwise it should output a one-dimensional
            numpy array (of integers) of length dimensionality_of_particle_space, where the nth component represents the
            velocity of the active particle along the nth Cartesian direction.
        """
        return 1.0

    def _get_gradient_at_index(self, positions, particle_index):
        """
        Throws an error if used in this case.  The method is only valid for smooth potential functions.

        Parameters
        ----------
        positions : numpy.ndarray
            A two-dimensional numpy array of size (number_of_particles, dimensionality_of_particle_space); each element
            is a float and represents the position of a single quantum particle.
        particle_index : int
            The index of the particle whose gradient is to be calculated.

        Returns
        -------
        float
            The dimensionless-action gradient at particle_index.
        """
        raise MediatorError(f"get_gradient() is not a valid method for {self.__class__.__name__} as this is not a "
                            f"smooth potential function.")

    def _get_potential_action_term(self, positions, active_particle_index, position_at_active_particle_index):
        r"""
        Returns the hard disk potential due to the active particle.  This quantity is infinite if any r_{ai} < \sigma
            and 0 otherwise, where \sigma is the disk radius and r_{ai} is the shortest distance between the active
            particle and some other particle i.

        Parameters
        ----------
        positions : numpy.ndarray
            A two-dimensional numpy array of size (number_of_particles, dimensionality_of_particle_space); each element
            is a float and represents the position of a single quantum particle.
        active_particle_index : int
            The index of the active particle.
        position_at_active_particle_index : float
            The position of the particle at the active particle index.

        Returns
        -------
        float
            The potential energy contribution to the pairwise dimensionless action.
        """
        quantum_particles_at_timeslice = self._get_quantum_particles_at_timeslice(active_particle_index)
        for quantum_particle_index in quantum_particles_at_timeslice:
            if quantum_particle_index != active_particle_index:
                distance = np.abs(get_shortest_vectors_on_torus(position_at_active_particle_index -
                                                                positions[quantum_particle_index]))
                if distance + 1.0e-12 < 2 * self._disk_radius:
                    return 1.0e10  # infinite potential
        return 0.0

    def get_next_event(self, positions, active_particle_index, temperature, movement_direction):
        """
        Returns the distance to the next particle event (in ECMC) and the index of the particle that triggers the event.

        Parameters
        ----------
        positions : numpy.ndarray
            A two-dimensional numpy array of size (number_of_particles, dimensionality_of_particle_space); each element
            is a float and represents the position of a single quantum particle.
        active_particle_index : int
            The index of the active particle.
        temperature : float
            The sampling temperature.  N.B. we set temperature = 1.0 (for QHO) as this quantity is for stat-phys models.
        movement_direction : int
            The active-particle direction of motion.

        Returns
        ----------
        distance_to_next_event : float
            The distance to the next particle event
        vetoing_index : int
            The index of the particle that triggers the event.
        hop_displacement : numpy.ndarray
            Net displacement through state space from active to vetoing particle.
        """
        worldline_neighbours = [get_west_worldline_neighbour(active_particle_index, number_of_quantum_particles,
                                                             number_of_timeslices),
                                get_east_worldline_neighbour(active_particle_index,  number_of_quantum_particles,
                                                             number_of_timeslices)]
        quantum_particle_neighbours = self._get_quantum_particles_at_timeslice(active_particle_index)

        (shortest_distance_to_next_factor_event, vetoing_index
         ) = self._get_next_kinetic_event(positions, active_particle_index, movement_direction, worldline_neighbours)
        distance_to_next_potential_event = 1.0e10
        potential_veto_index = None
        initial_position = positions[active_particle_index][0]

        for quantum_particle_neighbour in quantum_particle_neighbours:
            if quantum_particle_neighbour != active_particle_index:
                neighbour_quantum_particle_position = positions[quantum_particle_neighbour][0]
                epsilon = 1.0e-12
                distance_to_next_particle = neighbour_quantum_particle_position - initial_position + epsilon
                if distance_to_next_particle < 0.0:  # we need to move in direction +1
                    distance_to_next_particle += size_of_particle_space

                distance_to_next_particle = np.abs(distance_to_next_particle) - 2.0 * self._disk_radius
                if distance_to_next_particle < 0.0:
                    raise Exception(f"Negative distance to next particle, {distance_to_next_particle}")

                if distance_to_next_particle < distance_to_next_potential_event:
                    distance_to_next_potential_event = distance_to_next_particle
                    potential_veto_index = quantum_particle_neighbour
                    
        if distance_to_next_potential_event < shortest_distance_to_next_factor_event:
            vetoing_index = potential_veto_index
            shortest_distance_to_next_factor_event = distance_to_next_potential_event

        return shortest_distance_to_next_factor_event, vetoing_index, None

    def choose_next_active_particle(self, positions, active_particle_index, movement_direction, veto_index):
        """
        Chooses the index and direction of motion of the next active particle in ECMC.

        Parameters
        ----------
        positions : numpy.ndarray
            A two-dimensional numpy array of size (number_of_particles, dimensionality_of_particle_space); each element
            is a float and represents the position of a single quantum particle.
        active_particle_index : int
            The index of the active particle.
        movement_direction : int
            The active-particle direction of motion.
        veto_index : int
            The particle index responsible for the event. 

        Returns
        -------
        active_particle_index: int
            The index of the next active particle.
        movement_direction : int
            The next active-particle direction of motion.
        """
        return veto_index, movement_direction

    def update_position(self, positions, displacement_distance, active_particle_index, movement_direction):
        """
        Updates the position of the active particle following an event.
        Parameters
        ----------
        positions : numpy.ndarray
            A two-dimensional numpy array of size (number_of_particles, dimensionality_of_particle_space); each element
            is a float and represents the position of a single quantum particle.
        displacement_distance : float
            The displacement distance of the active particle to the next event.
        active_particle_index : int
            The index of the active particle.
        movement_direction : int
            The active-particle direction of motion.
        """
        positions[active_particle_index] += displacement_distance * movement_direction
        positions[active_particle_index] = get_shortest_vectors_on_torus(positions[active_particle_index])

    @staticmethod
    def _get_quantum_particles_at_timeslice(active_particle_index):
        """ Returns the indices of all quantum particles at current timeslice."""
        timeslice_index = active_particle_index // number_of_quantum_particles
        quantum_particles_at_timeslice = np.zeros(number_of_quantum_particles)
        for index in range(number_of_quantum_particles):
            quantum_particle_index = number_of_quantum_particles * timeslice_index + index
            quantum_particles_at_timeslice[index] = quantum_particle_index
        return quantum_particles_at_timeslice.astype(int)

    def get_portal_candidate(self, positions, active_particle_index, veto_index, movement_direction):
        """Propose candidate via teleportation portal kernel."""
        raise SystemError(f"The get_portal_candidate method of {self.__class__.__name__} has not been written.")

    def get_swap_candidate(self, positions, active_particle_index):
        """Propose candidate configuration via a Metropolis swap kernel."""
        raise SystemError(f"The functionality (within MetropolisMediator) for Metropolis swaps has only been written "
                          f"for hard-sphere models.")
