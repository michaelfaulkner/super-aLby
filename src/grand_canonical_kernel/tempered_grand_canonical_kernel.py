"""Module for the TemperedGrandCanonicalKernel class."""
from base.exceptions import ConfigurationError
from ghost_coupling_bias.ghost_coupling_bias import GhostCouplingBias
from ghost_coupling_bias.no_ghost_coupling_bias import NoGhostCouplingBias
from model_settings import number_of_particles
from .grand_canonical_kernel import GrandCanonicalKernel
import numpy as np


class TemperedGrandCanonicalKernel(GrandCanonicalKernel):
    r"""
    Class for grand-canonical ECMC with nonreversible tempering of a single ghost particle.

    The ghost is the last row of positions. Its coupling lambda (the ghost diameter in units of sigma) lies in
    [-1 - parked_length, 1] and moves at speed v_lambda.
    The augmented target is z^N / N! * exp(- beta * U(x, y; lambda) + eta(lambda)) / V, uniform over the
    N + 1 event-chain labels and the directions. eta is given by ghost_coupling_bias.

    Kernel events (coupling moves) start after exponentially distributed distances through the state space with mean
    normalised_distance_between_coupling_moves * number_of_particles. During coupling moves the particles are frozen
    and lambda moves at unit speed for an exponentially distributed distance with mean mean_coupling_move_length:
      - flips of v_lambda at rate [v_lambda * (beta * dU_g / d lambda - g(lambda))]^+, sampled by thinning
        the sum of the neighbour rate [v_lambda * beta * dU_g / d lambda]^+ and the bias rate [- v_lambda * g(lambda)]^+
      - a hard wall at the ghost clearance (only for hard spheres)
      - insertion at lambda = 1: the ghost becomes real and a new parked ghost appears at a uniform position at
        lambda = -1 - parked_length, accepted with min(1, z V / (N + 2) * exp(eta(-1 - parked_length) - eta(1)));
      - deletion at lambda = -1 - parked_length: null if the event-chain label is on the parked ghost, else the parked
        ghost is removed and a uniformly chosen real particle becomes the ghost at lambda = 1, accepted with
        min(1, (N + 1) / (z V) * exp(eta(1) - eta(-1 - parked_length))). A rejected jump flips v_lambda.
    With compression_flow, the ghost and its window of neighbours move with lambda instead of being frozen: there is
    no hard wall, and v_lambda flips at rate [v_lambda (beta dU/dlambda + J - g(lambda))]^+ (see
    _run_compression_moves).
    """

    def __init__(self, ghost_coupling_bias: GhostCouplingBias = NoGhostCouplingBias(), log_activity: float = 0.0,
                 parked_length: float = 2.0, normalised_distance_between_coupling_moves: float = 0.05,
                 mean_coupling_move_length: float = 2.0, compression_flow: bool = False,
                 compression_window: int = None, maximum_free_length_fraction_per_step: float = 0.25,
                 proposals_per_thinning_step: float = 3.0):
        """
        The constructor of the TemperedGrandCanonicalKernel class.

        Parameters
        ----------
        ghost_coupling_bias : ghost_coupling_bias.ghost_coupling_bias.GhostCouplingBias, optional
            The bias eta(lambda); its slopes are the g values.
        log_activity : float, optional
            log z = beta * mu.
        parked_length : float, optional
            Length of the parked interval [-1 - parked_length, -1] of lambda.
        normalised_distance_between_coupling_moves : float, optional
            Mean distance through the state space between coupling moves, per particle.
        mean_coupling_move_length : float, optional
            Mean distance travelled by lambda during one set of coupling moves.
        compression_flow : bool, optional
            If True, the ghost's neighbourhood moves with lambda during coupling moves. The excess gaps of the ghost
            and its compression_window neighbours on each side are scaled together.
        compression_window : int, optional
            Number of neighbours on each side of the ghost that move during compression_flow moves (None = the whole
            ring).
        maximum_free_length_fraction_per_step : float, optional
            Largest fraction of the free length |F| a thinning step of the compression-flow reversal rate may use
            when it moves F towards 0 (between 0.0 and 1.0).  It only tunes the speed of the thinning, never the sampled distribution.
        proposals_per_thinning_step : float, optional
            Largest expected number of proposals (bound x step length) in one thinning step of the compression-flow
            reversal rate. Longer steps are halved until below it.

        Raises
        ------
        base.exceptions.ConfigurationError
            If ghost_coupling_bias is not a GhostCouplingBias, or if any distance is not greater than 0.0.
        base.exceptions.ConfigurationError
            If compression_window is negative.
        base.exceptions.ConfigurationError
            If maximum_free_length_fraction_per_step is not between 0.0 and 1.0.
        base.exceptions.ConfigurationError
            If proposals_per_thinning_step is not greater than 0.0.
        """
        super().__init__()
        if not isinstance(ghost_coupling_bias, GhostCouplingBias):
            raise ConfigurationError(f"Give a GhostCouplingBias child class as ghost_coupling_bias in "
                                     f"{self.__class__.__name__}.")
        if min(parked_length, normalised_distance_between_coupling_moves, mean_coupling_move_length) <= 0.0:
            raise ConfigurationError(f"Give values greater than 0.0 for parked_length, "
                                     f"normalised_distance_between_coupling_moves and mean_coupling_move_length in "
                                     f"{self.__class__.__name__}.")
        if compression_window is not None and compression_window < 0:
            raise ConfigurationError(f"Give a non-negative compression_window in {self.__class__.__name__}.")
        if not 0.0 < maximum_free_length_fraction_per_step < 1.0:
            raise ConfigurationError(f"Give 0.0 < maximum_free_length_fraction_per_step < 1.0 in "
                                     f"{self.__class__.__name__}.")
        self._bias = ghost_coupling_bias
        self._log_activity = log_activity
        self._parked_length = parked_length
        self._lowest_coupling = -1.0 - parked_length  # The bottom of the parked interval
        # Mean of exp dist that determines how far we move through particle space before switching to coupling space
        self._mean_distance_between_coupling_moves = normalised_distance_between_coupling_moves * number_of_particles
        # Mean of exp dist that determines how far we move through coupling space before switching to particle space
        self._mean_coupling_move_length = mean_coupling_move_length
        self._compression_flow = compression_flow
        self._compression_window = compression_window
        self._maximum_free_length_fraction_per_step = maximum_free_length_fraction_per_step
        if proposals_per_thinning_step <= 0.0:
            raise ConfigurationError(f"Give proposals_per_thinning_step > 0.0 in {self.__class__.__name__}.")
        self._proposals_per_thinning_step = proposals_per_thinning_step
        self._compression_stage = None  # Stage of the flow: None (parked), "ghost_only" (below the split) or "window"
        self._positions_coupling = None  # Lambda that the stored positions currently correspond to
        self._window_rows = None  # (left wall row, moving rows in ring order, right wall row)
        self._squeeze_constant = None  # J(lambda) = squeeze constant / free length (n c, or n sigma for hard rods)
        self._free_length = None  # Empty space in window, at the synchronised coupling
        self._free_length_slope = None  # Decrease in free length per unit lambda
        self._state_valid_from_coupling = None  # Lowest lambda at which the potential's compression state is valid
        self._state_valid_to_coupling = None  # Highest lambda at which the potential's compression state is valid
        self._activity_times_volume = None
        self._coupling_direction = 1  # Lambda space velocity
        self._last_extreme = None
        self._statistics = {key: 0 for key in [
            "coupling_moves", "insertion_attempts", "insertion_acceptances", "deletion_attempts",
            "deletion_null_proposals", "deletion_acceptances", "coupling_bias_flips", "coupling_thinning_rejections",
            "coupling_wall_flips", "upward_passages", "downward_passages", "compression_flips",
            "compression_thinning_rejections", "compression_tail_flips", "compression_tail_rejections"]}

    def initialize(self, potential, temperature):
        super().initialize(potential, temperature)
        if self._compression_flow and not hasattr(potential, "get_compression_chain"):
            raise ConfigurationError(f"compression_flow in {self.__class__.__name__} needs a GrandCanonicalPotential "
                                     f"with a compression flow.")
        potential.ghost_coupling = self._lowest_coupling + 0.5 * self._parked_length
        self._activity_times_volume = float(np.exp(self._log_activity)) * potential.get_volume()  # z*V

    def get_distance_to_next_event(self):
        return -np.log(np.random.uniform(0.0, 1.0)) * self._mean_distance_between_coupling_moves

    def handle_event(self, positions, active_particle_index, movement_direction):
        """
        Runs one set of coupling moves: the event chains are frozen while lambda travels an exponentially distributed
        distance with mean mean_coupling_move_length.
        """
        self._count("coupling_moves")
        # How far we can move through lambda space before returning to particle state space
        remaining_coupling_length = -np.log(np.random.uniform(0.0, 1.0)) * self._mean_coupling_move_length
        if self._compression_flow:
            positions, active_particle_index = self._run_compression_moves(positions, active_particle_index,
                                                                           remaining_coupling_length)
        else:
            positions, active_particle_index = self._run_static_moves(positions, active_particle_index,
                                                                      remaining_coupling_length)
        return positions, active_particle_index, movement_direction

    def _run_static_moves(self, positions, active_particle_index, remaining_coupling_length):
        """
        Coupling moves without the compression flow. lambda moves with every particle (and the ghost) frozen.
        """
        # Cache ghost profile (fixed while particles are frozen)
        self._potential.get_ghost_profile(positions)
        beta = 1.0 / self._temperature
        while True:
            coupling = self._potential.ghost_coupling
            if self._coupling_direction > 0:
                if coupling < -1.0:  # Moving through lambda < -1 is free as ghost potential is zero
                    next_stop, kind = -1.0, "reach_zero"  # The ghost starts interacting at lambda = -1
                else:
                    next_stop, kind = 1.0, "top"
                    wall = self._potential.get_ghost_wall()  # Value of lambda that ghost hits hard stop (hard spheres)
                    if wall <= next_stop:  # Do we hit a hard wall before reaching lambda = 1?
                        next_stop, kind = wall, "wall"
            else:
                if coupling > -1.0:
                    next_stop, kind = -1.0, "park"  # Stop at -1: below it the ghost no longer interacts
                else:
                    next_stop, kind = self._lowest_coupling, "bottom"
            if kind in ("reach_zero", "bottom"):  # Ghost particle not interacting
                proposal_distance = np.inf
            else:
                # Next flip proposal = the earlier of the ghost-pair event and the bias event
                proposal_distance = min(self._potential.get_next_coupling_event(coupling, self._temperature,
                                                                                self._coupling_direction),
                                        self._bias.get_next_event(coupling, self._coupling_direction))
            distance_to_next_stop = max(self._coupling_direction * (next_stop - coupling), 0.0)
            candidates = [distance_to_next_stop, remaining_coupling_length, proposal_distance]
            choice = int(np.argmin(candidates))
            distance_to_next_event = candidates[choice]
            new_coupling = next_stop if choice == 0 else coupling + self._coupling_direction * distance_to_next_event
            self._potential.ghost_coupling = new_coupling
            remaining_coupling_length -= distance_to_next_event
            if choice == 1:  # Return to particle space moves
                return positions, active_particle_index
            if choice == 0:
                if kind == "wall":
                    self._count("coupling_wall_flips")
                    self._coupling_direction = -1
                elif kind == "top":
                    positions = self._attempt_insertion(positions)
                elif kind == "bottom":  # Deletion attempt (the label stays with its particle)
                    positions, active_particle_index = self._attempt_deletion(positions, active_particle_index)
            else:
                force_rate = beta * self._potential.get_ghost_force(new_coupling)
                bias_slope = self._bias.get_slope(new_coupling, self._coupling_direction)
                rate = max(0.0, self._coupling_direction * (force_rate - bias_slope))
                rate_bound = (max(self._coupling_direction * force_rate, 0.0) +
                              max(-self._coupling_direction * bias_slope, 0.0))
                if np.random.uniform(0.0, 1.0) * rate_bound < rate:
                    self._count("coupling_bias_flips")
                    self._coupling_direction = -self._coupling_direction
                else:
                    self._count("coupling_thinning_rejections")

    def _get_compression_stage(self):
        if self._potential.ghost_coupling < -1.0 or (self._potential.ghost_coupling == -1.0 and
                                                     self._coupling_direction < 0):
            return None
        if (self._potential.ghost_coupling < self._potential.compression_split or
                (self._potential.ghost_coupling == self._potential.compression_split and self._coupling_direction < 0)):
            return "ghost_only"
        return "window"

    def _run_compression_moves(self, positions, active_particle_index, remaining_coupling_length):
        """
        Coupling moves with the compression flow.  While the ghost interacts, lambda moves together with its
        neighbourhood. Growing lambda scales the free gaps of the moving rows down, so no hard wall is ever hit, and
        shrinking lambda scales them up.  The flow changes the configuration volume at the relative rate
        J = squeeze constant / free length per unit lambda, so lambda reverses at rate
        [v_lambda (beta dU/dlambda + J - g(lambda))]^+, only where the neighbourhood is denser (growing) or more dilute
        (shrinking) than the bias expects.  The reversals are sampled by thinning, one step of lambda at a time.
        """
        potential = self._potential
        self._set_up_compression_flow(positions)
        while True:
            coupling, direction = potential.ghost_coupling, self._coupling_direction
            if self._compression_stage is None:  # Parked ghost, lambda moves freely to -1 or to -1-parked_length
                parked_interval_end = -1.0 if direction > 0 else self._lowest_coupling
                if remaining_coupling_length < abs(parked_interval_end - coupling):
                    potential.ghost_coupling = coupling + direction * remaining_coupling_length
                    return positions, active_particle_index
                remaining_coupling_length -= abs(parked_interval_end - coupling)
                potential.ghost_coupling = parked_interval_end
                if direction < 0:
                    positions, active_particle_index = self._attempt_deletion(positions, active_particle_index)
                self._set_up_compression_flow(positions)
                continue
            # Free space could have shrunk since last sync. F(lambda_new) = F(lambda_0) + F'(lambda_new-lambda_0).
            current_free_length = self._free_length - self._free_length_slope * (coupling - self._positions_coupling)
            step_length, bound = self._choose_compression_step(coupling, direction, current_free_length)
            """A step that reaches the edge of the compression state ends exactly on it (coupling + direction x
                distance can round past it), so that the edge tests below recognise it."""
            target = self._state_valid_to_coupling if direction > 0 else self._state_valid_from_coupling
            step_end_coupling = target if step_length >= abs(target - coupling) else coupling + direction * step_length
            """Race, in lambda travel: (0) the end of this phase's lambda budget, (1) the end of the step, (2) a
                reversal proposal at the rate bound and (3) a proposal of the tail factor (soft spheres only)."""
            proposal = -np.log(np.random.uniform(0.0, 1.0)) / bound if bound > 0.0 else np.inf
            tail_bound = potential.get_compression_tail_rate_bound()
            candidates = [remaining_coupling_length, step_length, proposal,
                          -np.log(np.random.uniform(0.0, 1.0)) / tail_bound if tail_bound > 0.0 else np.inf]
            choice = int(np.argmin(candidates))
            step = candidates[choice]
            potential.ghost_coupling = coupling + direction * step
            remaining_coupling_length -= step
            if choice == 0:  # Lambda budget runs out, return to particle space.
                self._move_particles_along_compression_flow(positions)
                return positions, active_particle_index
            if choice == 2:  # Thinning: reverse with probability (true rate at the proposal) / bound
                proposal_free_length = current_free_length - direction * self._free_length_slope * step
                rate = (potential.get_compression_energy_rate(potential.ghost_coupling, direction) +
                        direction * (self._squeeze_constant / proposal_free_length -
                                     self._bias.get_slope(potential.ghost_coupling, direction)))
                if np.random.uniform(0.0, 1.0) * bound < rate:
                    self._count("compression_flips")
                    self._coupling_direction = -direction
                else:
                    self._count("compression_thinning_rejections")
                continue
            if choice == 3:  # Tail factor (soft disks only)
                if potential.accept_compression_tail_event(potential.ghost_coupling, direction):
                    self._count("compression_tail_flips")
                    self._coupling_direction = -direction
                else:
                    self._count("compression_tail_rejections")
                continue
            """(1) End of the step: insert at lambda = 1; rebuild the flow at -1, the split or the state's edges."""
            potential.ghost_coupling = step_end_coupling
            if direction > 0 and step_end_coupling >= 1.0:
                self._move_particles_along_compression_flow(positions)
                number_of_rows = len(positions)
                positions = self._attempt_insertion(positions)
                if len(positions) != number_of_rows:  # Was insertion accepted?
                    self._set_up_compression_flow(positions)
            elif step_end_coupling in (-1.0, potential.compression_split, self._state_valid_from_coupling,
                                       self._state_valid_to_coupling):
                self._move_particles_along_compression_flow(positions)
                self._set_up_compression_flow(positions)

    def _choose_compression_step(self, coupling, direction, current_free_length):
        """
        Returns (step_length, bound), the next thinning step through lambda space and an upper bound of the reversal rate
        [v_lambda (beta dU/dlambda + J - g)]^+ across the step. The step ends at the edge of the potential's compression
        state at the latest, respects the potential's step cap and never takes F more than a fraction of the way to 0
        (J diverges there). It is then halved until at most proposals_per_thinning_step proposals are expected.
        """
        potential = self._potential
        target = self._state_valid_to_coupling if direction > 0 else self._state_valid_from_coupling
        step_length = min(abs(target - coupling), potential.get_compression_step_cap(coupling, direction))
        if direction * current_free_length > 0.0:
            # F moves towards 0 (growing with F > 0, or shrinking with F < 0, which soft spheres allow). Using at
            # most a given fraction of |F| per step protects against a step crossing F = 0, where J diverges.
            step_length = min(step_length, self._maximum_free_length_fraction_per_step *
                              abs(current_free_length) / self._free_length_slope)
        """The largest -v g on the longest step also bounds it on every shorter (halved) step."""
        step_end_coupling = coupling + direction * step_length
        smallest_slope, largest_slope = self._bias.get_slope_range(min(coupling, step_end_coupling),
                                                                   max(coupling, step_end_coupling))
        slope_bound = smallest_slope if direction > 0 else -largest_slope
        """Bound = energy bound on the step + J at the step end (its largest value) - v g; halve the step while the
            expected number of proposals, bound x step, is too large."""
        while True:
            step_end_free_length = current_free_length - direction * self._free_length_slope * step_length
            bound = max(potential.get_compression_energy_rate_bound(coupling, step_length, direction) +
                        direction * self._squeeze_constant / step_end_free_length - slope_bound, 0.0)
            if bound * step_length <= self._proposals_per_thinning_step or step_length < 1.0e-12:
                break
            step_length *= 0.5
        return step_length, bound

    def _set_up_compression_flow(self, positions):
        """Sets up the flow of the region lambda is in (or entering) through the current positions."""
        self._compression_stage = self._get_compression_stage()  # Identify if in compression flow stage or not
        self._positions_coupling = self._potential.ghost_coupling
        if self._compression_stage is None:  # Not in compression flow region
            return
        lowest, highest = (-1.0, self._potential.compression_split) if (
                self._compression_stage == "ghost_only") else (self._potential.compression_split, 1.0)
        if len(positions) == 1:  # No real particles, the ghost grows freely
            self._window_rows, self._squeeze_constant = None, 0.0
            self._free_length, self._free_length_slope = np.inf, 1.0
            velocities = np.array([0.0])
        else:
            window = self._compression_window if self._compression_stage == "window" else 0
            self._window_rows = self._potential.get_compression_chain(positions, window)
            (self._squeeze_constant, self._free_length, self._free_length_slope,
             velocities) = self._potential.get_compression_flow(positions, self._window_rows,
                                                                self._potential.ghost_coupling)
            if self._free_length == 0.0:
                raise RuntimeError(f"The compression flow has zero free length: reduce the compression_contact of "
                                   f"{self._potential.__class__.__name__}.")
        self._state_valid_from_coupling, self._state_valid_to_coupling = self._potential.prepare_compression(
            positions, velocities, self._potential.ghost_coupling, lowest, highest, self._temperature)

    def _move_particles_along_compression_flow(self, positions):
        """Moves the particles along the flow to the current lambda."""
        potential = self._potential
        if (self._compression_stage is not None and self._window_rows is not None and
                potential.ghost_coupling != self._positions_coupling):
            potential.apply_compression(positions, self._window_rows, self._positions_coupling,
                                        potential.ghost_coupling)
            self._free_length -= self._free_length_slope * (potential.ghost_coupling - self._positions_coupling)
        self._positions_coupling = potential.ghost_coupling

    def _attempt_insertion(self, positions):
        """Insertion attempt when lambda reaches 1 while growing."""
        self._count("insertion_attempts")
        if self._last_extreme == "bottom":
            self._count("upward_passages")
        self._last_extreme = "top"
        number_of_real_particles = len(positions) - 1
        ratio = (self._activity_times_volume / (number_of_real_particles + 2) *
                 np.exp(self._bias.get_value(self._lowest_coupling) - self._bias.get_value(1.0)))
        if np.random.uniform(0.0, 1.0) < ratio:
            self._count("insertion_acceptances")
            self._last_extreme = "bottom"
            self._potential.ghost_coupling = self._lowest_coupling  # New parked ghost at the bottom, still growing
            positions = np.vstack((positions, self._potential.get_random_position()))
            self._potential.get_ghost_profile(positions)  # Profile of the new ghost
            return positions
        self._coupling_direction = -1  # Flip velocity if insertion rejected
        return positions

    def _attempt_deletion(self, positions, active_particle_index):
        """Deletion attempt when lambda reaches -1 - parked_length while shrinking."""
        self._count("deletion_attempts")
        if self._last_extreme == "top":
            self._count("downward_passages")
        self._last_extreme = "bottom"
        number_of_real_particles = len(positions) - 1
        if active_particle_index == number_of_real_particles:  # Label on the parked ghost (always the case if N = 0)
            self._count("deletion_null_proposals")
            self._coupling_direction = 1  # Can't delete active particle so flip velocity and grow lambda
            return positions, active_particle_index
        ratio = ((number_of_real_particles + 1) / self._activity_times_volume *
                 np.exp(self._bias.get_value(1.0) - self._bias.get_value(self._lowest_coupling)))
        if np.random.uniform(0.0, 1.0) >= ratio:
            self._coupling_direction = 1
            return positions, active_particle_index
        self._count("deletion_acceptances")
        self._last_extreme = "top"
        chosen_index = np.random.randint(0, number_of_real_particles)
        last_real_index = number_of_real_particles - 1
        positions = positions[:-1]
        positions[[chosen_index, last_real_index]] = positions[[last_real_index, chosen_index]]
        if active_particle_index == chosen_index:
            active_particle_index = last_real_index
        elif active_particle_index == last_real_index:
            active_particle_index = chosen_index
        self._potential.ghost_coupling = 1.0
        self._potential.get_ghost_profile(positions)
        self._coupling_direction = -1
        return positions, active_particle_index

    def get_summary(self):
        return {"scheme": "tempered", "coupling_convention": "diameter", "log_activity": self._log_activity,
                "volume": self._potential.get_volume(),
                "parked_length": self._parked_length,
                "mean_distance_between_coupling_moves": self._mean_distance_between_coupling_moves,
                "mean_coupling_move_length": self._mean_coupling_move_length,
                "compression_flow": self._compression_flow, "compression_window": self._compression_window,
                "maximum_free_length_fraction_per_step": self._maximum_free_length_fraction_per_step,
                "proposals_per_thinning_step": self._proposals_per_thinning_step,
                "potential": self._potential.get_description(),
                "bias": self._bias.get_description(),
                "statistics": self._statistics}
