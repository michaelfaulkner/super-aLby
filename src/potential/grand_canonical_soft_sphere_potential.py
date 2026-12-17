"""Module for the GrandCanonicalSoftSpherePotential class."""
from base.exceptions import ConfigurationError
from .grand_canonical_potential import GrandCanonicalPotential
from model_settings import range_of_initial_particle_positions, size_of_particle_space
import numpy as np


class GrandCanonicalSoftSpherePotential(GrandCanonicalPotential):
    r"""
    Class for soft disks on a ring, U(r) = epsilon * (sigma / r) ** power, for use with EventChainMediator or
    MetropolisMediator and a grand-canonical kernel.

    A ghost-real pair at coupling lambda > -1 has sigma -> s * sigma with the ghost scale s = (1 + lambda) / 2, i.e.
    U_g(r, lambda) = s ** power * U(r).  Hence, at fixed positions, the ghost energy is U_g(lambda) = s ** power * A
    with A = sum_j u(r_gj) (the energy of a full particle at the ghost position), and
    dU_g / d lambda = (power / 2) * s ** (power - 1) * A.
    """

    def __init__(self, epsilon: float = 1.0, sigma: float = 1.0, power: float = 12.0,
                 compression_contact: float = 0.5, compression_split: float = -1.0):
        """
        The constructor of the GrandCanonicalSoftSpherePotential class.

        Parameters
        ----------
        epsilon : float, optional
            The energy scale of the potential.
        sigma : float, optional
            The length scale of the potential.
        power : float, optional
            The steepness of the potential.
        compression_contact : float, optional
            Reference contact distance c of the compression flow of TemperedGrandCanonicalKernel (excess gaps are the
            spacings minus c, or minus (1 + lambda) c / 2 next to the ghost). It must stay below the typical spacing.
        compression_split : float, optional
            Coupling below which only the ghost moves in the compression flow, between its two neighbours (as for hard
            spheres at 0.0); -1.0 = one region, the whole window moves from lambda = -1.  With 0.0 the ghost's two
            neighbours are not pulled together while the ghost is smaller than a point.

        Raises
        ------
        base.exceptions.ConfigurationError
            If epsilon < 0, sigma <= 0 or power <= 1.
        base.exceptions.ConfigurationError
            If compression_contact <= 0.
        base.exceptions.ConfigurationError
            If compression_split is not in [-1, 1).
        """
        super().__init__(prefactor=1.0)
        if epsilon < 0.0 or sigma <= 0.0 or power <= 1.0:
            raise ConfigurationError(f"Give epsilon >= 0, sigma > 0 and power > 1 in {self.__class__.__name__}.")
        if compression_contact <= 0.0:
            raise ConfigurationError(f"Give compression_contact > 0 in {self.__class__.__name__}.")
        if not -1.0 <= compression_split < 1.0:
            raise ConfigurationError(f"Give -1 <= compression_split < 1 in {self.__class__.__name__}.")
        self.compression_split = compression_split
        self._epsilon = epsilon
        self._sigma = sigma
        self._power = power
        self._compression_contact = compression_contact
        self._far_bound_tolerance = 1.0e-4  # Far bound at most this fraction of the neighbour bound (sets K)
        self._compression_state = None

    def get_initial_positions(self):
        """
        Returns the initial positions: an evenly spaced ring of the real particles and the ghost (no overlaps, so the
        compression flow does not start from overlapping pairs), or the file range_of_initial_particle_positions.

        Returns
        -------
        numpy.ndarray
            Array of shape (number_of_rows, 1).
        """
        if isinstance(range_of_initial_particle_positions, str):
            return super().get_initial_positions()
        number_of_rows = self._initial_number_of_real_particles + (1 if self.has_ghost() else 0)
        positions = ((np.arange(number_of_rows) + 0.5) * size_of_particle_space[0] / number_of_rows)[:, None]
        self._check_initial_positions(positions)
        return positions

    def _get_pair_energies(self, distances, scales):
        return self._epsilon * (scales * self._sigma / distances) ** self._power

    def _get_next_event_from_separations(self, separations, scales, temperature):
        """
        Returns the distance to the next factor event and the vetoing particle.
        """
        if self._epsilon == 0.0:  # Ideal gas reference
            return size_of_particle_space[0], None
        half_length = 0.5 * size_of_particle_space[0]
        ahead = separations > 0.0
        abs_separations = np.asarray(np.where(ahead, separations, half_length))
        free_distances = np.asarray(np.where(ahead, 0.0, half_length + separations))
        alpha = (-np.log(np.random.uniform(0.0, 1.0, len(separations))) * temperature /
                 (self._epsilon * (scales * self._sigma) ** self._power) + 1 / abs_separations ** self._power)
        distances = free_distances + abs_separations - alpha ** (-1 / self._power)
        vetoing_index = int(np.argmin(distances))
        return max(float(distances[vetoing_index]), 0.0), vetoing_index

    def get_ghost_profile(self, positions):
        """Returns sum over real particles the energy the ghost would have at lambda=1."""
        distances = self._get_ghost_distances(positions)
        # Set all scales to 1 including ghost particle as lambda=1.
        self._ghost_profile = float(np.sum(self._get_pair_energies(distances, np.ones(len(distances)))))
        return self._ghost_profile

    def get_ghost_energy(self, coupling, profile):
        coupling = np.asarray(coupling, dtype=float)
        return np.where(coupling > -1.0, self.get_ghost_scale(coupling) ** self._power * profile, 0.0)

    def get_ghost_force(self, coupling):
        return 0.5 * self._power * self.get_ghost_scale(coupling) ** (self._power - 1.0) * self._ghost_profile

    def get_next_coupling_event(self, coupling, temperature, direction):
        if direction < 0 or self._ghost_profile <= 0.0:  
            return np.inf
        target = (self.get_ghost_scale(coupling) ** self._power -
                  np.log(np.random.uniform(0.0, 1.0)) * temperature / self._ghost_profile)
        return 2.0 * target ** (1.0 / self._power) - 1.0 - coupling

    def get_ghost_wall(self):
        return np.inf  # No hard walls for soft sphere potential

    def get_compression_contact(self):
        return self._compression_contact

    def prepare_compression(self, positions, velocities, coupling, lowest, highest, temperature):
        """
        Stores the compression state at coupling and returns the interval of lambda in which it is valid.

        Along the flow every row moves on a straight line, x(lambda) = x + velocities (lambda - coupling), so every pair
        distance and every ring spacing is linear in lambda.  The pairs whose energy changes (at least one moving row)
        are split by their place in ring order:
          - near pairs, at most K places apart: stored with their forward distance and d r / d lambda, and treated
            exactly (get_compression_energy_rate and its bound);
          - far pairs, more than K places apart: sampled by thinning with one pair per proposal
            (accept_compression_tail_event) against a bound that only depends on the ring distance k
            (_get_far_pair_bounds): such a pair is at least as far apart as the sum of the k smallest ring spacings.
        K is the smallest ring distance for which the far bound on the interval is below far_bound_tolerance times the
        bound of the neighbour pairs at coupling, so the far pairs rarely propose a reversal (a wide interval in which
        spacings shrink a lot gives a larger K instead of a loose far bound).  The interval starts as [lowest, highest]
        and is halved around coupling until every ring spacing stays open in it.  Cost O(N log N + N K).
        """
        self._compression_state = None
        if self._epsilon == 0.0 or len(positions) < 2:
            return lowest, highest
        length = size_of_particle_space[0]
        coordinates = positions[:, 0].copy()
        number_of_rows = len(positions)
        ghost_index = number_of_rows - 1
        """Ring order starting at the ghost (rows never pass each other while lambda > -1); rank = place in it."""
        order = np.argsort(np.mod(coordinates - coordinates[ghost_index], length))
        rank = np.empty(number_of_rows, dtype=int)
        rank[order] = np.arange(number_of_rows)
        moving = velocities != 0.0
        moving[ghost_index] = True
        """Ring spacings: from each row to the next one in ring order (spacing m ends at row order[m + 1])."""
        next_rows = np.roll(order, -1)
        spacings = np.mod(coordinates[next_rows] - coordinates[order], length)
        spacing_slopes = velocities[next_rows] - velocities[order]
        neighbour_pairs = moving[order] | moving[next_rows]
        neighbour_is_ghost = (order == ghost_index) | (next_rows == ghost_index)
        real_moving_rows = np.nonzero(moving[:ghost_index])[0]
        prefactor = self._power * self._epsilon * self._sigma ** self._power / temperature  # kappa beta eps sigma^kappa
        """Halve the interval around coupling until every spacing stays open in it (checked at its ends, as the
            spacings are linear)."""
        half_width = max(coupling - lowest, highest - coupling)
        while True:
            """Exactly lowest / highest while the interval reaches them (coupling - (coupling - lowest) may round)."""
            low = lowest if half_width >= coupling - lowest else coupling - half_width
            high = highest if half_width >= highest - coupling else coupling + half_width
            smallest_spacings = np.minimum(spacings + spacing_slopes * (low - coupling),
                                           spacings + spacing_slopes * (high - coupling))
            if np.min(smallest_spacings) > 0.0:
                break
            half_width *= 0.5
            if half_width < 2.0e-6:
                raise RuntimeError(f"The compression flow of {self.__class__.__name__} found no valid interval.")
        largest_ghost_scale = min(max(float(self.get_ghost_scale(high)), 0.0), 1.0)
        """The yardstick for K: the size of the neighbour pairs' rate at coupling (their rate is bounded per step
            later).  If it is 0 (e.g. a point-like ghost moving alone), every pair with a moving row is near."""
        neighbour_bound = self._get_neighbour_bound(spacings, spacing_slopes, neighbour_pairs, neighbour_is_ghost,
                                                    min(max(float(self.get_ghost_scale(coupling)), 0.0), 1.0),
                                                    prefactor)
        """Bounds of one pair at every ring distance k >= 2 on the interval."""
        ring_distances, real_bounds, ghost_bounds = self._get_far_pair_bounds(
            smallest_spacings, spacing_slopes, velocities, largest_ghost_scale, prefactor)
        """Each far pair is proposed from slots (a moving row, a side): 2 per real moving row and 2 for the ghost at
            every ring distance k, each with its pair's bound.  leftover[i] = bound of all pairs more than
            ring_distances[i] - 1 places apart; K = smallest ring distance whose leftover is small enough."""
        weights = 2.0 * len(real_moving_rows) * real_bounds + 2.0 * ghost_bounds
        leftover = np.append(np.cumsum(weights[::-1])[::-1], 0.0)
        small = np.nonzero(leftover <= self._far_bound_tolerance * neighbour_bound)[0]
        pair_range = int(small[0]) + 1
        pair_range = max(1, min(pair_range, number_of_rows // 2))
        far = ring_distances > pair_range
        far_ring_distances, far_real_bounds, far_ghost_bounds = ring_distances[far], real_bounds[far], ghost_bounds[far]
        far_weights = np.concatenate([2.0 * len(real_moving_rows) * far_real_bounds, 2.0 * far_ghost_bounds])
        """Near pairs: up to pair_range places apart, with a moving row."""
        first, second = self._get_near_pairs(order, moving, pair_range)
        distances = np.mod(coordinates[second] - coordinates[first], length)  # Forward distance, folded when used
        distance_slopes = velocities[second] - velocities[first]
        self._compression_state = {"reference_coupling": coupling, "reference_positions": coordinates,
                                   "position_slopes": velocities.copy(), "near_pair_distances": distances,
                                   "near_pair_distance_slopes": distance_slopes,
                                   "near_pair_is_ghost": (first == ghost_index) | (second == ghost_index),
                                   "pair_range": pair_range, "ring_order": order, "ring_rank": rank,
                                   "row_is_moving": moving, "real_moving_rows": real_moving_rows,
                                   "far_ring_distances": far_ring_distances, "far_real_pair_bounds": far_real_bounds,
                                   "far_ghost_pair_bounds": far_ghost_bounds,
                                   "far_cumulative_weights": np.cumsum(far_weights),
                                   "total_far_bound": float(np.sum(far_weights)), "kappa_beta_prefactor": prefactor}
        return low, high

    def _get_neighbour_bound(self, spacings, spacing_slopes, neighbour_pairs, neighbour_is_ghost, ghost_scale,
                             prefactor):
        """
        Returns the sum over neighbour pairs with a moving row of prefactor (s^power |d r / d lambda| / r^(power + 1) +
        s^(power - 1) / (2 r^power) [ghost pair]) at the given spacings r, with s = ghost_scale for ghost pairs and 1
        otherwise: the size of the neighbour pairs' beta |d U / d lambda| at those spacings.
        """
        scales = np.where(neighbour_is_ghost, ghost_scale, 1.0)
        bounds = scales ** self._power * np.abs(spacing_slopes) / spacings ** (self._power + 1.0) + np.where(
            neighbour_is_ghost, 0.5 * ghost_scale ** (self._power - 1.0) / spacings ** self._power, 0.0)
        return prefactor * float(np.sum(bounds[neighbour_pairs]))

    @staticmethod
    def _get_near_pairs(order, moving, pair_range):
        """
        Returns the rows (first, second) of every near pair: second is 1 to pair_range places after first in ring order,
        and at least one of the two moves.
        """
        number_of_rows = len(order)
        offsets = np.arange(1, pair_range + 1)
        first = np.repeat(order, pair_range)
        second = order[(np.arange(number_of_rows)[:, None] + offsets[None, :]).ravel() % number_of_rows]
        keep = moving[first] | moving[second]
        """With an even number of rows, the pairs half the ring apart are listed from both ends: keep one."""
        if 2 * pair_range == number_of_rows:
            keep &= (np.tile(offsets, number_of_rows) < pair_range) | (np.repeat(np.arange(number_of_rows), pair_range)
                                                                       < pair_range)
        return first[keep], second[keep]

    def _get_far_pair_bounds(self, smallest_spacings, spacing_slopes, velocities, largest_ghost_scale, prefactor):
        """
        Returns (ring_distances, real_bounds, ghost_bounds): bounds of beta |d u / d lambda| of one real pair and of one
        ghost pair k = 2, 3, ... places apart in ring order, valid on the whole interval of prepare_compression.

        A pair k places apart spans k consecutive ring spacings one way and the rest the other way (k <= half the
        rows), so its distance r is at least S_k, the sum of the k smallest spacings, and its distance changes at most
        at V_k, the sum of the k largest |spacing slopes| (or twice the largest row speed).  Then
          - real pair: beta |d u / d lambda| = prefactor |d r / d lambda| / r^(power + 1)
            <= prefactor V_k / S_k^(power + 1);
          - ghost pair: beta |d u / d lambda| <= prefactor (s^(power - 1) s' / r^power + s^power |d r / d lambda| /
            r^(power + 1)) with s' = 1/2 and s at most the ghost scale at the top of the interval.
        """
        number_of_rows = len(smallest_spacings)
        ring_distances = np.arange(2, number_of_rows // 2 + 1)
        shortest_stretches = np.cumsum(np.sort(smallest_spacings))[ring_distances - 1]  # S_k
        fastest_stretches = np.minimum(np.cumsum(np.sort(np.abs(spacing_slopes))[::-1])[ring_distances - 1],
                                       2.0 * float(np.max(np.abs(velocities))))  # V_k
        real_bounds = prefactor * fastest_stretches / shortest_stretches ** (self._power + 1.0)
        scale = largest_ghost_scale
        ghost_bounds = prefactor * (0.5 * scale ** (self._power - 1.0) / shortest_stretches ** self._power +
                                    scale ** self._power * fastest_stretches /
                                    shortest_stretches ** (self._power + 1.0))
        return ring_distances, real_bounds, ghost_bounds

    def _get_near_pair_distances_and_slopes(self, coupling):
        """Returns the near-pair distances at coupling, d distance / d lambda and the ghost-pair mask."""
        state = self._compression_state
        slopes = state["near_pair_distance_slopes"]
        forward = state["near_pair_distances"] + slopes * (coupling - state["reference_coupling"])
        folded = forward > 0.5 * size_of_particle_space[0]  # More than halfway around the ring reverses direction
        return (np.where(folded, size_of_particle_space[0] - forward, forward),
                np.where(folded, -slopes, slopes), state["near_pair_is_ghost"])

    def get_compression_energy_rate(self, coupling, direction):
        """
        beta d U_near / d t: real pairs -power u (d r / dt) / r, ghost pairs power u (v_lambda / (2 s) - (d r / dt) /
        r) with u = epsilon (s sigma / r) ** power and the ghost scale s = (1 + lambda) / 2.
        """
        if self._compression_state is None:
            return 0.0
        distances, distance_slopes, ghost_pairs = self._get_near_pair_distances_and_slopes(coupling)
        if coupling <= -1.0:  # The ghost does not interact
            real = ~ghost_pairs
            distances, distance_slopes, ghost_pairs = distances[real], distance_slopes[real], ghost_pairs[real]
        scales = np.where(ghost_pairs, self.get_ghost_scale(coupling), 1.0)
        energies = (scales * self._sigma / distances) ** self._power
        """(1 / power) d ln u / d lambda of every pair: the ghost scale grows, the distance changes."""
        log_energy_slopes = (np.where(ghost_pairs, 1.0 / max(1.0 + coupling, 1.0e-300), 0.0) -
                             distance_slopes / distances)
        prefactor = self._compression_state["kappa_beta_prefactor"]
        return direction * prefactor * float(np.sum(energies * log_energy_slopes)) / self._sigma ** self._power

    def get_compression_energy_rate_bound(self, coupling, step, direction):
        """
        Upper bound of get_compression_energy_rate while lambda travels a further distance step from coupling (the step
        respects get_compression_step_cap and stays inside the interval of prepare_compression).  With t the lambda
        travel, r and the ghost scale s = (1 + lambda) / 2 are linear in t.
          - Real pair: d u / dt = -power epsilon sigma^power (d r / dt) / r^(power + 1), largest at the end of the step.
          - Ghost pair: see _get_ghost_pair_rate_bounds.
          - A pair whose forward distance passes L / 2 in the step (its minimum image flips; it is then far apart) gets
            a cruder bound from its smallest distance.
        """
        if self._compression_state is None:
            return 0.0
        half_length = 0.5 * size_of_particle_space[0]
        start, distance_slopes, ghost_pairs = self._get_near_pair_distances_and_slopes(coupling)
        distance_rates = direction * distance_slopes  # How much each pair distance changed per unit of coupling travel
        """Distances at the end of the step, folded back if they pass L / 2."""
        unfolded_end = start + distance_rates * step
        crossing = unfolded_end > half_length
        end = np.where(crossing, 2.0 * half_length - unfolded_end, unfolded_end)
        smallest = np.minimum(start, end)
        scale = float(self.get_ghost_scale(coupling))
        end_scale = float(self.get_ghost_scale(coupling + direction * step))
        bounds = np.where(crossing, np.abs(distance_rates) / smallest ** (self._power + 1.0),
                          -distance_rates / end ** (self._power + 1.0))
        bounds = np.where(ghost_pairs, 0.0, bounds)
        if np.any(ghost_pairs) and max(scale, end_scale) > 0.0:
            bounds[ghost_pairs] = self._get_ghost_pair_rate_bounds(
                start[ghost_pairs], end[ghost_pairs], smallest[ghost_pairs], crossing[ghost_pairs],
                distance_rates[ghost_pairs], scale, end_scale, step, direction)
        return self._compression_state["kappa_beta_prefactor"] * float(np.sum(bounds))

    def _get_ghost_pair_rate_bounds(self, start, end, smallest, crossing, distance_rates, scale, end_scale, step,
                                    direction):
        """
        Upper bounds of the ghost pairs' d u / dt over a step, in units of power epsilon sigma^power.  Both s and r are
        linear in t, so d u / dt = power epsilon sigma^power C f(t), with C = (d s / dt) r - s (d r / dt) constant and
        f = s^(power - 1) / r^(power + 1).  f' changes sign at most once, at t* = ((power - 1) (d s / dt) r -
        (power + 1) s (d r / dt)) / (2 (d s / dt) (d r / dt)), so f is extreme at t = 0, the end of the step or t*:
        the bound is C times the largest of these (or the smallest, if C < 0).  Pairs crossing L / 2 get a cruder bound.
        """
        scale_rate = 0.5 * direction  # d s / dt
        high = max(scale, end_scale)
        start_value = scale ** (self._power - 1.0) / start ** (self._power + 1.0)
        end_value = end_scale ** (self._power - 1.0) / end ** (self._power + 1.0)
        """The turning point t* of f, used only if it lies inside the step."""
        products = scale_rate * distance_rates
        with np.errstate(divide="ignore", invalid="ignore"):
            critical = (((self._power - 1.0) * scale_rate * start - (self._power + 1.0) * scale * distance_rates) /
                        (2.0 * products))
        inside = (products != 0.0) & (critical > 0.0) & (critical < step)
        critical = np.where(inside, critical, 0.0)
        critical_value = ((scale + scale_rate * critical) ** (self._power - 1.0) /
                          (start + distance_rates * critical) ** (self._power + 1.0))
        largest = np.maximum(np.maximum(start_value, end_value), np.where(inside, critical_value, 0.0))
        smallest_value = np.minimum(np.minimum(start_value, end_value), np.where(inside, critical_value, np.inf))
        constants = scale_rate * start - scale * distance_rates  # C
        exact = constants * np.where(constants >= 0.0, largest, smallest_value)
        modulus = ((0.25 * size_of_particle_space[0] + high * np.abs(distance_rates)) * high ** (self._power - 1.0) /
                   smallest ** (self._power + 1.0))
        return np.where(crossing, modulus, exact)

    def get_compression_step_cap(self, coupling, direction):
        """Longest step in which no pair closes by more than half its distance or moves by more than L / 4."""
        if self._compression_state is None or len(self._compression_state["near_pair_distance_slopes"]) == 0:
            return np.inf
        distances, distance_slopes, _ = self._get_near_pair_distances_and_slopes(coupling)
        fastest = float(np.max(np.abs(distance_slopes)))
        if fastest == 0.0:  # No near pair moves (e.g. the ghost exactly midway between its neighbours)
            return np.inf
        cap = 0.25 * size_of_particle_space[0] / fastest
        closing = direction * distance_slopes < 0.0
        if np.any(closing):
            cap = min(cap, float(np.min(0.5 * distances[closing] / np.abs(distance_slopes[closing]))))
        return cap

    def get_compression_tail_rate_bound(self):
        return 0.0 if self._compression_state is None else self._compression_state["total_far_bound"]

    def accept_compression_tail_event(self, coupling, direction):
        """
        Thinning of a far-pair proposal.  A slot (a moving row, a side) and a ring distance k are drawn in proportion to
        their bounds (_get_far_pair_bounds); the pair is the moving row and the row k places to that side.  A pair is
        reached from several slots (from both rows if both move, from both sides if k is half the rows), so lambda
        reverses with probability [beta d u / dt]^+ / (bound x number of slots of the pair).  Real slots that reach the
        ghost are rejected: ghost pairs come from the ghost's own slots.
        """
        state = self._compression_state
        cumulative_weights = state["far_cumulative_weights"]
        choice = min(int(np.searchsorted(cumulative_weights, np.random.uniform(0.0, cumulative_weights[-1]),
                                         side="right")), len(cumulative_weights) - 1)
        ring_distances = state["far_ring_distances"]
        ghost_pair = choice >= len(ring_distances)
        ring_distance = int(ring_distances[choice % len(ring_distances)])
        order = state["ring_order"]
        number_of_rows = len(order)
        ghost_index = number_of_rows - 1
        side = 1 if np.random.uniform(0.0, 1.0) < 0.5 else -1
        if ghost_pair:
            if coupling <= -1.0:  # The ghost does not interact
                return False
            first = ghost_index
            pair_bound = state["far_ghost_pair_bounds"][choice - len(ring_distances)]
        else:
            first = int(state["real_moving_rows"][np.random.randint(len(state["real_moving_rows"]))])
            pair_bound = state["far_real_pair_bounds"][choice]
        second = int(order[(state["ring_rank"][first] + side * ring_distance) % number_of_rows])
        if not ghost_pair and second == ghost_index:
            return False
        number_of_slots = ((2 if 2 * ring_distance == number_of_rows else 1) *
                           (2 if not ghost_pair and state["row_is_moving"][second] else 1))
        """This pair's distance and its rate of change at the current lambda, then its reversal rate."""
        offset = coupling - state["reference_coupling"]
        positions = state["reference_positions"][[first, second]] + state["position_slopes"][[first, second]] * offset
        difference = float(self._get_minimum_image(positions[1] - positions[0]))
        distance = abs(difference)
        distance_rate = np.sign(difference) * (state["position_slopes"][second] - state["position_slopes"][first])
        scale = float(self.get_ghost_scale(coupling)) if ghost_pair else 1.0
        relative_rate = (1.0 / (1.0 + coupling) if ghost_pair else 0.0) - distance_rate / distance
        rate = direction * state["kappa_beta_prefactor"] * (scale / distance) ** self._power * relative_rate
        return np.random.uniform(0.0, 1.0) * number_of_slots * pair_bound < rate

    def get_description(self):
        return {"type": "soft_sphere", "epsilon": self._epsilon, "sigma": self._sigma, "power": self._power,
                "box": [float(size_of_particle_space[0])]}
