from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt
import imageio
import time
import logging

# Optional JIT: use numba if available, otherwise provide a no-op decorator
try:
    from numba import njit
except Exception:
    def njit(*args, **kwargs):
        def _dec(f):
            return f
        return _dec

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('evolutionary_race')

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------

@dataclass
class Params:
    # Experiment toggle
    accelerate_vertical: bool = False

    # System and population parameters
    n_core_genes: int = 4
    n_neutral_genes: int = 1
    n_pop: int = 200
    x0: np.ndarray = field(default_factory=lambda: np.ones((5, 1)) * 0.1)

    # Developmental parameters
    mu: float = 0.1
    K: float = 1.0

    # Evolutionary parameters
    mutation_prob: float = 0.05
    mutation_variance: float = 0.01
    selection_strength: float = 100.0
    acceleration_factor: float = 10
    accelerated_rows: list = field(default_factory=lambda: [3])

    # Experiment parameters
    n_generations: int = 300
    n_lineages: int = 9
    n_epochs: int = 4
    check_interval: int = 5
    optimum_radius_factor: float = 0.5
    vector_change_threshold: float = 0.25

    # Visualization parameters
    create_gif: bool = True
    gif_filename: str = 'EvolutionaryRace.gif'
    vector_scale_factor: float = 0.3

    # Numerical integration parameters
    max_dev_steps: int = 5000
    dev_dt: float = 0.1
    dev_tolerance: float = 1e-6

    @property
    def total_genes(self) -> int:
        return self.n_core_genes + self.n_neutral_genes


params = Params()
np.random.seed(0)  # reproducibility

# ----------------------------------------------------------------------------
# Core numerical routines
# ----------------------------------------------------------------------------

@njit(nogil=True)
def find_steady_state(Theta, u, mu, K, x0, max_dev_steps, dev_dt, dev_tolerance):
    """Integrate the GRN dynamics to steady state.

    This function is written to be friendly to numba `njit` but will also run
    without numba when a fallback decorator is used above.
    """
    x = x0.copy()
    for _ in range(max_dev_steps):
        x_old = x.copy()
        b = Theta @ x + u
        # enforce non-negative activation
        for i in range(b.shape[0]):
            if b[i, 0] < 0:
                b[i, 0] = 0.0

        # denom vector with a small floor to avoid division by zero
        denom = K + b
        for i in range(denom.shape[0]):
            if denom[i, 0] == 0.0:
                denom[i, 0] = 1e-9

        dxdt = (b / denom) - (mu * x)
        x = x + dev_dt * dxdt

        # numerical safety
        nan_or_inf = False
        for i in range(x.shape[0]):
            if not (x[i, 0] == x[i, 0]):
                nan_or_inf = True
                break

        if nan_or_inf:
            x = x_old
            break

        # convergence check (L2)
        sum_sq = 0.0
        for i in range(x.shape[0]):
            diff = x[i, 0] - x_old[i, 0]
            sum_sq += diff * diff
        if sum_sq < dev_tolerance:
            break

    b_final = Theta @ x + u
    for i in range(b_final.shape[0]):
        if b_final[i, 0] < 0:
            b_final[i, 0] = 0.0
    return x, b_final


def calculate_jacobian(Theta, x_steady, b_steady, p: Params):
    """Compute Jacobian A = Alpha * Theta - M at steady-state.

    Where Alpha is diagonal with entries K/(K + b)^2 and M = diag(mu)
    """
    M = np.eye(p.total_genes) * p.mu
    # safe computation of alpha vector
    denom = (p.K + b_steady).flatten()
    alpha_vec = np.zeros_like(denom)
    # avoid division by zero
    safe_mask = denom != 0
    alpha_vec[safe_mask] = p.K / (denom[safe_mask] ** 2)
    Alpha_diag = np.diag(alpha_vec)
    A = Alpha_diag @ Theta - M
    return A


def get_mean_phenotype(population, p: Params):
    """Compute mean phenotype (x3, x4) across a population.

    This calls `find_steady_state` for each individual.
    """
    phenotypes = np.zeros((2, len(population)))
    for i, individual_theta in enumerate(population):
        phenotype_vec, _ = find_steady_state(
            individual_theta, np.zeros((p.total_genes, 1)),
            p.mu, p.K, p.x0, p.max_dev_steps, p.dev_dt, p.dev_tolerance
        )
        phenotypes[:, i] = phenotype_vec[[2, 3]].flatten()
    return np.mean(phenotypes, axis=1).reshape(-1, 1)


def characterize_full_potential(population, p: Params, angles):
    """Compute the sensitivity (hedgehog) map for a population.

    Returns s_map (2 x len(angles)) and the origin phenotype.
    """
    origin = get_mean_phenotype(population, p)
    mean_theta = np.mean(np.array(population), axis=0)
    x_steady, b_steady = find_steady_state(
        mean_theta, np.zeros((p.total_genes, 1)), p.mu, p.K, p.x0, p.max_dev_steps, p.dev_dt, p.dev_tolerance
    )
    A = calculate_jacobian(mean_theta, x_steady, b_steady, p)

    s_map = np.zeros((2, len(angles)))
    # precompute alpha values for the first two genes only (we only perturb inputs 0 and 1)
    alpha_val1 = p.K / ((p.K + b_steady[0, 0]) ** 2) if (p.K + b_steady[0, 0]) != 0 else 0.0
    alpha_val2 = p.K / ((p.K + b_steady[1, 0]) ** 2) if (p.K + b_steady[1, 0]) != 0 else 0.0

    for i, angle in enumerate(angles):
        b_perturb = np.zeros((p.total_genes, 1))
        b_perturb[0, 0] = alpha_val1 * np.cos(angle)
        b_perturb[1, 0] = alpha_val2 * np.sin(angle)
        # solve A s = -b_perturb
        s_vector_full = -np.linalg.solve(A, b_perturb)
        s_map[:, i] = s_vector_full[[2, 3], 0]

    return s_map, origin


def calculate_on_axis_sensitivity(population, direction, p: Params):
    """Calculate the sensitivity vector for a specific direction (2-vector).

    Returns the 2-element sensitivity vector corresponding to genes 3 and 4.
    """
    mean_theta = np.mean(np.array(population), axis=0)
    x_steady, b_steady = find_steady_state(
        mean_theta, np.zeros((p.total_genes, 1)), p.mu, p.K, p.x0, p.max_dev_steps, p.dev_dt, p.dev_tolerance
    )
    A = calculate_jacobian(mean_theta, x_steady, b_steady, p)

    b_perturb = np.zeros((p.total_genes, 1))
    alpha_val1 = p.K / ((p.K + b_steady[0, 0]) ** 2) if (p.K + b_steady[0, 0]) != 0 else 0.0
    alpha_val2 = p.K / ((p.K + b_steady[1, 0]) ** 2) if (p.K + b_steady[1, 0]) != 0 else 0.0
    b_perturb[0, 0] = alpha_val1 * direction[0]
    b_perturb[1, 0] = alpha_val2 * direction[1]

    s_vector_full = -np.linalg.solve(A, b_perturb)
    return s_vector_full[[2, 3], 0]


def evolve_one_generation(start_pop, optimum_target, p: Params):
    """One generation: evaluate fitness, select parents, mutate, return new population and mean phenotype."""
    fitness = np.zeros(p.n_pop)
    phenotypes = np.zeros((2, p.n_pop))

    # Evaluate phenotype and fitness
    for i in range(p.n_pop):
        phenotype_vec, _ = find_steady_state(
            start_pop[i], np.zeros((p.total_genes, 1)),
            p.mu, p.K, p.x0, p.max_dev_steps, p.dev_dt, p.dev_tolerance
        )
        phenotypes[:, i] = phenotype_vec[[2, 3]].flatten()
        # squared distance to optimum
        sq_dist = np.sum((phenotypes[:, i] - optimum_target.flatten()) ** 2)
        fitness[i] = np.exp(-p.selection_strength * sq_dist)

    mean_pheno = np.mean(phenotypes, axis=1).reshape(-1, 1)

    # Robust selection: if all fitness are zero, sample uniformly via randint
    if np.any(np.isnan(fitness)):
        fitness[np.isnan(fitness)] = 0.0

    if np.sum(fitness) > 0.0:
        sel_probs = fitness / np.sum(fitness)
        parent_indices = np.random.choice(p.n_pop, size=p.n_pop, p=sel_probs)
    else:
        parent_indices = np.random.randint(0, p.n_pop, size=p.n_pop)

    parent_mat = np.array(start_pop)[parent_indices]

    # Mutation mask
    mut_mask = np.random.rand(*parent_mat.shape) < p.mutation_prob

    # Vertical acceleration: apply a higher mutation chance on certain rows
    if p.accelerate_vertical:
        accel_mut_prob = p.mutation_prob * p.acceleration_factor
        for r in p.accelerated_rows:
            # mutate those rows with higher chance across all parents and columns
            extra_mask = np.random.rand(parent_mat.shape[0], parent_mat.shape[2]) < accel_mut_prob
            mut_mask[:, r, :] = mut_mask[:, r, :] | extra_mask

    # Apply mutations (normal increments)
    num_mut = np.sum(mut_mask)
    if num_mut > 0:
        mutations = np.random.randn(num_mut) * p.mutation_variance
        parent_mat_flat = parent_mat.reshape(-1)
        mut_indices = np.flatnonzero(mut_mask.reshape(-1))
        parent_mat_flat[mut_indices] += mutations
        parent_mat = parent_mat_flat.reshape(parent_mat.shape)

    final_pop = [parent_mat[i] for i in range(p.n_pop)]
    return final_pop, mean_pheno

# ----------------------------------------------------------------------------
# Simulation setup (identical initialization to the original)
# ----------------------------------------------------------------------------

logger.info('=== EVOLUTIONARY TRAJECTORY SIMULATION (REFRACTORED) ===')
logger.info('Initializing STANDARD SEEDED founder GRN...')
logger.info('Mutation Mode: %s', 'ACCELERATED (Vertical Evolvability Increased)' if params.accelerate_vertical else 'STANDARD (Uniform)')

Theta_core = np.zeros((params.n_core_genes, params.n_core_genes))
Theta_core[0, 0] = -0.65
Theta_core[1, 1] = -0.65
Theta_core[2, 2] = 0.7
Theta_core[3, 3] = 0.7
Theta_core[2, 0] = 2.6
Theta_core[3, 1] = 2.6

Theta_founder = np.zeros((params.total_genes, params.total_genes))
Theta_founder[:params.n_core_genes, :params.n_core_genes] = Theta_core

logger.info('Creating %d independent lineages...', params.n_lineages)

initial_population = [Theta_founder + np.random.randn(params.total_genes, params.total_genes) * 0.01 for _ in range(params.n_pop)]
initial_phenotype = get_mean_phenotype(initial_population, params)

lineage_angles_deg = np.linspace(0, 360 - 360 / params.n_lineages, params.n_lineages)

lineages = []
for i in range(params.n_lineages):
    angle_rad = np.deg2rad(lineage_angles_deg[i])
    target_dir = np.array([[np.cos(angle_rad)], [np.sin(angle_rad)]])
    optimum = initial_phenotype + params.optimum_radius_factor * target_dir
    s_vec = calculate_on_axis_sensitivity(initial_population, target_dir.flatten(), params)

    lineages.append({
        'id': i,
        'is_active': True,
        'population': [ind.copy() for ind in initial_population],
        'phenotype_history': [initial_phenotype.copy()],
        'epoch_count': 1,
        'epoch_nodes': [],
        'target_direction': target_dir,
        'optimum_target': optimum,
        's_vec_start_history': [s_vec],
        's_vec_current_history': {}
    })

# ----------------------------------------------------------------------------
# Initial sensitivity map (save a PNG like the original)
# ----------------------------------------------------------------------------

logger.info('Generating initial sensitivity map...')
probe_angles = np.linspace(0, 2 * np.pi, 37)[:-1]
s_map_initial, origin = characterize_full_potential(initial_population, params, probe_angles)

fig1, ax1 = plt.subplots(figsize=(6, 6))
ax1.set_title('Sensitivity Map at Generation 0', fontsize=14)
ax1.set_xlabel('Phenotype x_3', fontsize=12)
ax1.set_ylabel('Phenotype x_4', fontsize=12)
ax1.set_aspect('equal')
ax1.grid(True)

num_vectors = s_map_initial.shape[1]
x_starts = np.full(num_vectors, origin[0])
y_starts = np.full(num_vectors, origin[1])

ax1.quiver(x_starts, y_starts, s_map_initial[0, :], s_map_initial[1, :],
           scale=1, scale_units='xy', angles='xy', width=0.005, color='gray')
ax1.scatter(origin[0], origin[1], s=150, c='k', marker='o', zorder=5)

cmap = plt.get_cmap('jet')
colors = [cmap(i) for i in np.linspace(0, 1, params.n_lineages)]

for i in range(params.n_lineages):
    s_vec = lineages[i]['s_vec_start_history'][0]
    color = np.array(colors[i][:3]) * 0.8
    ax1.quiver(origin[0], origin[1], s_vec[0], s_vec[1], scale=1,
               scale_units='xy', angles='xy', color=color, width=0.008, zorder=10)

plt.savefig('initial_potential_map_refactored.png')
plt.close(fig1)

# ----------------------------------------------------------------------------
# Main headless evolutionary simulation
# ----------------------------------------------------------------------------

logger.info('\nRunning evolutionary simulation...')
start_time = time.time()
max_gen = 0

for gen in range(params.n_generations):
    max_gen = gen + 1
    active_count = 0

    for lineage in lineages:
        if not lineage['is_active']:
            continue
        active_count += 1

        final_pop, current_phenotype = evolve_one_generation(
            lineage['population'], lineage['optimum_target'], params)

        lineage['population'] = final_pop
        lineage['phenotype_history'].append(current_phenotype.copy())

        if (gen + 1) % params.check_interval == 0:
            s_vec_current = calculate_on_axis_sensitivity(final_pop, lineage['target_direction'].flatten(), params)
            lineage['s_vec_current_history'][gen + 1] = s_vec_current

            s_vec_start = lineage['s_vec_start_history'][-1]
            norm_start = np.linalg.norm(s_vec_start)
            vec_change_score = (np.linalg.norm(s_vec_current - s_vec_start) / norm_start) if norm_start > 0 else 0.0

            if vec_change_score >= params.vector_change_threshold:
                lineage['epoch_nodes'].append({'gen': gen + 1, 'phenotype': current_phenotype.copy()})
                lineage['epoch_count'] += 1

                if lineage['epoch_count'] > params.n_epochs:
                    lineage['is_active'] = False
                else:
                    lineage['s_vec_start_history'].append(s_vec_current)
                    lineage['optimum_target'] = current_phenotype + params.optimum_radius_factor * lineage['target_direction']

    if (gen + 1) % 50 == 0:
        logger.info(f'Generation {gen + 1}: {active_count} active lineages')

    if active_count == 0:
        break

elapsed = time.time() - start_time
logger.info(f'Simulation complete at generation {max_gen} ({elapsed:.2f} seconds)')

# ----------------------------------------------------------------------------
# Animation / Replay (headless frame capture into GIF)
# ----------------------------------------------------------------------------

logger.info('\nGenerating animation...')

all_phenotypes = np.hstack([np.hstack(l['phenotype_history']) for l in lineages])
min_vals = np.min(all_phenotypes, axis=1)
max_vals = np.max(all_phenotypes, axis=1)
center = (min_vals + max_vals) / 2
range_val = np.max(max_vals - min_vals) * 1.2
ax_lims = [center[0] - range_val / 2, center[0] + range_val / 2,
           center[1] - range_val / 2, center[1] + range_val / 2]

fig2, ax2 = plt.subplots(figsize=(9, 9))
ax2.set_aspect('equal')
ax2.set_xlim(ax_lims[0], ax_lims[1])
ax2.set_ylim(ax_lims[2], ax_lims[3])
ax2.grid(True)
ax2.set_xlabel('Phenotype x_3', fontsize=12)
ax2.set_ylabel('Phenotype x_4', fontsize=12)

h_trajectories = [ax2.plot([], [], '-', linewidth=2, color=colors[i])[0] for i in range(params.n_lineages)]
h_s_vec_start = [ax2.quiver([0], [0], [0], [0], color=[0, 0, 0.8], scale=1, scale_units='xy', angles='xy') for _ in range(params.n_lineages)]
h_s_vec_current = [ax2.quiver([0], [0], [0], [0], color=[0.8, 0, 0], scale=1, scale_units='xy', angles='xy') for _ in range(params.n_lineages)]
h_active_heads = ax2.scatter([], [], s=100, edgecolors='k', zorder=10)
h_epoch_nodes = ax2.scatter([], [], s=150, facecolors='w', edgecolors='k', marker='d', linewidths=1.5, zorder=5)
title_obj = ax2.set_title('', fontsize=14)

gif_writer = imageio.get_writer(params.gif_filename, fps=30) if params.create_gif else None

latest_s_vec_current = [None] * params.n_lineages
epoch_start_phenotypes = [l['phenotype_history'][0] for l in lineages]

for gen in range(1, max_gen + 1):
    active_phenotypes_list = []
    active_colors_list = []
    nodes_to_draw_list = []

    for i, lineage in enumerate(lineages):
        history = np.hstack(lineage['phenotype_history'])

        # update epoch start phenotypes if an epoch node occurred exactly at this generation
        for node in lineage['epoch_nodes']:
            if node['gen'] == gen:
                epoch_start_phenotypes[i] = node['phenotype']

        if gen < history.shape[1]:
            h_trajectories[i].set_data(history[0, :gen+1], history[1, :gen+1])
            current_phenotype = history[:, gen]
            active_phenotypes_list.append(current_phenotype)
            active_colors_list.append(colors[i])

            epoch_gens = [node['gen'] for node in lineage['epoch_nodes']]
            current_epoch_idx = sum(1 for eg in epoch_gens if eg < gen)

            start_vec = lineage['s_vec_start_history'][current_epoch_idx] * params.vector_scale_factor
            h_s_vec_start[i].set_offsets(current_phenotype)
            h_s_vec_start[i].set_UVC(start_vec[0], start_vec[1])

            if gen in lineage['s_vec_current_history']:
                latest_s_vec_current[i] = lineage['s_vec_current_history'][gen]
            if latest_s_vec_current[i] is not None:
                current_vec = latest_s_vec_current[i] * params.vector_scale_factor
                h_s_vec_current[i].set_offsets(current_phenotype)
                h_s_vec_current[i].set_UVC(current_vec[0], current_vec[1])
        else:
            h_s_vec_start[i].set_UVC(0, 0)
            h_s_vec_current[i].set_UVC(0, 0)

        for node in lineage['epoch_nodes']:
            if node['gen'] <= gen:
                nodes_to_draw_list.append(node['phenotype'])

    if active_phenotypes_list:
        active_phenotypes = np.array(active_phenotypes_list).T
        h_active_heads.set_offsets(active_phenotypes.T)
        h_active_heads.set_facecolors(active_colors_list)

    if nodes_to_draw_list:
        nodes_to_draw = np.hstack(nodes_to_draw_list)
        h_epoch_nodes.set_offsets(nodes_to_draw.T)

    title_obj.set_text(f'Generation: {gen}')

    # write a frame to gif if requested
    if gif_writer:
        fig2.canvas.draw()
        buf = fig2.canvas.buffer_rgba()
        frame = np.frombuffer(buf, dtype='uint8').reshape(fig2.canvas.get_width_height()[::-1] + (4,))
        gif_writer.append_data(frame[:, :, :3])

# final frame cleanup
for i in range(params.n_lineages):
    h_s_vec_start[i].set_UVC(0, 0)
    h_s_vec_current[i].set_UVC(0, 0)

title_obj.set_text(f'Final State at Generation: {max_gen}')
if gif_writer:
    fig2.canvas.draw()
    buf = fig2.canvas.buffer_rgba()
    frame = np.frombuffer(buf, dtype='uint8').reshape(fig2.canvas.get_width_height()[::-1] + (4,))
    gif_writer.append_data(frame[:, :, :3])
    gif_writer.close()

plt.show()
logger.info('Animation complete. Saved to: %s', params.gif_filename)

# ----------------------------------------------------------------------------
# Final analysis and results summary
# ----------------------------------------------------------------------------

logger.info('\n=== FINAL RACE RESULTS ===')
distances = np.zeros(params.n_lineages)
for i, lineage in enumerate(lineages):
    trajectory = np.hstack(lineage['phenotype_history'])
    distances[i] = np.sum(np.linalg.norm(np.diff(trajectory, axis=1), axis=0))
    logger.info("Lineage %d (%.0f°): Distance = %.3f, Epochs = %d", i+1, lineage_angles_deg[i], distances[i], lineage['epoch_count'])

winner_idx = int(np.argmax(distances))
max_dist = distances[winner_idx]
logger.info('\nWinner: Lineage %d (%.0f°) traveled %.3f units', winner_idx+1, lineage_angles_deg[winner_idx], max_dist)
logger.info('Mean distance: %.3f units', np.mean(distances))
logger.info('Mean epochs: %.2f', np.mean([l['epoch_count'] for l in lineages]))
