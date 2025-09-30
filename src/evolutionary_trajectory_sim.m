%% ========================================================================
% EVOLUTIONARY TRAJECTORY SIMULATION WITH GRN
% Static Potential Analysis and Dynamic 2D Race Animation
% ========================================================================

clear; clc; close all;

%% 1. CONFIGURATION
% --- Experiment Toggle ---
params.accelerate_vertical = false; % true = accelerate vertical mutation

% System and population parameters
params.n_core_genes = 4;
params.n_neutral_genes = 1;
params.total_genes = params.n_core_genes + params.n_neutral_genes;
params.n_pop = 200;
params.x0 = ones(params.total_genes, 1) * 0.1;

% Developmental parameters
params.mu = 0.1;
params.K = 1.0;

% Evolutionary parameters
params.mutation_prob = 0.05;
params.mutation_variance = 0.01;
params.selection_strength = 100.0;
params.acceleration_factor = 10;
params.accelerated_rows = [4];   % Target row 4 (vertical phenotype)

% Experiment parameters
params.n_generations = 300;
params.n_lineages = 9;
params.n_epochs = 4;
params.check_interval = 5;
params.optimum_radius_factor = 0.5;
params.vector_change_threshold = 0.25;

% Visualization parameters
params.create_gif = true;
params.gif_filename = 'EvolutionaryRace.gif';
params.vector_scale_factor = 0.3;

% Numerical integration parameters
params.max_dev_steps = 5000;
params.dev_dt = 0.1;
params.dev_tolerance = 1e-6;

%% 2. INITIALIZATION
fprintf('=== EVOLUTIONARY TRAJECTORY SIMULATION ===\n');
fprintf('Initializing STANDARD SEEDED founder GRN...\n');
if params.accelerate_vertical
    fprintf('Mutation Mode: ACCELERATED (Vertical Evolvability Increased)\n\n');
else
    fprintf('Mutation Mode: STANDARD (Uniform)\n\n');
end

% Create founder GRN with specific structure
Theta_core = zeros(params.n_core_genes);
Theta_core(1,1) = -0.65; 
Theta_core(2,2) = -0.65; 
Theta_core(3,3) = 0.7; 
Theta_core(4,4) = 0.7;
Theta_core(3,1) = 2.6;
Theta_core(4,2) = 2.6;

Theta_founder = zeros(params.total_genes);
Theta_founder(1:params.n_core_genes, 1:params.n_core_genes) = Theta_core;

%% 3. CREATE LINEAGES
fprintf('Creating %d independent lineages...\n', params.n_lineages);

% Initialize founder population
initial_population = cell(params.n_pop, 1);
for i = 1:params.n_pop
    initial_population{i} = Theta_founder + randn(params.total_genes) * 0.01;
end

% Calculate initial phenotype
initial_phenotype = get_mean_phenotype(initial_population, params);

% Setup lineages with different target directions
lineage_angles_deg = linspace(0, 360 - 360/params.n_lineages, params.n_lineages);
lineages = cell(params.n_lineages, 1);

for i = 1:params.n_lineages
    lineages{i}.id = i;
    lineages{i}.is_active = true;
    lineages{i}.population = initial_population;
    lineages{i}.phenotype_history = initial_phenotype;
    lineages{i}.epoch_count = 1;
    lineages{i}.epoch_nodes = {};
    
    % Target direction
    lineages{i}.target_direction = [cosd(lineage_angles_deg(i)); 
                                    sind(lineage_angles_deg(i))];
    lineages{i}.optimum_target = initial_phenotype + ...
        params.optimum_radius_factor * lineages{i}.target_direction;
    
    % Calculate initial sensitivity
    s_vec = calculate_on_axis_sensitivity(initial_population, ...
        lineages{i}.target_direction, params);
    lineages{i}.s_vec_start_history = {s_vec};
    lineages{i}.s_vec_current_history = containers.Map('KeyType', 'double', ...
        'ValueType', 'any');
end

%% 4. INITIAL SENSITIVITY MAP
fprintf('Generating initial sensitivity map...\n');
probe_angles = linspace(0, 2*pi, 37);
probe_angles = probe_angles(1:end-1);
[s_map_initial, origin] = characterize_full_potential(initial_population, ...
    params, probe_angles);

% Plot sensitivity map
figure('Name', 'Initial Evolutionary Potential', 'Position', [50, 450, 600, 600]);
ax1 = gca;
hold(ax1, 'on');
axis(ax1, 'equal');
grid on;
title(ax1, 'Sensitivity Map at Generation 0', 'FontSize', 14);
xlabel(ax1, 'Phenotype x_3', 'FontSize', 12);
ylabel(ax1, 'Phenotype x_4', 'FontSize', 12);

% Plot full sensitivity field
x_starts = repmat(origin(1), length(probe_angles), 1);
y_starts = repmat(origin(2), length(probe_angles), 1);
quiver(ax1, x_starts, y_starts, s_map_initial(1,:)', s_map_initial(2,:)', ...
    0.5, 'LineWidth', 1.5, 'Color', [0.5 0.5 0.5]);
scatter(ax1, origin(1), origin(2), 150, 'k', 'filled');

% Highlight lineage-specific sensitivities
race_colors = jet(params.n_lineages);
for i = 1:params.n_lineages
    s_vec = lineages{i}.s_vec_start_history{1};
    quiver(ax1, origin(1), origin(2), s_vec(1), s_vec(2), 0.5, ...
        'LineWidth', 3, 'Color', race_colors(i,:)*0.8, 'MaxHeadSize', 0.5);
end

%% 5. MAIN SIMULATION (HEADLESS PASS)
fprintf('\nRunning evolutionary simulation...\n');
tic;

for gen = 1:params.n_generations
    active_count = 0;
    
    for i = 1:params.n_lineages
        if lineages{i}.is_active
            active_count = active_count + 1;
            
            % Evolve one generation
            [final_pop, current_phenotype] = evolve_one_generation(...
                lineages{i}.population, lineages{i}.optimum_target, params);
            
            lineages{i}.population = final_pop;
            lineages{i}.phenotype_history(:, end+1) = current_phenotype;
            
            % Check for epoch change
            if mod(gen, params.check_interval) == 0
                s_vec_current = calculate_on_axis_sensitivity(final_pop, ...
                    lineages{i}.target_direction, params);
                lineages{i}.s_vec_current_history(gen) = s_vec_current;
                
                s_vec_start = lineages{i}.s_vec_start_history{end};
                vec_change_score = norm(s_vec_current - s_vec_start) / ...
                    norm(s_vec_start);
                
                if vec_change_score >= params.vector_change_threshold
                    % Record epoch change
                    lineages{i}.epoch_nodes{end+1} = struct('gen', gen, ...
                        'phenotype', current_phenotype);
                    lineages{i}.epoch_count = lineages{i}.epoch_count + 1;
                    
                    if lineages{i}.epoch_count > params.n_epochs
                        lineages{i}.is_active = false;
                    else
                        lineages{i}.s_vec_start_history{end+1} = s_vec_current;
                        lineages{i}.optimum_target = current_phenotype + ...
                            params.optimum_radius_factor * lineages{i}.target_direction;
                    end
                end
            end
        end
    end
    
    % Progress update
    if mod(gen, 50) == 0
        fprintf('Generation %d: %d active lineages\n', gen, active_count);
    end
    
    % Stop if all lineages inactive
    if active_count == 0
        break;
    end
end

max_gen = gen;
elapsed = toc;
fprintf('Simulation complete at generation %d (%.2f seconds)\n', max_gen, elapsed);

%% 6. ANIMATION REPLAY
fprintf('\nGenerating animation...\n');

% Determine axis boundaries
all_phenotypes = [];
for i = 1:params.n_lineages
    all_phenotypes = [all_phenotypes, lineages{i}.phenotype_history];
end
min_vals = min(all_phenotypes, [], 2);
max_vals = max(all_phenotypes, [], 2);
center = (min_vals + max_vals) / 2;
range = max(max_vals - min_vals) * 1.2;
ax_lims = [center(1)-range/2, center(1)+range/2, ...
           center(2)-range/2, center(2)+range/2];

% Setup figure
fig = figure('Name', 'Evolutionary Race Animation', ...
    'Position', [700, 100, 900, 900]);
ax2 = gca;
hold(ax2, 'on');
axis(ax2, 'equal');
xlim(ax2, ax_lims(1:2));
ylim(ax2, ax_lims(3:4));
grid on;
xlabel(ax2, 'Phenotype x_3', 'FontSize', 12);
ylabel(ax2, 'Phenotype x_4', 'FontSize', 12);

% Initialize plot handles
h_trajectories = gobjects(params.n_lineages, 1);
h_s_vec_start = gobjects(params.n_lineages, 1);
h_s_vec_current = gobjects(params.n_lineages, 1);

for i = 1:params.n_lineages
    h_trajectories(i) = plot(ax2, NaN, NaN, '-', 'LineWidth', 2, ...
        'Color', race_colors(i,:));
    h_s_vec_start(i) = quiver(ax2, NaN, NaN, NaN, NaN, ...
        'Color', [0 0 0.8], 'LineWidth', 2.5, 'AutoScale', 'off');
    h_s_vec_current(i) = quiver(ax2, NaN, NaN, NaN, NaN, ...
        'Color', [0.8 0 0], 'LineWidth', 2.5, 'AutoScale', 'off');
end

h_active_heads = scatter(ax2, [], [], 100, [], 'filled', ...
    'MarkerEdgeColor', 'k');
h_epoch_nodes = scatter(ax2, [], [], 150, 'w', 'd', 'LineWidth', 1.5);

% Animation loop
latest_s_vec_current = cell(size(lineages));
epoch_start_phenotypes = cell(size(lineages));
for i = 1:params.n_lineages
    epoch_start_phenotypes{i} = lineages{i}.phenotype_history(:,1);
end

for gen = 1:max_gen
    active_phenotypes = [];
    active_colors = [];
    nodes_to_draw = [];
    
    for i = 1:params.n_lineages
        history = lineages{i}.phenotype_history;
        current_gen_idx = gen + 1;
        
        % Update epoch start if changed
        for k = 1:length(lineages{i}.epoch_nodes)
            if lineages{i}.epoch_nodes{k}.gen == gen
                epoch_start_phenotypes{i} = lineages{i}.epoch_nodes{k}.phenotype;
            end
        end
        
        if current_gen_idx <= size(history, 2)
            % Update trajectory
            set(h_trajectories(i), 'XData', history(1, 1:current_gen_idx), ...
                'YData', history(2, 1:current_gen_idx));
            
            current_phenotype = history(:, current_gen_idx);
            active_phenotypes(:, end+1) = current_phenotype;
            active_colors(end+1, :) = race_colors(i,:);
            
            % Update sensitivity vectors
            epoch_gens = cellfun(@(n) n.gen, lineages{i}.epoch_nodes);
            current_epoch_idx = sum(epoch_gens < gen) + 1;
            
            start_vec = lineages{i}.s_vec_start_history{current_epoch_idx} * ...
                params.vector_scale_factor;
            set(h_s_vec_start(i), 'XData', current_phenotype(1), ...
                'YData', current_phenotype(2), 'UData', start_vec(1), ...
                'VData', start_vec(2));
            
            if isKey(lineages{i}.s_vec_current_history, gen)
                latest_s_vec_current{i} = lineages{i}.s_vec_current_history(gen);
            end
            if ~isempty(latest_s_vec_current{i})
                current_vec = latest_s_vec_current{i} * params.vector_scale_factor;
                set(h_s_vec_current(i), 'XData', current_phenotype(1), ...
                    'YData', current_phenotype(2), 'UData', current_vec(1), ...
                    'VData', current_vec(2));
            end
        else
            set(h_s_vec_start(i), 'UData', 0, 'VData', 0);
            set(h_s_vec_current(i), 'UData', 0, 'VData', 0);
        end
        
        % Collect epoch nodes
        for k = 1:length(lineages{i}.epoch_nodes)
            if lineages{i}.epoch_nodes{k}.gen <= gen
                nodes_to_draw(:, end+1) = lineages{i}.epoch_nodes{k}.phenotype;
            end
        end
    end
    
    % Update scatter plots
    if ~isempty(active_phenotypes)
        set(h_active_heads, 'XData', active_phenotypes(1,:), ...
            'YData', active_phenotypes(2,:), 'CData', active_colors);
    end
    if ~isempty(nodes_to_draw)
        set(h_epoch_nodes, 'XData', nodes_to_draw(1,:), ...
            'YData', nodes_to_draw(2,:));
    end
    
    title(ax2, sprintf('Generation: %d', gen), 'FontSize', 14);
    drawnow;
    
    % Save GIF frame
    if params.create_gif
        frame = getframe(fig);
        im = frame2im(frame);
        [A, map] = rgb2ind(im, 256);
        if gen == 1
            imwrite(A, map, params.gif_filename, 'gif', ...
                'LoopCount', inf, 'DelayTime', 1/30);
        else
            imwrite(A, map, params.gif_filename, 'gif', ...
                'WriteMode', 'append', 'DelayTime', 1/30);
        end
    end
end

% Final frame cleanup
for i = 1:params.n_lineages
    set(h_s_vec_start(i), 'UData', 0, 'VData', 0);
    set(h_s_vec_current(i), 'UData', 0, 'VData', 0);
end
title(ax2, sprintf('Final State at Generation: %d', max_gen), 'FontSize', 14);
drawnow;

if params.create_gif
    frame = getframe(fig);
    im = frame2im(frame);
    [A, map] = rgb2ind(im, 256);
    imwrite(A, map, params.gif_filename, 'gif', ...
        'WriteMode', 'append', 'DelayTime', 1);
end

fprintf('Animation complete. Saved to: %s\n', params.gif_filename);

%% 7. FINAL ANALYSIS
fprintf('\n=== FINAL RACE RESULTS ===\n');
distances = zeros(params.n_lineages, 1);

for i = 1:params.n_lineages
    trajectory = lineages{i}.phenotype_history;
    distances(i) = sum(vecnorm(diff(trajectory, 1, 2), 2, 1));
    fprintf('Lineage %d (%.0f°): Distance = %.3f, Epochs = %d\n', ...
        i, lineage_angles_deg(i), distances(i), lineages{i}.epoch_count);
end

[max_dist, winner_idx] = max(distances);
fprintf('\nWinner: Lineage %d (%.0f°) traveled %.3f units\n', ...
    winner_idx, lineage_angles_deg(winner_idx), max_dist);
fprintf('Mean distance: %.3f units\n', mean(distances));
fprintf('Mean epochs: %.2f\n', mean(cellfun(@(l) l.epoch_count, lineages)));

%% ========================================================================
% SUPPORTING FUNCTIONS
% ========================================================================

function [s_map, origin] = characterize_full_potential(population, params, angles)
    % Calculate sensitivity map in all directions
    origin = get_mean_phenotype(population, params);
    mean_theta = mean(cat(3, population{:}), 3);
    [x_steady, b_steady] = find_steady_state(mean_theta, ...
        zeros(params.total_genes, 1), params);
    A = calculate_jacobian(mean_theta, x_steady, b_steady, params);
    
    s_map = zeros(2, length(angles));
    parfor i = 1:length(angles)
        b_perturb = zeros(params.total_genes, 1);
        alpha_val1 = params.K / (params.K + b_steady(1))^2;
        alpha_val2 = params.K / (params.K + b_steady(2))^2;
        b_perturb(1) = alpha_val1 * cos(angles(i));
        b_perturb(2) = alpha_val2 * sin(angles(i));
        s_vector_full = -A \ b_perturb;
        s_map(:, i) = s_vector_full([3, 4]);
    end
end

function s_vector = calculate_on_axis_sensitivity(population, direction, params)
    % Calculate sensitivity in specific direction
    mean_theta = mean(cat(3, population{:}), 3);
    [x_steady, b_steady] = find_steady_state(mean_theta, ...
        zeros(params.total_genes, 1), params);
    A = calculate_jacobian(mean_theta, x_steady, b_steady, params);
    
    b_perturb = zeros(params.total_genes, 1);
    alpha_val1 = params.K / (params.K + b_steady(1))^2;
    alpha_val2 = params.K / (params.K + b_steady(2))^2;
    b_perturb(1) = alpha_val1 * direction(1);
    b_perturb(2) = alpha_val2 * direction(2);
    
    s_vector_full = -A \ b_perturb;
    s_vector = s_vector_full([3, 4]);
end

function [final_pop, mean_pheno] = evolve_one_generation(start_pop, ...
    optimum_target, params)
    % Single generation: selection, reproduction, mutation
    
    % Calculate fitness
    fitness = zeros(params.n_pop, 1);
    phenotypes = zeros(2, params.n_pop);
    
    parfor i = 1:params.n_pop
        phenotype_vec = find_steady_state(start_pop{i}, ...
            zeros(params.total_genes, 1), params);
        phenotypes(:, i) = phenotype_vec([3, 4]);
        fitness(i) = exp(-params.selection_strength * ...
            sum((phenotypes(:, i) - optimum_target).^2));
    end
    
    mean_pheno = mean(phenotypes, 2);
    
    % Handle invalid fitness
    fitness(isnan(fitness)) = 0;
    if any(fitness > 0)
        sel_probs = fitness / sum(fitness);
    else
        sel_probs = ones(params.n_pop, 1) / params.n_pop;
    end
    
    % Selection
    parent_indices = randsample(1:params.n_pop, params.n_pop, true, sel_probs);
    parent_mat = cat(3, start_pop{parent_indices});
    
    % Mutation
    mut_mask = rand(size(parent_mat)) < params.mutation_prob;
    
    if params.accelerate_vertical
        accel_mask = false(size(parent_mat));
        accel_mask(params.accelerated_rows, :, :) = true;
        accel_mut_prob = params.mutation_prob * params.acceleration_factor;
        accel_mut_mask = rand(size(parent_mat)) < accel_mut_prob;
        mut_mask(accel_mask) = mut_mask(accel_mask) | accel_mut_mask(accel_mask);
    end
    
    mutations = randn(sum(mut_mask(:)), 1) * params.mutation_variance;
    parent_mat(mut_mask) = parent_mat(mut_mask) + mutations;
    
    final_pop = reshape(mat2cell(parent_mat, params.total_genes, ...
        params.total_genes, ones(1, params.n_pop)), [], 1);
end

function mean_pheno = get_mean_phenotype(population, params)
    % Calculate mean phenotype of population
    phenotypes = zeros(2, numel(population));
    parfor i = 1:numel(population)
        phenotype_vec = find_steady_state(population{i}, ...
            zeros(params.total_genes, 1), params);
        phenotypes(:, i) = phenotype_vec([3, 4]);
    end
    mean_pheno = mean(phenotypes, 2);
end

function [x_final, b_final] = find_steady_state(Theta, u, params)
    % Integrate GRN to steady state
    x = params.x0;
    
    for step = 1:params.max_dev_steps
        x_old = x;
        b = Theta * x + u;
        b(b < 0) = 0;
        
        dxdt = (b ./ (params.K + b)) - (params.mu * x);
        x = x + params.dev_dt * dxdt;
        
        % Handle numerical issues
        if any(isnan(x)) || any(isinf(x))
            x = x_old;
            break;
        end
        
        % Check convergence
        if sum((x - x_old).^2) < params.dev_tolerance
            break;
        end
    end
    
    x_final = x;
    b_final = Theta * x_final + u;
    b_final(b_final < 0) = 0;
end

function A = calculate_jacobian(Theta, x_steady, b_steady, params)
    % Calculate Jacobian matrix for sensitivity analysis
    M = diag(ones(params.total_genes, 1) * params.mu);
    alpha_vec = params.K ./ (params.K + b_steady).^2;
    alpha_vec(isinf(alpha_vec) | isnan(alpha_vec)) = 0;
    Alpha_diag = diag(alpha_vec);
    A = Alpha_diag * Theta - M;
end