# Evolutionary Trajectory Simulation with Gene Regulatory Networks

A computational framework for exploring how developmental bias shapes evolutionary trajectories through mechanistic modeling of Gene Regulatory Networks (GRNs).

![Animation Example](results/sample_animation.gif)

## 🎯 Overview

This project implements a mechanistic evolutionary model that demonstrates how differences in developmental bias affect the speed and direction of adaptive evolution. Using a Gene Regulatory Network as the underlying developmental system, the simulation tracks multiple independent lineages evolving toward different directional targets.

### Key Features

- **Mechanistic GRN Model**: Implements Michaelis-Menten dynamics for gene regulation
- **Sensitivity Analysis**: Calculates developmental potential in all phenotypic directions
- **Multi-Lineage Evolution**: Simulates 9 independent evolutionary trajectories simultaneously
- **Adaptive Epochs**: Automatically detects when developmental bias changes significantly
- **Targeted Mutagenesis**: Optional acceleration of mutation rates on specific genes
- **Rich Visualization**: Generates sensitivity maps and animated trajectory plots
- **GIF Export**: Automatically creates shareable animations

## 📊 Visual Outputs

### 1. Initial Sensitivity Map
Shows the developmental potential landscape - how responsive the system is to mutations in different phenotypic directions.

### 2. Evolutionary Trajectories
Animated view showing:
- **Blue arrows**: Predicted sensitivity (developmental bias)
- **Red arrows**: Current realized evolution
- **White diamonds**: Forecast horizons (epoch boundaries)
- **Colored trails**: Evolutionary paths of each lineage

## 🚀 Quick Start

### Requirements

- MATLAB R2019b or later
- Parallel Computing Toolbox (optional, for faster computation)

### Basic Usage

```matlab
% Clone and run the main script
evolutionary_trajectory_sim

% The script will generate:
% 1. A sensitivity map figure
% 2. An animated trajectory plot
% 3. A GIF file (EvolutionaryRace.gif)
```

### Running Different Experiments

**Standard Evolution** (balanced developmental bias):
```matlab
params.accelerate_vertical = false;
```

**Accelerated Evolution** (biased toward vertical axis):
```matlab
params.accelerate_vertical = true;
```

## ⚙️ Configuration

Key parameters you can modify:

```matlab
% Population parameters
params.n_pop = 200;              % Population size
params.n_lineages = 9;           % Number of independent lineages

% Evolutionary parameters
params.mutation_prob = 0.05;     % Base mutation probability
params.mutation_variance = 0.01; % Mutation effect size
params.selection_strength = 100; % Selection intensity
params.n_generations = 300;      % Maximum generations

% Developmental parameters
params.mu = 0.1;                 % Decay rate
params.K = 1.0;                  % Michaelis-Menten constant

% Targeted mutagenesis
params.accelerate_vertical = false;      % Enable acceleration
params.acceleration_factor = 10;         % Fold-increase in mutation rate
params.accelerated_rows = [4];          % Which genes to accelerate
```

## 📐 Mathematical Framework

The simulation is grounded in dynamical systems theory, representing development as:

$$\dot{x} = f(t, x, \lambda)$$

Where:
- $\dot{x}$ = rate of phenotypic change
- $f$ = developmental function (GRN dynamics)
- $x$ = phenotype state
- $\lambda$ = developmental parameters (gene regulatory interactions)

### Sensitivity Vector

The model predicts evolutionary responses using the sensitivity vector:

$$s_{\lambda}(t) = \frac{\partial x(t,\lambda)}{\partial\lambda}\bigg|_{\lambda=\lambda^{*}}$$

### GRN Dynamics

Gene expression follows Michaelis-Menten kinetics:

$$\dot{x}_{i} = \frac{r(b_{i})}{K_{i}+r(b_{i})} - \mu_{i}x_{i}$$

Where $b_{i} = \sum_{j=1}^{n}\theta_{ij}x_{j}$ represents regulatory inputs.

### Forecast Horizon

An epoch ends when the sensitivity vector changes significantly:

$$\frac{||s_{current} - s_{start}||}{||s_{start}||} > 0.25$$

This creates a "forecast horizon" beyond which evolutionary trajectories become unpredictable.

## 📈 Example Results

### Comparing Standard vs. Accelerated Evolution

When vertical mutation rates are increased 10-fold:

- **Lineages aligned with vertical axis**: Evolve ~3× faster
- **Lineages aligned with horizontal axis**: Maintain similar speed
- **Diagonal lineages**: Show intermediate acceleration

This demonstrates that **evolvability can be engineered** by targeting specific developmental pathways.

## 🔬 Scientific Background

This work builds on recent advances in evolutionary developmental biology:

- **Developmental Bias**: How development constrains/facilitates evolution
- **Genotype-Phenotype Maps**: Nonlinear mapping from genes to traits
- **Evolvability**: The capacity to generate adaptive variation
- **Evolutionary Control**: Using developmental knowledge to guide evolution

### Key References

- Milocco & Uller (2024). *Utilizing developmental dynamics for evolutionary prediction and control.* PNAS, 121(14)
- Uller et al. (2024). *Twenty years on from Developmental Plasticity and Evolution.* J. Exp. Biol., 227
- Milocco & Salazar-Ciudad (2022). *Evolution of the G Matrix under Nonlinear Genotype-Phenotype Maps.* Am. Nat., 199(3)

## 📝 Output Files

The simulation generates:

1. **EvolutionaryRace.gif**: Animated visualization of all trajectories
2. **Console output**: Real-time progress and final statistics
3. **Figure windows**: Interactive plots that can be saved manually

## 🛠️ Advanced Usage

### Custom GRN Architecture

Modify the founder GRN structure:

```matlab
% Create custom regulatory network
Theta_core = zeros(4);
Theta_core(1,1) = -0.65;  % Self-inhibition of gene 1
Theta_core(3,1) = 2.6;     % Activation of gene 3 by gene 1
% ... customize as needed
```

### Analyzing Specific Lineages

```matlab
% Access lineage data after simulation
lineage_1 = lineages{1};
trajectory = lineage_1.phenotype_history;
epochs = length(lineage_1.epoch_nodes);
```

### Extracting Sensitivity Data

```matlab
% Get sensitivity at specific generation
gen = 100;
if isKey(lineage_1.s_vec_current_history, gen)
    s_vec = lineage_1.s_vec_current_history(gen);
end
```

## 🤝 Contributing

Contributions are welcome! Areas for development:

- [ ] Additional GRN architectures
- [ ] 3D phenotype visualization
- [ ] Statistical analysis tools
- [ ] Performance optimization
- [ ] Alternative selection regimes
- [ ] Network topology analysis

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

This implementation is based on the theoretical framework developed by:
- Lisandro Milocco
- Tobias Uller
- Isaac Salazar-Ciudad

## 📧 Contact

For questions or collaboration opportunities, please open an issue or contact [your-email@example.com].

## 🌟 Citation

If you use this code in your research, please cite:

```bibtex
@software{evolutionary_trajectory_sim,
  author = {Your Name},
  title = {Evolutionary Trajectory Simulation with Gene Regulatory Networks},
  year = {2025},
  url = {https://github.com/yourusername/evolutionary-trajectory-simulation}
}
```

---

**Made with** 🧬 **for evolutionary biology and computational modeling**