# ARP Hybrid Optimizer (Tc × JJ Coherence)

Runs a 2‑D hybrid optimizer blending:
- Tc-reward with adaptive κ, PI on β/κ and slow PI on gate quantile q,
- risk-gated β maps,
- JJ coherence signal from a coarse RSJ relaxer with dynamic coarse factor & adaptive bias,
- ARP dynamics with write→shape→freeze and sticky-freeze.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_hybrid.py --size 512 --epochs 300 --viewer
python scripts/run_hybrid.py --size 1024 --epochs 300 --viewer 0 --csv out/metrics.csv
```

## Features

- **Adaptive Tc Reward**: Temperature-dependent conductance reward with adaptive κ (coupling strength)
- **PI Control**: Proportional-integral feedback on β/κ parameters and gate quantile q
- **Risk-Gated β Maps**: Spatially-varying optimization weights based on uncertainty
- **JJ Coherence**: Josephson junction dynamics via RSJ (Resistively Shunted Junction) model
- **Dynamic RSJ**: Adaptive coarse grid factor and bias for computational efficiency
- **ARP Dynamics**: Multi-phase optimization with write→shape→freeze phases

## Usage

### Basic Run
```bash
python scripts/run_hybrid.py --size 512 --epochs 300
```

### With Visualization
```bash
python scripts/run_hybrid.py --size 512 --epochs 300 --viewer 1
```

### Export Data
```bash
python scripts/run_hybrid.py --size 1024 --epochs 500 --csv results/metrics.csv
```

### Save Frames
```bash
python scripts/run_hybrid.py --size 512 --epochs 300 --frames output/frames/ --frame-interval 10
```

## Command Line Options

- `--size`: Grid size (default: 512)
- `--epochs`: Number of optimization epochs (default: 300)
- `--viewer`: Enable real-time visualization (0/1, default: 1)
- `--csv`: Export metrics to CSV file
- `--frames`: Save frame images to directory
- `--frame-interval`: Interval between saved frames (default: 20)
- `--target-low/high`: Target percentage range for Tc>300K (default: 0.12-0.20)
- `--beta-max`: Maximum β value (default: 0.45)
- `--kappa-start/end`: Initial/final κ values (default: 60.0/25.0)
- `--seed`: Random seed (default: 42)

## Algorithm Details

### Tc Reward System
The optimizer uses the Allen-Dynes formula to compute superconducting transition temperature:
```
Tc = (ωlog/1.2) * exp(-1.04(1+λ) / (λ - μ*(1+0.62λ)))
```

### Adaptive κ (Coupling Strength)
- Dynamically adjusts based on temperature distribution statistics
- Uses IQR (interquartile range) scaling for stability
- PI control maintains target percentage of high-Tc regions

### JJ Coherence via RSJ
- Solves Josephson junction network using resistively shunted junction model
- Dynamic coarse grid factor (16→8→4→2) based on optimization progress
- Adaptive bias current for stable convergence

### Risk-Gated β Maps
- Spatially-varying optimization weights based on uncertainty fields
- Separate gating for temperature (β_T) and junction (β_J) components
- Gaussian smoothing for spatial coherence

## Output Files

### CSV Metrics
When using `--csv`, exports per-epoch metrics:
- `slope_base/curr`: Correlation between base signal and conductance
- `G_mean`: Average conductance
- `Tc95`: 95th percentile temperature
- `pct_Tc_gt_300`: Percentage of grid with Tc > 300K
- `beta_T/betaJ_sched`: Current β values
- `q_base/q_PI`: Gate quantile values
- `CF/RSJ_steps/JJ_interval`: RSJ solver parameters
- `grad_energy`: Spatial gradient energy
- `Ys`: Twist stiffness measure

### Frame Output
When using `--frames`, saves PNG images of conductance field evolution.

## Dependencies

- Python 3.8+
- PyTorch 2.3.1+ (with CUDA support)
- Triton 2.1.0
- NumPy 1.23+
- Matplotlib 3.8+

## Performance Notes

- Requires CUDA-capable GPU for Triton kernels
- Memory usage scales as O(size²)
- Recommended: 8GB+ GPU memory for size=1024
- Viewer disabled automatically for size>512 to maintain performance