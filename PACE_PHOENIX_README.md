# Running on PACE PHOENIX

This guide explains how to run distributed hyperparameter training on Georgia Tech's PACE PHOENIX cluster using CPU nodes.

## Quick Start

### Option 1: Interactive Mode (Testing)

```bash
# SSH to PACE PHOENIX login node
ssh <your_gtid>@login.pace.gatech.edu

# Navigate to project
cd /path/to/autoresearch

# Make script executable
chmod +x run_pace_phoenix.sh

# Run in test mode (limited hyperparameters, 2 workers)
./run_pace_phoenix.sh --test
```

### Option 2: Batch Submission via SLURM

```bash
# 1. Generate SLURM submission script
./run_pace_phoenix.sh --slurm

# 2. Submit to SLURM queue
sbatch submit_pace_phoenix.sh

# 3. Check job status
squeue -u $USER
squeue -j <job_id>  # Detailed status

# 4. Monitor output
tail -f logs/slurm_<job_id>.log
```

## Script Features

| Feature | Details |
|---------|---------|
| **CPU-Only Mode** | Forces CPU training, no CUDA/GPU dependencies |
| **Venv Setup** | Auto-creates and activates Python virtual environment |
| **Dependencies** | Installs CPU-only PyTorch and other dependencies |
| **Data Prep** | Runs prepare.py once if needed |
| **Distributed Training** | `multiprocessing.Pool.starmap()` distributes hyperparameter configs across CPU cores |
| **SLURM Integration** | Auto-detects SLURM environment; runs interactively if not under SLURM |
| **Logging** | All output to `logs/train_YYYYMMDD_HHMMSS.log` |
| **Results** | Results appended to `results.tsv` in TSV format |

## Configuration

### Environment Variables

```bash
# Number of worker processes (default: NUM_CORES / 2)
export NUM_WORKERS=8

# Test mode with limited hyperparameter grid
export TEST_MODE=true

# Run with custom worker count
NUM_WORKERS=16 ./run_pace_phoenix.sh
```

### Hyperparameter Grid

Edit the hyperparameter grids in `run_pace_phoenix.sh` (inside the `train_runner_*.py` creation):

```bash
stiefel_lr_grid = [1e-4, 3e-4, 1e-3]          # Learning rates
stiefel_momentum_grid = [0.9]                 # Momentum values
model_scales = [10, 50]                       # Model sizes (params in M)
batch_size = [2**16, 2**20]                   # Batch sizes
stiefel_type = ['SGD', 'Adam']                # Optimizer types
```

Each combination will be trained sequentially in a separate worker process.

**Total configurations:** ∏ (grid lengths) = (lr options) × (momentum) × (model scales) × (batch sizes) × (optimizer types)

## SLURM Submission Details

### Default SLURM Configuration

```bash
#SBATCH --job-name=autoresearch-train        # Job name
#SBATCH --partition=cpu                       # CPU node partition
#SBATCH --qos=debug                           # Quality of service (adjust if needed)
#SBATCH --nodes=1                             # Single node
#SBATCH --ntasks-per-node=64                  # Use 64 CPU cores
#SBATCH --time=04:00:00                       # 4-hour wall time limit
#SBATCH --output=logs/slurm_%j.log            # stdout
#SBATCH --error=logs/slurm_%j.err             # stderr
#SBATCH --mail-type=END,FAIL                  # Email on completion/failure
```

### Adjust for Your Needs

```bash
# Edit submit_pace_phoenix.sh to change:
#SBATCH --time=24:00:00                       # Longer timeout
#SBATCH --qos=normal                          # Different QoS (see phoenix queue status)
#SBATCH --ntasks-per-node=32                  # Use 32 cores instead of 64
#SBATCH --partition=gpu                       # Use GPU partition if available
```

### Check Available Partitions

```bash
# SSH to PHOENIX and run:
sinfo -p cpu                                   # CPU partition info
sinfo                                          # All partitions
```

## Monitoring

### While Running

```bash
# Check job status
squeue -u $USER

# View real-time output
tail -f logs/slurm_<job_id>.log
tail -f logs/train_*.log

# Monitor resource usage (requires X11 forwarding)
srun -n 1 htop  # CPU usage on allocated node
```

### After Completion

```bash
# View completed results
cat results.tsv

# Summarize results
tail -20 results.tsv                           # Last 20 runs
grep -E "val_bpb|total_seconds" results.tsv   # Extract metrics

# Check logs
ls -lh logs/
```

## Common Tasks

### Run Different Model Scales

Edit the hyperparameter grid in the script:

```bash
# Before running
model_scales = [10, 25, 50, 75]               # Test multiple sizes
```

Then submit:

```bash
./run_pace_phoenix.sh
# or
sbatch submit_pace_phoenix.sh
```

### Increase Wall Time

```bash
# Edit submit_pace_phoenix.sh:
#SBATCH --time=08:00:00                       # 8 hours instead of 4

sbatch submit_pace_phoenix.sh
```

### Use More Cores

```bash
# Edit submit_pace_phoenix.sh:
#SBATCH --ntasks-per-node=128                 # Use 128 cores if available

sbatch submit_pace_phoenix.sh
```

### Override Worker Count at Runtime

```bash
# Create custom submission script with more workers
sed 's/#SBATCH --time=04:00:00/#SBATCH --time=08:00:00/' submit_pace_phoenix.sh | \
  sed 's/--ntasks-per-node=64/--ntasks-per-node=128/' > submit_custom.sh

NUM_WORKERS=32 sbatch submit_custom.sh        # Use 32 workers with 128 cores
```

## Troubleshooting

### Data Preparation Failed

```bash
# Run manually to debug
python prepare.py

# Check if data exists
ls -la data/
ls -la *.bin
```

### Out of Memory

Reduce worker count or batch size:

```bash
# Fewer workers = less memory per process
NUM_WORKERS=2 ./run_pace_phoenix.sh

# Or edit train.py batch size:
batch_size = [2**14]  # Smaller batches
```

### CPU Not Fully Utilized

Check worker count vs available cores:

```bash
# If num_workers < num_cores, you might need more workers
srun -n 1 nproc  # Check actual available cores

# Adjust:
NUM_WORKERS=$((nproc))  ./run_pace_phoenix.sh
```

### SLURM Job Fails Immediately

```bash
# Check error log
cat logs/slurm_<job_id>.err

# Common issues:
# 1. Partition doesn't exist: sinfo | grep cpu
# 2. Time limit too low: increase --time
# 3. Not in allocation window: check sinfo
```

## Performance Tips

1. **Worker Count**: Set `NUM_WORKERS` to number of cores for maximum parallelism
   ```bash
   NUM_WORKERS=$(nproc) ./run_pace_phoenix.sh
   ```

2. **Batch Size**: Adjust based on available memory
   ```python
   batch_size = [2**20]  # Larger batches = faster but more memory
   ```

3. **Hyperparameter Grid Size**: Too many configs means long runs
   - 5 model scales × 3 LRs × 2 optimizers = 30 runs
   - With 8 workers at 5min each ≈ 18.75 minutes total

4. **Monitor Progress**: Check how many configs have completed
   ```bash
   wc -l results.tsv
   ```

## Next Steps After Training

```bash
# Analyze results
python -c "import pandas as pd; df = pd.read_csv('results.tsv', sep='\t'); print(df.sort_values('val_bpb'))"

# Plot results
python plot_results.py  # if you have one

# Archive results
tar -czf results_$(date +%Y%m%d).tar.gz results.tsv logs/
```

## Support

For PACE-specific issues:
- PACE Documentation: https://pace.gatech.edu/
- PACE Support: hpc-support@pace.gatech.edu
- PHOENIX Queue Info: Check `sinfo` on login node
