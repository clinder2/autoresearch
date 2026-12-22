# Single-Node 64-Core Training Guide

## Quick Start

```bash
chmod +x train_single_node.sh
./train_single_node.sh
```

## Memory Issues (glibc malloc errors)

If you get errors like:
```
Fatal glibc error: malloc.c:4165 (_int_malloc): assertion failed: (unsigned long) (size) >= (unsigned long) (nb)
```

The script automatically fixes this by:

1. **Installing jemalloc** (better memory allocator than glibc)
2. **Setting MALLOC_ARENA_MAX=2** (prevents arena fragmentation)
3. **Configuring memory thresholds** for large allocations
4. **Setting unlimited virtual memory** limits

### Manual Memory Fixes (if still failing)

```bash
# Install jemalloc
sudo apt-get install libjemalloc-dev    # Ubuntu/Debian
sudo yum install jemalloc-devel          # CentOS/RHEL
brew install jemalloc                    # macOS

# Or use tcmalloc
sudo apt-get install libgoogle-perftools-dev

# Run with explicit memory settings
MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=100000 MALLOC_MMAP_THRESHOLD_=1000000 ./train_single_node.sh
```

### Memory Requirements

| Model Scale | Minimum RAM | Recommended RAM |
|-------------|-------------|-----------------|
| 10M params | 8GB | 16GB |
| 50M params | 32GB | 64GB |
| 75M params | 48GB | 96GB |

## What It Does

1. ✅ **Auto-detects 64 cores** via `nproc`
2. ✅ **Creates virtual environment** and installs dependencies
3. ✅ **Runs prepare.py** for data preparation
4. ✅ **Configures optimal threading**
   - With 8 workers (default): 8 threads per worker = 64 cores total
   - Or: 16 workers × 4 threads = 64 cores
5. ✅ **Pins processes to cores** using `taskset` (if available)
6. ✅ **Uses NUMA-aware execution** on large systems
7. ✅ **Logs output** to `logs/training_*.log`

## Usage

### Default (8 workers, 8 threads each)
```bash
./train_single_node.sh
```

### Custom Worker Count
```bash
# 16 workers with 4 threads each
NUM_WORKERS=16 ./train_single_node.sh

# 32 workers with 2 threads each  
NUM_WORKERS=32 ./train_single_node.sh

# 4 workers with 16 threads each (for I/O bound tasks)
NUM_WORKERS=4 ./train_single_node.sh
```

### Debug Mode
```bash
./train_single_node.sh --debug
```

### Custom Configuration
```bash
NUM_WORKERS=16 THREADS_PER_WORKER=4 ./train_single_node.sh --debug
```

## System Optimization

### Show System Info Before Running
```bash
nproc              # Show total cores
lscpu              # Show CPU details
numactl -H         # Show NUMA topology (if available)
```

### Monitor During Training
```bash
# In separate terminal
watch -n 1 'ps aux | grep python | grep -v grep | wc -l'  # Process count
htop                                                         # CPU/Memory usage
iostat 1                                                     # I/O throughput
```

### Check Performance
```bash
# After training completes
grep "step" logs/training_*.log | tail -20
grep "tok/sec" logs/training_*.log | tail -20
```

## Threading Configuration

The script automatically calculates optimal threading:

### For 64 Cores

| Workers | Threads/Worker | Use Case |
|---------|----------------|----------|
| 4 | 16 | I/O heavy, low parallelism overhead |
| 8 | 8 | Balanced (default) |
| 16 | 4 | CPU heavy, high parallelism |
| 32 | 2 | Extreme parallelism |

### Formula
```
Total Cores = Number of Workers × Threads per Worker
64 = NUM_WORKERS × THREADS_PER_WORKER
```

## Performance Tips

### 1. CPU Affinity (Automatic)
The script uses `taskset` to pin processes to specific cores, preventing context switching:
```bash
taskset -c 0-63 python train.py  # Bind to all 64 cores
```

### 2. NUMA Awareness (Automatic for >32 cores)
On NUMA systems, memory is allocated near the computing cores:
```bash
numactl --interleave=all python train.py
```

### 3. Memory Configuration
The script sets malloc parameters to reduce memory fragmentation:
```bash
MALLOC_TRIM_THRESHOLD_=100000
MALLOC_MMAP_THRESHOLD_=1000000
```

### 4. Threading Libraries
Optimized for common numerical libraries:
- OpenMP (OMP_NUM_THREADS)
- OpenBLAS (OPENBLAS_NUM_THREADS)
- Intel MKL (MKL_NUM_THREADS)
- PyTorch (TORCH_NUM_THREADS)
- NumExpr (NUMEXPR_NUM_THREADS)

## Troubleshooting

### High CPU Usage But Low Throughput
**Cause**: Oversubscription (too many threads per process)  
**Fix**: Reduce threads or workers
```bash
NUM_WORKERS=16 ./train_single_node.sh  # More workers, fewer threads each
```

### Out of Memory
**Cause**: Worker processes using too much memory  
**Fix**: Reduce batch size in train.py or workers
```bash
NUM_WORKERS=4 ./train_single_node.sh  # Fewer processes = less memory
```

### `taskset` Not Found
**Output**: "taskset not available: CPU affinity disabled"  
**Fix**: Install it (varies by OS)
```bash
# Ubuntu/Debian
sudo apt-get install util-linux

# macOS
brew install util-linux
```

### Data Not Prepared
**Output**: prepare.py errors in logs  
**Fix**: Check data directory
```bash
ls -lah data/
python prepare.py  # Run manually to debug
```

## Output Files

After running:
```
logs/
├── training_20260331_143022.log   # Main training log
├── node_0.log                      # If using multinode features
└── prepare.log                     # Data preparation log (if created)

results.tsv                          # Training results table
.data_ready_*                        # Sync markers (multinode)
```

## Comparison: Single vs Multi-Node

| Aspect | Single Node 64-core | Multi-Node (4×16) |
|--------|---------------------|-------------------|
| Speed | Baseline | ~4x faster |
| Setup | Easy (1 machine) | Complex (4+ machines) |
| Overhead | Low | Medium (inter-node comm) |
| Best For | Development, testing | Production, long runs |

## Example: Full Setup and Run

```bash
# 1. Make script executable
chmod +x train_single_node.sh

# 2. Run with default settings (shows progress)
./train_single_node.sh

# 3. Monitor in another terminal
watch -n 2 'tail -5 logs/training_*.log'

# 4. After completion, check results
grep "val_bpb" logs/training_*.log
tail results.tsv
```

## Advanced: Custom Worker Configuration

Edit `train.py` and change the `num_workers` variable if the script's default doesn't match your needs:

```python
# In train.py around line 804
num_workers = 8  # Change this to desired worker count
```

Then run:
```bash
./train_single_node.sh
```

The script will auto-calculate optimal threads per worker.
