#!/bin/bash
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --account=def-khajezad_cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --job-name=build-pool-rust-v2
#SBATCH --output=%x_%j.log.out
#SBATCH --error=%x_%j.log.err

# Second, larger Rust pool (27 Nov 2026): eval_data/e16a/build_rust_pool_v2.py (see its docstring). CPU only.
cd /project/6104180/khajezad/rstar-xccd-remote/rStar-XCCD/rstar-xccd
module load StdEnv/2023 python/3.11 java/17.0.6
source ../venv-data/bin/activate
export PATH=$HOME/.cargo/bin:$PATH
python eval_data/e16a/build_rust_pool_v2.py
