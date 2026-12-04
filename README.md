# Liana

**Liana** is a deep learning framework for inferring marginal genealogical tree sequences along recombining chromosomes from population genetic alignments. It combines row-wise continuous wavelet transforms (CWT), 1D sequence convolutions, $K$-nearest-neighbor `GATv2Conv` graph blocks augmented with global multi-head self-attention, and hyperbolic (Minkowski / Lorentz) leaf embeddings with a per-site log-scale head to predict pairwise TMRCAs at every segregating site.

---

## Installation

### 1. Environment Setup (`popgenml`)
Liana depends on **`popgenml`** (including PyTorch, PyTorch Geometric, the Rust `pgml` wavelet extension, and external population genetics binaries such as `msprime`, `discoal`, `SLiM`, `Relate`, and `SINGER`).

Follow the installation instructions (Conda or Docker) in the `popgenml` repository first:
> **https://github.com/SchriderLab/popgenml/**

### 2. Install Liana
With your `popgenml` environment activated:

```bash
git clone <liana-repo-url>
cd liana
pip install --no-build-isolation -e .
```

This installs four CLI entry points:
* `liana_simulate` (`liana.cli.simulate`)
* `liana_train` (`liana.cli.train`)
* `liana_benchmark` (`liana.cli.benchmark`)
* `liana_apply` (`liana.cli.apply`)

### 3. (Optional) Build the Rust Tree-Sequence Builder
For fast tree reconstruction from `liana_apply` binary predictions on large empirical VCFs:

```bash
cd lib
cargo build --release
```

This produces `lib/target/release/tsq_builder`.

---

## Usage

### 1. Simulate Training and Evaluation Datasets

Simulations are configured via `.ini` prior files (see `configs_final/` for examples) and written to compressed LMDB databases.

**Single job:**
```bash
# Training simulations (msprime)
liana_simulate \
  --ifile configs_final/neutral/cheby.ini \
  --odir sims/cheby_train \
  --n_replicates 100 \
  --job_id 0

# Evaluation simulations (pass --eval to store ground-truth tree sequences)
liana_simulate \
  --ifile configs_final/neutral/cheby.ini \
  --odir sims/cheby_eval \
  --n_replicates 100 \
  --job_id 0 \
  --eval

# Positive selection simulations using discoal
liana_simulate \
  --ifile configs_final/seln.ini \
  --odir sims/seln_eval \
  --n_replicates 100 \
  --job_id 0 \
  --discoal \
  --eval
```

**Batch submission (SLURM or local sequential execution):**
```bash
# Submit multiple parallel jobs to SLURM
python SLURM/simulate.py \
  --ifile configs_final/neutral/cheby.ini \
  --odir sims/cheby_train \
  --n_jobs 20 \
  --n_replicates 50 \
  --mem 32G

# Run the same jobs locally one by one
python SLURM/simulate.py \
  --ifile configs_final/neutral/cheby.ini \
  --odir sims/cheby_train \
  --n_jobs 4 \
  --n_replicates 25 \
  --eval \
  --local
```

---

### 2. Train a Model

Point `liana_train` at a directory of simulated `.lmdb` databases (automatically split 90% train / 10% validation). Model hyperparameters (`arguments.json`), normalization statistics (`stats.npz`), training logs (`losses.csv`), and best weights (`best_model.pth`) are saved to `--odir`.

**Single GPU:**
```bash
liana_train \
  --idir sims/cheby_train \
  --odir models/cheby_model \
  --n 16 \
  --size 512 \
  --batch_size 4 \
  --n_batch 3 \
  --lr 1e-4 \
  --epochs 100 \
  --k 11 \
  --embed_dim 32 \
  --dist lorentz
```

**Variable sample-size training (recommended for generalizing across sample sizes):**
```bash
liana_train \
  --idir sims/cheby_train \
  --odir models/cheby_var_n \
  --min_haps 4 \
  --max_haps 32 \
  --size 512 \
  --batch_size 4 \
  --n_batch 3 \
  --epochs 100
```
* `--min_haps` / `--max_haps` specify the range in **haploids** (sampled per batch during training; validation is evaluated deterministically on the first `max_haps` haploids).
* Use `--two_pop` for two-population migration priors, `--masks <dir>` to apply empirical missing-data masks (`.npz`), and `--weights <path> --recompute_means` to fine-tune from an existing checkpoint.

**Multi-GPU (DistributedDataParallel via `torchrun`):**
```bash
torchrun --nproc_per_node=4 -m liana.cli.train \
  --idir sims/cheby_train \
  --odir models/cheby_ddp \
  --min_haps 4 \
  --max_haps 32 \
  --size 512 \
  --batch_size 4 \
  --n_batch 3 \
  --epochs 100
```

---

### 3. Benchmark Against Relate and SINGER

`liana_benchmark` evaluates a trained model alongside Relate and/or SINGER on `--eval` LMDB datasets and writes per-replicate metrics (runtime, Kendall-Colijn distance, Robinson-Foulds distance, RMS log-coalescence time error, symmetric KL divergence, breakpoint Chamfer distance, and absolute tree-count error) to a CSV file.

```bash
# Benchmark Liana against both Relate and SINGER at n = 16 diploids
liana_benchmark \
  -i sims/cheby_eval \
  -o eval_results/cheby_n16.csv \
  -w models/cheby_model/best_model.pth \
  --n 16 \
  -b all

# Benchmark against Relate only (or 'singer' for SINGER only)
liana_benchmark \
  -i sims/seln_eval \
  -o eval_results/seln_n16.csv \
  -w models/cheby_model/best_model.pth \
  --n 16 \
  -b relate
```

Useful flags:
* `--n <int>`: number of diploid pairs to evaluate on (downsamples larger simulated alignments automatically).
* `--two_pop`: sample equal numbers of diploids from each population when downsampling.
* `--haploid`: pass when evaluating haploid data.
* `-n / --n_samples <int>`: cap the number of replicates processed per LMDB.
* `--skip_liana`: run only the baseline tool(s).

For cluster runs, see `SLURM/benchmark.py`.

---

### 4. Apply to Empirical VCF Files

To infer marginal trees on a BGZF-compressed VCF file:

```bash
# 1. Stream pairwise distance predictions to a binary file
liana_apply \
  --weights models/liana_dros_masked/best_model.pth \
  --vcf input.vcf.gz \
  --ofile predictions.bin \
  --target_ind 32 \
  --L 23000000 \
  --window_size 2000000

# 2. Reconstruct smoothed marginal Newick trees with the Rust builder
./lib/target/release/tsq_builder \
  --vcf input.vcf.gz \
  --bin predictions.bin \
  --output tree_sequence_regions.tsv \
  --target-ind 32
```

---

## Testing

To verify equivalence between the `liana_apply` + `tsq_builder` pipeline and `liana_benchmark` (`liana.liana`):

```bash
python tests/test_equivalence.py --cpu
```
