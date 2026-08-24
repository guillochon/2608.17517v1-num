# Exact CUDA scan of the Tchoukaillon array

This is an exhaustive numerical extension of Shisheng Li, *Asymptotics of the Tchoukaillon array and a conjecture of Beluhov*, arXiv:2608.17517v1.

For every integer `M` in an inclusive interval, the program applies Proposition 3's exact trace recurrence and obtains the unique coordinates `(i,j)` for which `M = T[i,j]`. Thus `--start 1 --max V` scans the entire level region `T[i,j] <= V`, not a sample and not a finite-order-array approximation.

It records, globally and by `floor(bins*i/(i+j+1))`:

* `sqrt(M) - (sqrt(pi)/2*i + (j+1)/sqrt(pi))`;
* `M - (pi*i+2*j+2)^2/(4*pi)`;
* raw moments of normalized trace residues `(X mod k)/k` and `(Y mod k)/k` at every nonterminal trace step;
* exact coordinates and target values of minimum and maximum square-root deviations.

The independent, integer-only traces over target values are GPU-shaped. No dense array is constructed and no claim is made that a C/OpenMP rewrite would beat an existing vectorized numerical implementation.

## Requirements

* NVIDIA GPU, compute capability 6.0 or later;
* CUDA Toolkit with `nvcc`;
* a CUDA-supported C++17 host compiler.

The archive contains source only and has no external data dependency.

## Build and validate

```sh
make
./tchoukaillon_scan --self-test
```

`--self-test` validates the host implementation of the exact trace inversion against the upper-left corner printed in the paper. It does not require or initialize a GPU.

## Runs

```sh
# Small exhaustive validation run
./tchoukaillon_scan --max 100000 --bins 32 --output scan_100k.csv

# Extend the paper's approximate 5e7 target ceiling by a factor of ten
./tchoukaillon_scan --max 500000000 --bins 128 --output scan_500m.csv

# Disjoint exact partitions, suitable for separate GPUs/jobs
./tchoukaillon_scan --start 1 --max 250000000 --bins 128 --output part0.csv
./tchoukaillon_scan --start 250000001 --max 500000000 --bins 128 --output part1.csv
```

The program chooses a bounded number of CUDA blocks based on available device memory. This prevents the per-block partial-statistics buffer from consuming most GPU memory at large bin counts. `--blocks` may be used to request a smaller or larger block count; it is still limited by available memory.

The CSV has one `global` row and one row per alpha bin. Counts and all sums are raw, mergeable quantities. To merge partitions, add `count`, `residue_count`, and every `sum_*` field, then recompute means/RMS/correlation; choose the extrema by `min_deviation`/`max_deviation` (breaking ties by smaller `M`). Do not average already-derived correlations.

The default endpoint is 50,000,000. There is intentionally no host-side runtime limit.

## Interpretation

The paper proves an `O(N^(1/3))` square-root error and leaves open whether the deviation is `O(1)` (equivalently whether entry error is `O(N)`). Increasing scan endpoints tests this conjecture, especially extrema near alpha 0 and 1. Stable residue correlations are also directly relevant to the cancellation mechanism identified in the paper, but numerical observations are not proofs.
