# Combined numerical evidence on the square-root remainder

This note collects two complementary exact computations on the Tchoukaillon array, aimed at the open refinement (54) in Shisheng Li, *Asymptotics of the Tchoukaillon array and a conjecture of Beluhov*, arXiv:2608.17517v1. The computations and this note were produced by AI assistants (Claude), using exact integer arithmetic throughout.

Li proves the uniform estimate

\[
\sqrt{T_{i,j}} = L_{i,j} + O(N^{1/3}),
\qquad
L_{i,j} = \frac{\sqrt{\pi}}{2}\,i + \frac{j+1}{\sqrt{\pi}},
\qquad
N = i+j+1,
\]

equivalently \(T_{i,j} = (\pi i + 2j + 2)^2/(4\pi) + O(N^{4/3})\). Section 8 asks whether the square-root remainder is in fact \(O(1)\), equivalently whether the entry error is \(O(N)\). The paper’s own checks (exhaustive for \(N\le 1500\), sampled to \(M\sim 5\cdot 10^7\)) find the remainder in a bounded-looking range of about \((-1.1,\,1.8)\).

Write

\[
d(M) := \sqrt{M} - L_{i,j}
\qquad\text{for the unique }(i,j)\text{ with }T_{i,j}=M.
\]

The computations below invert every target \(M\) by the paper’s exact trace recurrence (Lemma 4, run forwards as the algorithm of Proposition 3), not by building a finite-order array. Throughout, \(T_{i,j}\) denotes the entry the paper writes as \(\text{Ч}_{i,j}\).

**Working conclusion (numerical, not a proof).** The mean of \(d\) is a stable constant \(\approx 0.161\). The *typical* size of \(d\) is consistent with \(\Theta(\sqrt{\log N})\), and the *extrema* in a scan of length \(V\) are consistent with \(\Theta(\log V)\). That is the Gaussian-extreme law for a variance that grows linearly in \(\log M\). The data are hard to reconcile with a uniform \(O(1)\) bound, and also far smaller than the proven \(O(N^{1/3})\) envelope. The natural revised conjecture is that the entry error is \(O(N\log N)\) at the extrema, or that \(d/\sqrt{\log N}\) has a limiting distribution.

A finite computation cannot rule out an extremely slow saturation of the variance. The observed linearity of \(\mathrm{Var}(d)\) in \(\ln M\) from \(M\sim 10^{3}\) to \(M\sim 10^{16}\), reproduced by two independent implementations, together with a quantitative match of the extrema, is about as strong as this kind of experiment gets.

---

## 1. Two experiments

### A. Exhaustive GPU scans of every \(M\le V\)

CUDA implementation of the exact trace (`tchoukaillon_scan.cu` in this directory). For each \(M\) the unique \((i,j)\) is recovered, \(d(M)\) and the entry error \(M-(\pi i+2j+2)^2/(4\pi)\) are accumulated globally and in bins of \(\alpha = i/N\), and the exact extremal coordinates are recorded.

| Scan | Targets | \(\alpha\)-bins | Hardware | Wall time |
|---|---:|---:|---|---|
| `scan_100k.csv` | \(10^5\) | 32 | RTX 3080 | seconds |
| `scan_500m.csv` | \(5\cdot 10^8\) | 128 | RTX 3080 | \(\sim 6.5\) hours |

The \(5\cdot 10^8\) run is a factor of ten past the paper’s sampled ceiling of \(\sim 5\cdot 10^7\), and is exhaustive rather than sampled.

### B. Octave statistics, a backward generator, and fixed-\(N\) sampling

A separate exact CPU implementation of the same trace, checked against the paper’s \(4\times 4\) corner. Two additions:

1. **Per-octave exhaustive statistics** for every \(M\) up to \(\sim 4.5\cdot 10^7\).
2. **A backward generator** that produces a single entry \(T[i,j]\) in \(O(N)\) time by inverting the trace, with each generated value forward-verified. This samples \(d\) at *fixed* \(N\) far past exhaustive range. The CPU ladder reached \(N\approx 3\cdot 10^7\); an independent GPU re-implementation of the backward generator (also verified on the paper's \(4\times 4\) corner) re-ran the ladder with far larger samples and extended it to \(N=10^8\), hence \(M\sim 10^{16}\).

As a calibration, the generator reproduces all nine entries of the paper's Table 2 exactly — values and deviations — including the two near-edge extremes \(T_{1417,30}=1{,}618{,}639\) \((d=-1.016)\) and \(T_{1329,6}=1{,}399{,}453\) \((d=+1.240)\).

Row \(i=0\) and column \(j=0\) were also traced out to \(M\sim 6\cdot 10^{13}\).

---

## 2. The mean is constant

In every regime examined, \(\mathbb{E}[d]\approx 0.161\).

| Experiment | Range | Mean of \(d\) |
|---|---|---:|
| GPU exhaustive | \(M\le 10^5\) | \(0.1622\) |
| GPU exhaustive | \(M\le 5\cdot 10^8\) | \(0.1610\) |
| CPU octaves / fixed \(N\) | \(N\) from \(10^3\) to \(3\cdot 10^7\) | \(\approx 0.161\) at every scale |
| Li, §8, \(\alpha\)-decile means | \(N\in[800,1200]\) | \(0.156\)–\(0.180\) |

This constant is a genuine secondary term: it is *not* an artefact of a short scan. The paper’s interior bin means already sit on it.

Because \(d=\sqrt{M}-L\) and the entry error is \(e=M-L^2=( \sqrt{M}-L)(\sqrt{M}+L)\approx 2d\sqrt{M}\), the *mean* entry error in an exhaustive scan to \(V\) is predicted by this constant alone:

\[
\mathbb{E}[e] \approx 2\cdot 0.161 \cdot \tfrac{2}{3}\sqrt{V} = 4{,}800
\quad\text{at }V=5\cdot 10^8.
\]

The GPU scan measured \(4{,}801\). That statistic is therefore silent on the uniform-bound question: it is entirely the (undisputed) constant mean of \(d\).

---

## 3. Variance grows linearly in \(\log M\)

The cleanest discriminator is the variance. Bounded \(d\) requires \(\mathrm{Var}(d)\) to plateau. It does not.

From the exhaustive CPU octaves (dyadic blocks of \(M\)), octaves 8 through 23,

\[
\mathrm{Var}(d) \approx 0.0038 + 0.00246\cdot\log_2 M
\qquad (R^2 = 0.994).
\]

Equivalently \(\mathrm{Var}(d)\approx 0.0038 + 0.0035\ln M\). Independently, sampling at fixed \(N\) continues the same line out to \(M\sim 10^{16}\), roughly doubling the \(\log M\) range of the fit. The ladder was run twice — by the CPU generator and then, with much larger samples, by an independent GPU implementation (`fixedn_ladder.csv`); the two agree to three digits through \(N=10^6\):

| \(N\) | \(10^3\) | \(10^4\) | \(10^5\) | \(10^6\) | \(10^7\) | \(3.2\cdot 10^7\) | \(10^8\) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| \(\mathrm{Var}(d)\), GPU | \(0.0494\) | \(0.0661\) | \(0.0814\) | \(0.0968\) | \(0.1128\) | \(0.1247\) | \(0.1327\) |
| \(\mathrm{Var}(d)\), CPU | \(0.0491\) | \(0.0660\) | \(0.0811\) | \(0.0966\) | \(0.1082\) | \(0.1144\) | — |

(The CPU values at the top two rungs used only \(1{,}000\) and \(120\) samples and sit about one standard error low; the GPU values, with \(32{,}768\) and \(16{,}384\) samples, supersede them.)

The GPU ladder fits \(\mathrm{Var}(d)\approx 0.0050\,\log_2 N\) with near-zero intercept and \(R^2=0.998\), no visible curvature over five decades of \(N\). This is the *same law* as the octave fit: since \(M\asymp N^2\), a slope of \(0.00246\) per \(\log_2 M\) is \(0.0049\) per \(\log_2 N\) — and the octave fit's prediction at \(N=10^8\), about \(0.132\), matches the measured \(0.1327\). Two independent implementations, binned two different ways, land on one line.

The GPU scans, which were *not* used to fit that line, land on it:

A cumulative scan to \(V\) mixes octaves with mass halving downward, so the octave law predicts its variance at one octave below the ceiling: \(\mathrm{Var}\approx 0.0038+0.00246\,(\log_2 V-1)\).

| Exhaustive scan to \(V\) | RMS(\(d\)) | \(\mathrm{Var}(d)=\mathrm{RMS}^2-\mathrm{mean}^2\) | Fit prediction |
|---:|---:|---:|---:|
| \(10^5\) | \(0.258\) | \(0.0400\) | \(0.042\) |
| \(5\cdot 10^8\) | \(0.309\) | \(0.0696\) | \(0.072\) |

The \(5\cdot 10^8\) variance is a genuine out-of-sample check: the fit was made on data \(\le 10^7\), then extrapolated nearly six octaves. Bounded deviation would have required a plateau near the \(10^7\) value; the RMS instead moved \(0.258\to 0.309\) on the same line.

---

## 4. Extrema track a Gaussian with that variance

If \(d\sim\mathcal{N}(0.161,\sigma^2(M))\) with the variance law above, the max/min over an octave of \(\sim 2^o\) entries should be about

\[
0.161 \pm \sigma\sqrt{2\ln 2^o}.
\]

| Octave | Predicted max / min | Observed max / min |
|---:|---|---|
| 22 | \(+1.49\) / \(-1.17\) | \(+1.43\) / \(-1.16\) |
| 23 | \(+1.46\) / \(-1.14\) | \(+1.47\) / \(-0.99\) |

The negative tail runs a little shallow of Gaussian at every scale; the positive tail matches closely.

The *per-octave* maxima climb roughly linearly in the octave index — \(1.379, 1.488, 1.430, 1.544, 1.580, 1.651\) over octaves \(20\)–\(25\) — which is what a variance linear in \(\log M\) predicts. The *running records* arrive in bursts, as extreme statistics do:

| Running record of \(\max d\) | Value | Location |
|---:|---:|---|
| by \(M\approx 8.3\cdot 10^5\) | \(+1.669\) | \(T_{0,1614}=833{,}268\) — *on* the row edge; overshoots the Gaussian curve |
| by \(5\cdot 10^8\) | \(+1.831\) | \(T_{162,\,35088}=397{,}693{,}248\) — near-edge interior |

For a scan to \(5\cdot 10^8\) the Gaussian-with-log-variance model predicted a record \(\max\approx +1.849\); the GPU scan returned \(+1.831\) (a 1% miss). The minimum was \(-1.401\) at \(M=430{,}182{,}720\), \(i=59\), \(j=36{,}671\). (The deepest minimum in the CPU range, \(-1.11\) at \(T_{7010,57}=38{,}988{,}313\), sits near the *other* edge, \(\alpha\approx 0.99\).)

A tight \(N^{1/3}\) (i.e. \(M^{1/6}\)) envelope would have grown by a factor of about \(14\) over the range of experiment B. The observed growth of the per-octave maxima is \(3\)–\(4\times\), which is the logarithmic law, not the proven envelope and not a freeze.

The edges are constrained but not quiet. At small \(M\) the running records sit *on* the edges, alternating between \(\alpha=0\) and \(\alpha=1\) (e.g. \(T_{57,0}\), \(T_{0,688}\), \(T_{0,1614}\)). On the row edge \(i=0\), \(d=O(1)\) is Broline–Loeb's theorem, so continued record growth must eventually detach from that edge — and at \(5\cdot 10^8\) it already has, the extremes sitting at \(i=162\) and \(i=59\), inside the lowest \(\alpha\)-bin but off the axis. A geometric scan of \(130\) points along the row edge out to \(j\approx 9\cdot 10^6\) (\(M\approx 2.6\cdot 10^{13}\)) reaches \(d=+1.576\) at \(j=3{,}523{,}798\) — far above what \(130\) random interior samples would give — while the column edge stayed under \(0.92\). So the spread is enhanced at and near the row edge; but §5 shows the variance growing in every \(\alpha\)-block, so the log-growth is a bulk phenomenon with an edge enhancement, not an edge artefact.

---

## 5. Structure in \(\alpha = i/N\)

The \(5\cdot 10^8\) scan used 128 bins of \(\alpha\). Summary:

- Mean of \(d\) is almost flat in \(\alpha\) (about \(0.159\) in the interior, rising to \(0.176\)–\(0.184\) in the two edge bins).
- RMS and \(|d|\)-extrema flare at the ends, as the paper already noted.
- Residue correlation of the normalised trace remainders \((X\bmod k)/k\) and \((Y\bmod k)/k\) is \(\approx +0.977\) in both edge bins, falls through zero, and bottoms out near \(-0.46\) at mid-\(\alpha\). Global correlation is only \(0.049\).

Both 500-million extrema sit in bin \(0\) (\(\alpha\in[0,1/128)\)), at \(\alpha\approx 0.002\)–\(0.005\): near the edge, but interior. That matches the residue-correlation picture (cancellation weakest, or most one-sided, at the edges).

Count-weighted variance of \(d\) in eight equal \(\alpha\)-blocks, \(10^5\) scan versus \(5\cdot 10^8\) scan:

| \(\alpha\)-block | Var at \(10^5\) | Var at \(5\cdot 10^8\) | Ratio |
|---|---:|---:|---:|
| \(0\)–\(\tfrac18\) (low \(\alpha\)) | \(0.045\) | \(0.075\) | \(1.67\) |
| \(\tfrac18\)–\(\tfrac14\) | \(0.038\) | \(0.068\) | \(1.77\) |
| \(\tfrac14\)–\(\tfrac38\) | \(0.036\) | \(0.066\) | \(1.83\) |
| \(\tfrac38\)–\(\tfrac12\) | \(0.035\) | \(0.065\) | \(1.84\) |
| \(\tfrac12\)–\(\tfrac58\) | \(0.035\) | \(0.065\) | \(1.83\) |
| \(\tfrac58\)–\(\tfrac34\) | \(0.040\) | \(0.070\) | \(1.77\) |
| \(\tfrac34\)–\(\tfrac78\) | \(0.039\) | \(0.069\) | \(1.75\) |
| \(\tfrac78\)–\(1\) | \(0.053\) | \(0.083\) | \(1.55\) |

Variance grows in *every* block. The edge bins are the noisiest, but they are not the only place the log-growth lives; the interior ratio is if anything slightly larger. The leak in the residue-cancellation mechanism is global, with an edge enhancement.

---

## 6. What this would mean for (54)

| Hypothesis | Typical \(d\) | Extrema in a scan to \(V\) | Entry error at extrema |
|---|---|---|---|
| Proven theorem | \(O(N^{1/3})\) | \(O(V^{1/6})\) | \(O(N^{4/3})\) |
| Open speculation (54) | \(O(1)\) | \(O(1)\) | \(O(N)\) |
| These computations | \(\Theta(\sqrt{\log N})\) | \(\Theta(\log V)\) | \(\Theta(N\log N)\) |

The residue-cancellation that Li isolates in Lemma 8 appears, empirically, to leave a *diffusive log-variance remainder* — a CLT-over-scales picture — rather than a uniformly bounded remainder. That still crushes the proven \(O(N^{4/3})\) entry error, and fails the \(O(N)\) speculation by exactly a logarithmic factor.

A productive reframing of (54) is therefore:

> the entry error is \(O(N\log N)\) at the extrema, and \(d/\sqrt{\log N}\) has a limiting distribution.

---

## 7. A falsifiable next check

The two hypotheses are well separated at \(V=5\cdot 10^9\):

| | RMS(\(d\)) | max \(d\) | min \(d\) |
|---|---:|---:|---:|
| Log-variance model | \(\approx 0.326\) | \(\approx +2.04\) | \(\approx -1.6\) to \(-1.7\) |
| Frozen \(O(1)\) (500M values, no further growth) | \(0.309\) | \(+1.83\) | \(-1.40\) |

At the 500-million pace that is a long GPU job unless it is partitioned. The programs in this directory already accept `--start`/`--max` for disjoint exact partitions.

---

## 8. Caveats

- Numerics cannot distinguish \(\mathrm{Var}(d)\sim c\ln N\) from a plateau with an extremely slow transient.
- The negative tail of \(d\) is slightly lighter than Gaussian; using a Gaussian extreme-value formula for the minimum is therefore a little pessimistic, which is already visible in the octave table.
- The GPU CSV records `min_deviation` but not `max_deviation`; the reported maxima are reconstructed from the stored \((M,i,j)\) via \(d=\sqrt{M}-L_{i,j}\).
- Experiment B’s generator and octave CSVs were produced by a companion exact CPU code, not by the CUDA binary in this directory. The GPU scans are fully contained here (`scan_100k.csv`, `scan_500m.csv`).

---

## 9. Files

| File | Role |
|---|---|
| `tchoukaillon_scan.cu` | Exact CUDA scan (Proposition 3 trace) |
| `Makefile` | `nvcc` build |
| `scan_100k.csv` | Exhaustive \(M\le 10^5\), 32 \(\alpha\)-bins |
| `scan_500m.csv` | Exhaustive \(M\le 5\cdot 10^8\), 128 \(\alpha\)-bins |
| `fixedn_ladder.csv` | GPU fixed-\(N\) ladder, \(N=10^3\) to \(10^8\) |
| `README.md` | Build and run |
