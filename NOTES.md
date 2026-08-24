# Notes on the square-root remainder in arXiv:2608.17517

These notes concern the open refinement (54) in §8 of Shisheng Li, *Asymptotics of the Tchoukaillon array and a conjecture of Beluhov* (arXiv:2608.17517): whether the square-root remainder

\[
d = \sqrt{\text{Ч}_{i,j}} - L_{i,j},
\qquad
L_{i,j} = \frac{\sqrt{\pi}}{2}\,i + \frac{j+1}{\sqrt{\pi}},
\qquad
N = i+j+1,\quad \alpha = i/N,
\]

is \(O(1)\), equivalently whether the entry error is \(O(N)\). The computations reported here were produced by AI assistants (Claude); every quantity is exact integer arithmetic, verified as described below. A companion note with tables, `RESULTS.md`, and the programs accompany this file.

The exact trace recurrence (Lemma 4, run forwards as the algorithm of Proposition 3) was implemented independently more than once: a CUDA scanner that inverts every target \(M\) exactly (no finite-order array, no sampling), and a CPU/GPU backward generator that produces a single \(\text{Ч}_{i,j}\) in time \(O(N)\) by inverting the trace step-by-step, verifying each result with a forward trace. As a calibration, the generator reproduces all nine entries of the paper's Table 2 exactly — the values and the deviations, including \(\text{Ч}_{1417,30}=1{,}618{,}639\) \((d=-1.016)\) and \(\text{Ч}_{1329,6}=1{,}399{,}453\) \((d=+1.240)\).

The computations were:

- an exhaustive GPU scan of every integer \(M\) from \(1\) to \(5\times 10^{8}\) — ten times the ceiling of the paper's edge-concentrated sampling, and every cell rather than a sample;
- an exhaustive CPU scan to \(4.5\times 10^{7}\) with statistics kept per octave of \(M\);
- fixed-\(N\) random sampling with the backward generator at \(N\) up to \(10^{8}\), i.e. \(M\) of order \(10^{16}\), run by two independent implementations (CPU, then a GPU version with larger samples);
- geometric scans along the two edges out to \(M\approx 4\times 10^{13}\).

Section 8 of the paper reports that exhaustively for \(N\le 1500\) \((M\le 1.8\times 10^{6})\) the deviation lies in \([-1.02,\,1.24]\) with mean \(\approx 0.16\), and that sampling near the edges out to \(M\approx 5\times 10^{7}\) widens the range only to about \((-1.1,\,1.8)\), consistent with (54). Three findings from the larger computations are stable enough to report, and on balance they point a logarithm short of (54).

1. **The average of \(d\) is a constant, about \(0.161\), at every scale reached.** This matches the paper's interior decile means \([0.156,\,0.180]\). It is a secondary term in its own right. It also explains the average *entry* error in a long scan: since the entry error is essentially \(2d\sqrt{M}\), a scan to \(V\) must have mean entry error \(2\cdot 0.161\cdot\tfrac{2}{3}\sqrt{V}\); at \(V=5\times 10^{8}\) that is \(4{,}800\), and the GPU scan gave \(4{,}801\). The mean entry error is therefore not evidence for or against a uniform bound; it is the constant mean showing up again.

2. **The spread of \(d\) does not level off.** Per octave of \(M\), the variance of \(d\) fits \(\operatorname{Var}(d)\approx 0.0038 + 0.00246\,\log_{2}M\) with \(R^{2}=0.994\) on the octaves \(2^{8}\) to \(2^{23}\). The fixed-\(N\) samples continue the same straight line out to \(M\sim 10^{16}\) — roughly doubling the \(\log M\) range of the fit — with no visible curvature: the GPU ladder gives \(\operatorname{Var}(d)\approx 0.0050\,\log_{2}N\) with near-zero intercept and \(R^{2}=0.998\), and since \(M\asymp N^{2}\) this is the same law as the octave fit (\(2\times 0.00246 \approx 0.0049\) per \(\log_{2}N\)); its prediction at \(N=10^{8}\), about \(0.132\), matches the measured \(0.133\). The \(5\times 10^{8}\) exhaustive scan was not used in the fit; its cumulative variance still lands on the line (0.070 observed against 0.072 predicted), the RMS having moved from \(0.258\) at \(M\le 10^{5}\) to \(0.309\). A bounded \(d\) requires this to freeze; it has not.

3. **The record values keep moving, by about the amount a Gaussian with that slowly growing variance predicts.** For the scan to \(5\times 10^{8}\) the model put the maximum near \(+1.85\); the computation gave \(+1.831\), at \(\text{Ч}_{162,\,35088}=397{,}693{,}248\). The minimum was \(-1.401\), at \(\text{Ч}_{59,\,36671}=430{,}182{,}720\) (the negative side has run about \(0.1\) shallower than the Gaussian prediction at every scale). The per-octave maxima climb roughly linearly in the octave index, as that model requires; the all-time record moved from \(+1.669\) (reached already at \(\text{Ч}_{0,1614}=833{,}268\), on the row edge) to \(+1.831\) by \(5\times 10^{8}\) — growth of logarithmic size, nowhere near the \(M^{1/6}\) the proven envelope would permit.

The geometry of the records is structured. Both extremes of the \(5\times 10^{8}\) scan sit at small but positive \(\alpha\) (\(\approx 0.005\) and \(0.002\)), just inside the edge rather than on it — continuing the pattern of the paper's Table 2. On the row edge \(i=0\) itself, where \(d=O(1)\) is Broline–Loeb's theorem, a geometric scan of only \(130\) points out to \(j\approx 9\times 10^{6}\) nonetheless reaches \(d=+1.576\) at \(j=3{,}523{,}798\) \((M\approx 3.95\times 10^{12})\), noticeably larger than \(130\) random interior samples would give; the column edge stayed under \(0.92\). And in the \(5\times 10^{8}\) scan the correlation of the normalized floor residues \(r^{X}_{k}/k,\ r^{Y}_{k}/k\) — the quantities whose cancellation the paper identifies after Lemma 8 as the missing ingredient — is nearly \(+1\) in the two outermost \(\alpha\)-bins and about \(-0.46\) in the middle. Whatever residual the cancellation leaves appears largest just inside the edges, which is also where the records live.

These observations should not be over-read. A computation cannot tell a logarithm from a bound that is approached extremely slowly, and nothing here disproves (54). What the data do show is that over some thirteen decades of \(M\) there is no plateau; the variance is linear in \(\log M\) on a straight line reproduced by two independent implementations and confirmed out of sample; and the extremes track that line's Gaussian prediction rather than freezing.

If the picture survives, the sharp statement may be one logarithm short of (54): the remainder behaves like a Gaussian of constant mean \(\approx 0.161\) and variance a multiple of \(\log N\), so that \(d/\sqrt{\log N}\) would have a limiting distribution, the entry error at the extremes would be \(\Theta(N\log N)\) rather than \(O(N)\), and the contour band of Corollary 2 would have width a power of \(\log V\) rather than \(O(1)\) — still almost the whole Erdős–Jabotinsky-to-Broline–Loeb improvement, from \(N^{4/3}\) down to \(N\), in every direction, with a log left over that the residue correlations perhaps do not cancel.

The model makes a concrete prediction that a longer run can test: an exhaustive scan to \(5\times 10^{9}\) should show RMS \(\approx 0.326\) and a record maximum near \(+2.04\), where boundedness would instead predict both essentially frozen at \(0.309\) and \(+1.83\).
