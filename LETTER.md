Dear Dr. Li,

I am writing as a non-mathematician who read your paper *Asymptotics of the Tchoukaillon array and a conjecture of Beluhov* (arXiv:2608.17517) with a great deal of pleasure. I do not have the background to contribute to the proofs. I did, however, implement the exact trace from your Proposition 3 and push the numerical side of the open question in §8 a little further than the checks in the paper, and I wanted to send you the results in case they are of any use.

A short note with tables is attached as `RESULTS.md`, together with a small CUDA program that inverts every target \(M\) exactly (no finite-order array, no sampling). I would be glad to send the companion CPU generator as well if it would help.

What I think I am seeing, in ordinary language, is this.

Your theorem says that \(\sqrt{T_{i,j}}\) stays within about \(N^{1/3}\) of the linear model \(L_{i,j}\). You ask whether the difference \(d = \sqrt{T_{i,j}} - L_{i,j}\) might in fact be bounded, in the same way that the Tchoukaillon numbers on the edge improved from \(O(j^{4/3})\) to \(O(j)\). Your Table 2, and the sampling out to \(M\sim 5\cdot 10^7\), make that look very plausible: the values you quote sit in a range of about \((-1.1, 1.8)\), and the interior means are already the number \(0.16\) that everything below is glued to.

I ran two kinds of exact computation:

- an exhaustive scan of every integer \(M\) from \(1\) to \(5\cdot 10^8\) on a GPU (ten times the paper’s sampled ceiling, and every cell, not a sample);
- a CPU scan with per-octave statistics out to \(\sim 4.5\cdot 10^7\), plus a backward generator that can produce a single \(T_{i,j}\) in time \(O(N)\), which I used to sample at fixed \(N\) out to \(N\approx 3\cdot 10^7\) (so \(M\) around \(10^{15}\)).

Three things seem stable enough to report.

1. **The average of \(d\) is a constant, about \(0.161\), at every scale I reached.** That matches the interior means in your Table 2. It is a secondary term in its own right. It also explains the average *entry* error in a long scan: because the entry error is essentially \(2d\sqrt{M}\), a scan to \(5\cdot 10^8\) must have mean entry error \(4800\) if the mean of \(d\) is \(0.161\). The GPU scan gave \(4801\). So that average is not evidence for or against a uniform bound; it is just the constant mean showing up again.

2. **The spread of \(d\) does not appear to level off.** The variance grows linearly in \(\log M\) over the whole range, with \(R^2 = 0.994\) on the octaves from \(2^8\) to \(2^{23}\), and the fixed-\(N\) samples continue the same straight line for another seven doublings. The GPU scan to \(5\cdot 10^8\) was not used to fit that line; its variance still lands on it. A bounded \(d\) would have required the RMS to freeze; instead it moved from \(0.258\) at \(M\le 10^5\) to \(0.309\) at \(M\le 5\cdot 10^8\).

3. **The record large and small values keep moving, by about the amount a Gaussian with that slowly growing variance would predict.** For the scan to \(5\cdot 10^8\) the model said the maximum should be about \(+1.85\); the computation gave \(+1.831\), at \(T_{162,\,35088} = 397{,}693{,}248\). The minimum was \(-1.401\), at \(T_{59,\,36671} = 430{,}182{,}720\). Both sit at very small but positive \(\alpha = i/N\), not on the axes. The two edges, followed out to \(M\sim 10^{13}\), stay inside \(\pm 1\). So the records seem to be a bulk statistical effect, slightly enhanced near the edge, rather than an edge-theorem leftover.

I want to be careful, as a novice, not to over-read this. A computation cannot tell a logarithm from a bound that is still creeping up extremely slowly. I am not claiming to disprove (54). What I *can* say is that over eight decades there is no sign of a plateau, the extrema are tracking \(c\log M\) rather than freezing, and they are nowhere near the \(M^{1/6}\) size of the proven envelope.

If that picture survives, the sharp statement might be a logarithmic step short of (54): the remainder looks like a Gaussian whose variance is a multiple of \(\log N\), so the entry error at the extrema would be \(O(N\log N)\) rather than \(O(N)\), and \(d/\sqrt{\log N}\) might have a limiting distribution. That would still be the same kind of improvement you point to on the Tchoukaillon edge — almost all the way from \(N^{4/3}\) down to \(N\) — with a log left over that the residue correlations in Lemma 8 perhaps do not cancel. In the \(5\cdot 10^8\) scan those correlations are nearly \(+1\) in the two edge \(\alpha\)-bins and about \(-0.46\) in the middle, which may be related.

I am copying this as a reader who liked the paper and went looking at the numbers, not as someone who can finish the argument. If any of the data or the programs would be useful to you, they are yours to use. If I have misunderstood the conjecture, I would be grateful to be told.

With thanks for the paper,

[Your name]
[Your email]
