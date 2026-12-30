# What a rotation changes, and what the forecast can miss

These are secondary checks. The locked rotations, byte counts and score forecasts in [the prospective experiment](PLAN.md) are unchanged. All tests below use synthetic inputs or the locked predictions. Run from the repository root with the study dependencies installed.

## A signed permutation and cheaper syntax

Put $t_0+t_1+t_2=0$ and cycle subscripts modulo three. The rotation used in the search is

$$
 (R_\theta t)_j=\cos(\theta)t_j+(\sin(\theta)/\sqrt 3)(t_{j+1}-t_{j-1}).
$$

Substituting $t_{j-1}=-t_j-t_{j+1}$ gives $(\cos\theta+d)t_j+2dt_{j+1}$ for $d=\sin\theta/\sqrt3$. Two angles simplify further.

* At $30^\circ$, use $(t_j-t_{j-1})/\sqrt3$.
* At $60^\circ$, use $-t_{j-1}$. Thus layouts separated by 60 degrees are a sign reversal of all eight changed triples followed by a cyclic permutation. Reorder each of their three free readout characters to absorb the permutation. The grid contains the pairs 0/60, 20/80 and 40/100. Their unrestricted spans, widths and counts of maps agree. With a sign-symmetric alphabet, these would give the same finite score-map family as well. The actual alphabet lacks that symmetry. Search order can still affect a comparison at a fixed budget.

For an unrotated repeat of axes $i,j,i$, arrange the three characters so the slots $i,j$ retain their phases and the omitted slot copies phase $i$. A single strided assignment handles the eight triples. No extra storage is needed for the permutation because the letters already appear in their new order. These changes give the following upper bounds on executable source size.

| Layout | Common renderer | Locked direct | Additional renderer |
|---|---:|---:|---:|
| Original | 276 | 154 | 154 |
| Unrotated repetition | 276 | 205 | 175–176 |
| 60° | 276 | 255 | 187 |
| 30° | 276 | 255 | 214 |
| 30° repetition | 276 | 268 | 227 |
| Other rotations | 276 | 255–256 | 244–246 |

[compact.py](compact.py) executes every renderer on 18 synthetic images and four 57-character strings including single quotes and spaces. In this environment all winners agreed and the largest ten-score discrepancy after scaling by $2^{-63}$ was $9.10\times10^{-13}$. Equality is algebraic. Floating-point accumulation at a near-tie can change the winner. These are feasible implementations, with no optimality claim. Weight-only storage remains 57 bytes for all.

~~~sh
python -m collective.layout.compact
~~~

## A converged approximation can miss the distribution

The finite-temperature cavity model matches moments locally. Its convergence statistic is the disagreement in local means. Consider two coefficients in $\{-1,+1\}$, target $(1,-1)$ and the matrix

$$
 H=\begin{pmatrix}1&0.9\\0.9&1\end{pmatrix}.
$$

With energy $(x-a)^T H (x-a)/(a^T H a)$ the four states have energies $20,4,0,20$. At inverse temperature one the exact expected energy is

$$
 \frac{40e^{-20}+4e^{-4}}{1+2e^{-20}+e^{-4}}=0.0719449\ldots
$$

The same approximation as the layout forecast, applied to this toy problem with tolerance $10^{-8}$, reports a mean discrepancy below $6\times10^{-9}$ and a predicted energy near $10^{-6}$. The example separates convergence of the iteration from accuracy of the resulting model. It gives no estimate of the approximation error on digits. The fitted keys also undergo optimization and selection, a different process from equilibrium sampling.

~~~sh
python -m collective.layout.cavity_example
~~~

## How different are the locked forecasts?

Across the 19 layouts, locked ranks for margin crossings and expected squared distortion have Spearman correlation 0.909. They give opposite directions in only 20 of the 171 pairs. Seven of those involve `r000_020`, which moves from third by distortion to tenth by crossings. That one layout contributes 49 of the 104 squared rank-displacement units between the predictors. Excluding one layout at a time is therefore a useful sensitivity check.

The 20° and 30° equilateral forecasts differ in error by less than one part per million. Two of four shared Sobol scrambles prefer each. Two further pairs reverse at least once among these scrambles. The locked ranking uses their original average. A bootstrap of seeds and writers reflects neither integration uncertainty nor model misspecification.
