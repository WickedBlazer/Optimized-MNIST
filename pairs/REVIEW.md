# Independent review of the isolated feature construction

## What the stencil proves

Write $d=I^+-I^-$ in raw uint8 intensity units, taking the difference after conversion to a signed type. For each of the 24 triples, the first endpoint has $d=(-1)^{j+k+l}$, the center has $d=0$, and the last endpoint has the opposite sign. The first and last intensities are 15 and 16 in some order, while the center is always 62. All support lies in rows and columns 2 through 25. At these sites two applications of the centered difference use only ordinary interior derivative rows. The two real-FFT endpoint columns receive no ink. Distinct triples, and each of the 35 potential additional singleton sites, are at Manhattan distance at least three from one another. All ink-weighted derivative products are therefore additive across these components. This absence of cross terms would not hold for arbitrary added ink.

At a triple endpoint of intensity $a$, the two pure second-derivative products both equal $-a^2/2$, while each mixed product equals $62a/4$. At the center the mixed product depends only on the sum $15+16$. First-derivative products vanish. Subtracting states gives the following changes in the three by two array before the FFT at every pixel,

$$
\Delta P=\frac{31}{2} d
\begin{pmatrix}
0&0\\
-1&1\\
1&-1
\end{pmatrix}.
$$

This factorization explains the special value 62. It matches $2(15+16)$, which makes the pure and mixed changes have equal magnitude. Summing columns or summing rows gives zero. For column frequency $u$ and row frequency $v$, the spatial transform of $d$ has factors
$$
\left(\sum_{j=0}^3(-e^{i\pi v/2})^j\right)
\left(\sum_{k=0}^2(-e^{i\pi u/3})^k\right)
(1-e^{i\pi u/9}).
$$
The first kills $v=0,1$, the second kills $u=1$, the third kills $u=0$. Therefore only $(u,v)=(2,2)$ among the nine sampled locations can contribute. The row and column cancellations in $\Delta P$ leave only features 53 and 54, with opposite signs. No assertion follows about discarded FFT frequencies. Independently, varying $l$ pairs opposite changes within each row and varying $j$ pairs them within each column, so the complete gray-level histogram of each row and each column is preserved.

At the surviving spatial frequency let $\alpha=2\pi(2/27+2/14)=82\pi/189$. Accounting for the start offset and the diagonal separation of the two endpoints yields
$$
\Delta T=-248\operatorname{Im}\{(1-i\sqrt3)e^{i\alpha}(1-e^{i\alpha})(1-e^{2\pi i/9})\}
=1984\sin(41\pi/189)\sin(\pi/9)\sin(4\pi/7)>0 .
$$
Here the horizontal three-term sum is $1-i\sqrt3$, and the expression inside braces has argument $-4\pi/7$. Numbers use the study's $9072/\sqrt3$ feature scale but retain raw intensity units. Divide by $255^2$ on unit ink.

## Independent checks

I reconstructed the two uint8 arrays for each key in the supplied 45-background table independently of the search code. I enumerated singleton sites in row-major order, using $(x+2y)\bmod 5=1$ for rows and columns 2 through 25 and excluding sites at distance at most two from any triple. I checked sorted rows and columns, geometry and the exact integer pre-FFT identity on all 90 images. For a second numerical route I grouped four times the derivative products by phase among 756th roots of unity, evaluated cosines using 45-decimal-place interval arithmetic, and recomputed all scores with Python modular integer powers. For zero-based indices $(u,v,b,r)$ and source position $(a,c,y,x)$, the phase index is $14ux+27vy+378bc+252ra$ modulo 756. The grouped sums use a final factor $1/(2\sqrt3)$. This is a high-precision cross-check, separate from any formal certificate.

* All 45 backgrounds are distinct and all unordered pairs arise. Sorting slopes in increasing order gives 3, 6, 7, 1, 0, 5, 8, 2, 4, 9.
* Every background gives the same 48 signed one-level changes. The measured $\Delta T$ is 416.7571060222379. All pre-FFT identities hold exactly in integer arithmetic. The ordinary floating-point FFT has a maximum observed mismatch of $7.28\times10^{-12}$ across the first 52 scaled outputs.
* The minimum winner gap among the 90 images is 14.0358590727 for the pair with key 10. The smallest ratio to the slope bound is 0.84499079 for key 79. Both calculations use raw intensity and the $2^{63}$ weight divisor.
* All 45 pairs keep the sign of $T$ unchanged. An isolated background pixel of value $p$ contributes $-p^2\sin\theta$ to $T$. The two states are better described by $T_0\pm t$ for a background-dependent midpoint and $t=\Delta T/2$. The background shifts the midpoint as well as other scores.

If $i$ wins at the higher endpoint and $j$ at the lower, their strict winner gaps satisfy
$$
0<g_++g_-\le(s_j^+-s_i^+)+(s_i^--s_j^-)=2t(\beta_j-\beta_i).
$$
This both orders the transition and bounds the smaller gap by $t(\beta_j-\beta_i)$. A fixed directed edit cannot realize both directions for a given pair. Reversing the edit reverses the endpoint comparison. The construction specifies endpoint winners, without excluding a third winner somewhere along an interpolation.

## Limits

The search chose a different background for each pair. Existence of strict, valid uint8 witnesses does not estimate a frequency on MNIST, establish typical margin size or imply that the same edit isolates the channel on ordinary handwriting. A different experiment is required on real digits. The result establishes the reach of one signed feature change after fixing all other retained coordinates within each pair. It gives no bound on the number of bits needed to store the whole model. The sign of $T$ stays fixed in every pair. The high sign information measured on canonical test 3s and 9s therefore cannot serve as a universal decision certificate.

## Additional interpolation check

On these specific witnesses a stronger numerical check addresses the possible intervening winner. At each endpoint I compared every outsider against **both** candidate labels. The smallest such difference was 1553.49591636 in raw units, for key 39. A certified lower bound of 1500 would suffice to extend the statement to every point of the real-valued pixel segment. Indeed, for $0\le r\le1$, the model is quadratic, giving
$$
s(I^-+r d)=(1-r)s^-+r s^+-r(1-r)s(d).
$$
The 48 sites of $d$ are isolated at Manhattan distance greater than two, so only the two pure products at each site are nonzero, each $-1/2$. Thus $|F_j(d)|\le96/\sqrt3$ and the magnitude of a pairwise score correction is at most $54\cdot 2\cdot 96/(4\sqrt3)<1497$. Every outsider then remains worse than either candidate, and the two candidate scores cross exactly once since their quadratic difference has opposite endpoint signs. The first 52 features agree at the endpoints and can vary along this interpolation.
