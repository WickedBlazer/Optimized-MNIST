# Why do the letters cooperate?

Swapping two weights on identical features leaves the score unchanged. This is an exact property of the code. A second phenomenon depends on handwriting. Several features may change together when someone writes the same digit at a different slant. One part of the key can offset a change made by another. This is testable even when every letter in the original string is hidden.

## Start with one contest

Let $x$ be one image's feature vector, divided by its Euclidean norm. The normalization is positive on the data, so winners stay the same. Let $W$ have one row per character, with ten entries given by its signed powers divided by $2^{63}$. For a true digit $i$ and rival $j$, put $d=W_{:j}-W_{:i}$. The margin $M=x^Td$ is positive when $i$ beats $j$.

We first estimate only the conditional mean $\mu_i$ and covariance $\Sigma_i$ of $x$ on training rows 0–39,999. Now hide a letter in slot $h$. Suppose the candidate gives that slot a gap weight $u$. Set $d_h=0$ in the rest of the calculation. The first two moments of the completed margin are exactly

$$
 m(u)=\mu_i^T d+u\mu_{ih},\qquad
 v(u)=d^T\Sigma_i d+2u(\Sigma_i d)_h+u^2\Sigma_{i,hh}.
$$

The term $2u(\Sigma_i d)_h$ depends on the other letters. It can be negative. A character that looks noisy on its own can **decrease** the total variance. At fixed $m>0$ a lower variance helps under a normal model. At $m<0$ it can hurt. So a single rule such as “prefer noise cancellation” is insufficient.

For every candidate compute these moments for 90 ordered pairs. The approximation is to treat each scalar margin as Gaussian and choose the candidate minimizing

$$
 L(W)=\frac1{10}\sum_i\sum_{j\ne i} \Phi(-m_{ij}/\sqrt{v_{ij}}).
$$

This is the expected number of rivals ahead of the correct class, under equal class weighting. Linearity of expectation handles dependent rivals. Counting a mistake once when several rivals win would require their joint distribution. The unrestricted numerical implementation uses a variance floor of $10^{-24}$, giving half credit to a point mass at zero.

### A conditional prediction, with controls

Mask each slot in turn in the two public programs. The other slots are given. Search the 95 printable letters, with a deterministic first-index tie rule. See [masked.json](masked.json) for the predicted strings and individual ranks. Slots in JSON fields named `mask0` start at zero.

| Model for variation | Cranmer, out of 57 | Solstice, out of 54 |
|---|---:|---:|
| Cancel the average centered scores without digit-specific comparisons | 7 | 4 |
| Wrong digit labels, cyclic permutation of means and covariances | 0 | 0 |
| Separate variance for each slot | 27 | 24 |
| Preserve covariance within each frequency | 29 | 25 |
| Share just two measures of gradient orientation across frequencies | 39 | 36 |
| Share width, height and second spatial moments | 40 | 39 |
| Six principal directions per class, restore residual diagonal | 47 | 45 |
| Six principal directions per class, restore all within-frequency blocks | 48 | 46 |
| All class covariances | 50 | 44 |

For a descriptor vector $z$ we fit the linear regression of $x$ on $z$ separately within each class. Keep the covariance of the fitted component and add the within-frequency blocks of the residual covariance. This gives a positive semidefinite model with all original diagonal blocks. Equivalently the shared covariance is $C_{xz} C_{zz}^+ C_{zx}$. [geometry.py](geometry.py) lists all 13 descriptors. The two orientation statistics are the traceless structure tensor divided by gradient energy. Height and width use the extent of nonzero rows and columns. Random projections of the measured features can also explain a large fraction of the effect. The matched comparisons are in `random_controls`. Six principal directions plus a restored diagonal do **not** give a rank-six covariance. The diagonal approximation can break linear identities, so we also restore the entire diagonal blocks.

### What happens when the string is less visible?

We blanked one whole six-letter group, tried three starts of greedy coordinate descent, and repeated for all nine full groups in each model. The full moment criterion recovers 44/108 individual bytes. Hiding six positions dispersed across the key instead gives 71/108. With 27 of the first 54 hidden, six masks per program, it recovers 56/324. We never read the hidden characters during the repair. Only the six-at-once frequency challenge was the initial pilot. The [protocol](PROTOCOL.md) distinguishes development from the additional QMNIST test.

Every original character was chosen as part of a good classifier. A loss can guess some by conditional optimization even if it has nothing to say about how the authors found them. See the [20 independent refits](refit/README.md), [targeted disconnections](refit/disconnect.json) and [normalization controls](strokes/NORMALIZATION.md). In particular, the full moment criterion recovered 497/540 letters in ten fresh power strings. Breaking only the omitted slot's own connections outside its frequency gave 341/540. Reassigning the character table by permuting the ten digits independently for each symbol also left the main phenomenon intact. Recovering hidden letters with most of the answer supplied cannot by itself explain why the photographs of a digit are recognized.

## Put the proposed cancellation to a direct test

Define a block $g$ to be all six measurements of a single frequency, with a final block of three for Cranmer. Write $M_g=x_g^T d_g$ and $C_{gh}=\operatorname{Cov}(M_g,M_h\mid i)$. For a partition $S,S^c$, take one independent example of the same true digit for each side. Keep their original scales. Every within-block distribution, and every relation between the three phases, stays intact. In expectation, the change in margin variance is exactly

$$
 \Delta v(S)=-2\sum_{g\in S,h\notin S} C_{gh}.
$$

All terms linking opposite sides disappear. Means stay fixed. Only the map from this new variance to the probability of losing uses the Gaussian approximation. We enumerate all $2^{K-1}-1$ nontrivial unordered partitions and compare forecasts to held-out changes, with no additional letter search. To read row $r$ of the JSON list `all`, write $r+1$ in binary. Bit zero selects the first frequency. The last frequency always belongs to the complementary set. Both orders of donors are scored. Each list row contains balanced mean rival count and ordinary accuracy.

[Our implementation](cuts.py) averages four independent within-class permutations and uses both mixtures of each donor pair. An additional [exact calculation](generative/donors.py) averages over **all** ordered donor pairs in each class using sorted gap contributions. For every left contribution $u$, count right contributions below $-u$. Ties do not outrank the digit. Both schemes include self-pairs. The many cuts share data, so the reported rank correlations describe a finite set of interventions, without a p-value treating cuts as independent. These hybrids are internal model states. The experiment does not guarantee that any particular hybrid has a corresponding image.

A more compressed description assigns one signed weight to each pair of groups. For each class pair put $p(v)=\Phi(-m/\sqrt v)$, $v_0=\sum C_{gh}$ and $v_1=\operatorname{tr} C$. Replace $p$ by the line through its values at $v_0,v_1$. If these are equal use the derivative. Multiply each $-2C_{gh}$ by that slope, average over the ten true classes and sum over their rivals. The sum of the resulting edge weights across a cut estimates the increase in rival count. This is the `graph` predictor. It can extrapolate outside $[v_0,v_1]$. Its success cannot prove that all pairwise relationships in handwriting are linear.

The `size` baseline counts groups on the smaller side. The `energy` baseline adds their individual conditional margin variances over all 90 comparisons. The `noise` baseline models a replacement as independent additive noise with twice this variance, separately for each margin. For equally sized sides we average the two predictions. For a constant predictor within a size the correlation is undefined.

## Train without retaining the images

After estimating the moments, train a new 54-character string. No original key, saved teacher scores, simulated examples or donor pairs enter the search. Use 93 characters needing no escaping inside a Python double-quoted literal. This is a construction experiment at fixed source cost. Storing the fitted statistics for use during training is separate from the eventual 54 characters.

To obtain smoother derivatives, use the expected hinge penalty for target margin $a=0.22$ and independent noise standard deviation $0.015$. For one class pair put $s^2=d^T\Sigma_i d+0.015^2$, $t=(a-\mu_i^T d)/s$, $r=\Sigma_i d/s$. Integrating over a scalar normal gives

$$
 \ell=s[t\Phi(t)+\varphi(t)],\quad
 \nabla_d\ell=-\Phi(t)\mu_i+\varphi(t)r,
$$
$$
 \nabla^2_d\ell=\frac{\varphi(t)}s\left[\Sigma_i-rr^T+
 (\mu_i+tr)(\mu_i+tr)^T\right].
$$

Here $\varphi$ is the standard normal density. [synthesize.py](synthesize.py) minimizes the sum plus a small ridge for an unrestricted starting solution. It uses this curvature to search for discrete weights with heat-bath updates. A temporary bias is removed in successive stages. The final keys contain no free bias. All candidates are evaluated by the integrated loss. Twenty-four random starts and seventy refinement rounds are used per fit. Tests differentiate the formulas numerically. The output is a heuristic local solution, with no global optimality guarantee.

The two main conditions give the optimizer either the full class covariances or their block diagonals. If within-class dependencies help, the full model should do better on real digits, and the independent model should do better on independent frequency blocks. Compare all ten paired seeds. The independent samples use different examples of the same digit, so they need the true labels to create. They are unsuitable as a deployment preprocessor.

### Where the correlations could come from

Consider a small random displacement field $u$ on a digit. First order intensity changes are $\delta I(p)=\nabla I(p)^T u(p)$ up to a global sign. Let $G$ be the matrix of pixel gradients, $K$ the spatial covariance of either of two independent displacement components, and $J$ the Jacobian of the unit-normalized feature vector with respect to pixels. Then

$$
 \operatorname{Cov}(\delta x)=J\,[K\odot(GG^T)]\,J^T.
$$

A coherent displacement brightens one side of a stroke and darkens the other. The gradient dot product retains the sign. The [local model](generative/README.md) supplies only cross-frequency correlations from three prototypes per class, preserving measured means and within-frequency covariances. [motion_fit.py](motion_fit.py) also trains whole strings using this estimate and a control shifting prototype classes cyclically. This is a deliberately stronger challenge than conditional completion.

## Real changes to strokes

For opposite geometric changes of a given image write $z_g$ for half the change in block $g$'s ten scores, after centering across digits. The total squared change is proportional to the sum over all pairwise squared margin changes. With independently chosen fair signs $\epsilon_g$ the energy $\mathbb E\|\sum_g\epsilon_g z_g\|^2=\sum_g\|z_g\|^2$ exactly. Compare

$$
 R=\frac{\sum_{\rm images}\|\sum_g z_g\|^2}
          {\sum_{\rm images}\sum_g\|z_g\|^2}.
$$

A value below one means that cross terms reduce the combined score variation. This ratio measures sensitivity. Accuracy can respond differently, since only some directions affect close rivals. [deform.py](deform.py) also measures both endpoint accuracies and eight matched random sign mixtures. It checks unit-normalized endpoints, one common scale for each pair and raw values. The sign mixtures are controls on the representation. The endpoints are real pixel transformations. No claim is made that every edit preserves the human label.
