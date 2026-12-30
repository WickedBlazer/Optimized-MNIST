# Can we tell which layout will win before fitting it?

Read [the prospective protocol](PLAN.md) and [the original issue](https://github.com/WickedBlazer/Optimized-MNIST/issues/2) first. The 19 forecasts in [predictions.json](predictions.json) were [committed before the paired search](https://github.com/WickedBlazer/Optimized-MNIST/commit/926504d7339e7511bab603d8df76fb17b6708e59). They use an unrestricted real teacher and validation labels. Matching computed weights to that teacher by searching the 57-letter strings comes afterward. No additional QMNIST information is needed for prediction.

## What changes when a phase is repeated?

The original three slots at a nonzero odd frequency are projections onto unit directions separated by 120°. Their sum is zero. Two suffice for the **linear span**. All our layouts keep three slots and the same 93-character alphabet. A repetition leaves two distinct directions. An equilateral rotation changes their relation to the observations. The three phases maximize the minimum attainable width in a single class-pair comparison under this normalization. [The earlier proof](../../redundancy/README.md) gives a factor of two over repetition.

There is also an exact finite count. A contrast involving class 0 alone distinguishes all nonconstant triples, because every ordered nonzero difference between character weights in this contrast is unique. This gives $n^3-n+1$ distinct maps with three phases versus $n^2(n+1)/2$ with repetition. The second count uses the unordered sum on the repeated axis and one coefficient on the other. With eight rotated blocks at $n=93$ the difference is 7.875 bits in the log-count of score functions. [The certificate](../layout_fit/PROBE.md) verifies that these counts multiply on actual inputs. Winning labels and typical errors have no such counting formula here. Neither this count nor the width can distinguish the rotations of a given shape.

## The distribution used for the prediction

All columns of the teacher and model are scores for the same digits. In this subsection we reverse the usual signs, so larger logits win. Center the ten logits in a nine-dimensional orthonormal Helmert basis $B$ with $BB^T=I$. Give a normalized canonical row $x$ the new coordinates $xA$ and put $M=A\otimes I_9$. The vectorized teacher in the new coordinates is $a$. Project away the input null directions in the eight phase planes before using the pseudoinverse. The implementation verifies equality of teacher logits on all validation rows.

Let $t_i$ be the ten-vector of unscaled teacher logits for row $i$, and $p_i=\operatorname{softmax}(t_i/1.8)$. Use the class Fisher metric on the training rows, without a global temperature factor that cancels,

$$
 H=\frac1N\sum_i (x_i^Tx_i)\otimes
 B\big(\mathrm{diag}(p_i)-p_i p_i^T\big)B^T,
 \qquad J=\frac{2M^THM}{a^T M^THM a}.
$$

The lifted teacher is divided by 15 before vectorization. Each of the 57 sites can take 93 known nine-vectors, the negatives of the normalized power table in the same basis. Define a model over the concatenated vector $w$ of all these choices by

$$
 P_\beta(w)\propto\exp\big[-\tfrac\beta2(w-a)^T J(w-a)\big].
$$

This is a proposed distribution of good strings. The search actually picks a best candidate from many starts, changes its objective and improves discrete hits. The model is neither a derivation of this optimizer's output law nor a rigorous lower bound on the attainable error.

### How the finite table enters

We use a Gaussian approximation with a precision $L_j$ and natural parameter $h_j$ at each site. The global covariance and mean satisfy

$$
 S=(\beta J+\mathrm{blockdiag}(L_j))^{-1},\qquad
 m=S(\beta Ja+h).
$$

Remove a site's own Gaussian approximation from its marginal. Writing $U_j=S_{jj}^{-1}$, the resulting precision is $C_j=U_j-L_j$, with parameter $d_j=U_j m_j-h_j$. Evaluate all 93 symbols $c$ exactly against this quadratic potential,

$$
 p_j(c)\propto\exp(d_j^Tc-c^TC_jc/2).
$$

Let $u_j,V_j$ be their weighted mean and covariance, with $10^{-7}I$ added to the latter for numerical stability. Dampen each update toward $L_j=V_j^{-1}-C_j$ and $h_j=V_j^{-1}u_j-d_j$. [forecast.py](forecast.py) initializes all sites from the uniform book and continues over inverse temperatures 80, 175, 350, 550, 725, 850. Its convergence statistic is the normalized RMS discrepancy in means. It does not check accuracy of the distribution. [A two-site example](NOTES.md) shows how far the approximation can miss even at a small residual.

The diagnostic `entropy` is the sum of categorical entropies minus half the log determinant dependence term $\sum_j\log|S_{jj}|-\log|S|$, divided by 57 and expressed in bits. It estimates available mass at a chosen temperature under the approximation. It is separate from source length, log-count of distinct maps and label information. It does not enter the primary prediction. The cavity procedure is adapted from [Kumoi's finite-choice study](https://github.com/moiku/short-key-classifiers/blob/bfc67030111d11d72a605e57099f171bd702184d/experiments/theory01/finite_choice.py). The experiments and assumptions differ.

## From score variation to errors

Projecting $m,S$ to a validation image gives a class-contrast mean $u_i$ and covariance $V_i$. Choose one positive scalar $g$ per layout minimizing

$$
 D(g)=\frac1n\sum_i\left(\|t_i^T B^T-g u_i\|^2 +g^2\operatorname{tr} V_i\right).
$$

The primary distortion ranking uses $D(g)$. This is squared centered-logit error summed over digit coordinates and averaged over rows. The scalar-noise baseline adds independent centered Gaussian fluctuations of variance $D/9$ before projection. A second baseline uses the corresponding per-image squared error divided by nine. In both cases integrate over the common true-digit noise by 64-node Gauss–Hermite quadrature, multiplying conditional rival probabilities. Scalar-noise error is monotone in noise on individually correct rows. That need not hold on rows the teacher already misclassifies.

The primary margin forecast keeps all correlations and the mean bias. For true class $y$, map back into the nine differences against it with rows $B_{:y}^T-B_{:j}^T$. Integrate the probability of any negative component in the resulting nine-dimensional Gaussian. Use four scrambled Sobol sequences of 256 draws, with fixed independent coordinate sign reflections per row. Record each estimate and their average. A common positive gain cannot change this probability. The closest two equilateral forecasts are separated by less than one part per million and the four scrambles split their preference evenly.

## What the test compares

Use **all ten seeds** per layout. [The fitter](../layout_fit/README.md) uses one shared real teacher and a canonical normalization, so a repeated layout cannot change the reference by implicitly changing a ridge penalty or input scale. Final accuracy is measured on **raw labels** against the discrete string. The two earlier search stages are retained as diagnostics. We print every program at a common byte cost and count two shorter implementations. See also [simpler formulas at special angles](NOTES.md). The core test is the rank correlation of the forecast with the mean of ten errors, over all 19 deliberately selected layouts. The seven equilateral and twelve repeated-axis rankings are separately informative.

For each of the 171 pairs the CSV reports the mean error of A minus B, the paired differences by seed and by row or writer, and the direction relative to each locked ranking. Tied forecasts are separate. The primary paired interval resamples ten seeds and data clusters independently, using their Cartesian product. Writers are sampled uniformly with replacement and each draw is weighted by its number of images. The same resampled indices apply to every layout. On the validation set each row is its own cluster. With 3,000 draws this provides a descriptive sensitivity range. Cluster and seed t intervals each condition on the other dimension. The crossed procedure can be conservative when the interaction term dominates. Rank ranges under resampling are especially sensitive to ties. They are not calibrated confidence intervals for an unobserved true order. No inference treats these 19 designs as a random sample of possible programs. No multiple-testing correction was used. For `first_fraction`, all empirical ties for best count.

The margin and distortion forecasts disagree on only 20 pairs. Seven involve a single design. We show the change in rank advantage when dropping each individual layout and mark pairs whose order depends on the numerical scramble. These are secondary robustness checks. The entire layout family, common budget and primary scoring rule remain as registered.

## A diagnostic after fitting

For each image compare a fitted key's centered logit vector to its teacher. Permute the ten residuals over digits, or permute only the nine rival residuals while fixing the true class's component. Both maintain the realized squared residual size. For each possible residual on the true class, the rivals' acceptable sets of remaining residuals are nested when ordered by threshold. With $N_k$ acceptable donors at the $k$th step, the number of successful assignments is the product of $\max(0,N_k-k+1)$ for $k=1,\dots,9$. The implementation respects first-index tie breaking and is tested against all $10!$ permutations on toy rows.

[alignment.py](alignment.py) uses the predicted scale, a least-squares scale based on the fitted logits, and unit length per image. These can give different answers. A classifier's logit scale is partly arbitrary. Permuting even a unit-normalized residual does not preserve the norm of the resulting logits. This diagnostic tests the allocation of error at a particular scale. It cannot establish a learned mechanism by itself.
