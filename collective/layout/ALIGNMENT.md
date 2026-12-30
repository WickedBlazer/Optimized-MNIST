# What if the same score errors fell on different rivals?

This is a **secondary diagnostic of fitted keys**. It does not predict a key’s performance before search. Let $T$ denote the ten teacher logits and $Z$ the ten fitted logits on one fixed image, both centered by subtracting their own class mean. Higher wins. For a positive common gain $a$, form $d=aZ-T$. The original fitted logits have the same winner as $T+d$.

Compare the observed accuracy to the fraction of assignments making the true label $y$ win in $T+\pi d$. Use all $10!$ permutations and, separately, the $9!$ permutations that keep $d_y$ fixed. Both preserve the multiset of residuals on each image, including their squared norm. The second comparison asks which **rival** receives each residual, with the movement of the truth held fixed. Its conditional expectation can go in either direction. These artificial logits usually cannot come from a single key shared across all images. The experiment diagnoses alignment with the teacher's competing classes. It is neither a randomization test of model training nor a new fitted classifier.

## The exact count

Assign residual $d_i$ to the truth. For every rival $j$, a remaining index $b$ is allowed if

$$
 T_j + d_b < T_y + d_i,
$$

or the scores tie and $y<j$. Sort donor indices by residual. The allowed sets for the nine rivals are prefixes of the same list after deleting index $i$. They are nested, including when some residuals tie. Let $n_1\le\dots\le n_9$ be their sizes. The number of valid assignments is exactly

$$
 C_i=\prod_{k=1}^9\max(0,n_k-k+1).
$$

Every earlier choice consumed a donor the current rival could also have used. Thus the two accuracy references are $\sum_i C_i/10!$ and $C_y/9!$. The C++ implementation counts distinct **indices**, even for equal residuals. It evaluates inequalities in double precision with the same tie convention as NumPy. A test directly enumerates all 3,628,800 permutations on each of two small fixtures, one with ties.

## Positive rescaling can matter

Changing $a$ leaves the actual winner unchanged, while the permutation uses $T-\pi T+a\pi Z$. For very large $a$, if $Z$ has distinct entries, the fully permuted accuracy tends to $1/10$. Preserving the true residual instead recovers the observed winner relative to the truth for sufficiently large $a$. Neither phenomenon implies a change in the classifier.

* **Forecast gain** uses the multiplier already in the locked prediction. No actual key adjusts it.
* **Unit norm** replaces $T$ and $Z$ by their respective unit vectors, with a zero vector retained as zero. This diagnostic is invariant to arbitrary positive temperatures of either model, even per image. It preserves the squared residual of the normalized inputs. Permuted outputs need not have unit norm. Normalization itself makes the residual direction depend on the teacher.
* **Least squares**, when provided, uses the common best multiplier on unlabeled rows per layout, as in the observed distortion calculation. It is a descriptive fit. Intervals condition on the estimated multiplier.

The report separates intervals over matched seeds, keeping the images fixed, and intervals over images or writers, keeping the seeds fixed. Resampling is unnecessary for the permutation expectation. A positive accuracy difference means the actual assignments outperform the corresponding permutation average. Do not infer a general geometric advantage if the sign depends sensitively on normalization.

## Replay

The [kernel](alignment.cpp) uses a C++17 compiler and a single thread. The [Python interface](alignment.py) accepts unscaled positive-is-better logits. Its two synthetic fixtures and invariant checks run without any image data.

~~~sh
python -m unittest collective.layout.test_alignment
~~~
