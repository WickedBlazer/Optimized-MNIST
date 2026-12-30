# Defending the result at a blackboard

**Start by drawing a 9.** Put a transparent sheet of alternating diagonal stripes over it. Run a short probe across the ink in the down-left direction. A strip of uniform ink barely changes the reading. An edge cutting across the probe gives a large change. Square the change. Credit it to 3 in the orange stripes and to 9 in the green ones, with a smooth fade to zero at each boundary. Add up the signed contributions. You now have a good approximation to the signal controlled by the last two characters.

There is a reason to try this construction on MNIST. The benchmark aligns digits by center of mass and normalizes their size. A fixed position on the sheet therefore has statistical meaning. Without alignment the stripes could favor either class for the same stroke.

![Mean signed contributions and forecast of the class contrast](phase.png)

## What the microscopic calculation keeps

The difference operator $D=D_y-D_x$ uses row and column differences. At an interior pixel,

$$ DI=\tfrac12(I_{y+1,x}-I_{y-1,x}-I_{y,x+1}+I_{y,x-1}). $$

For $I_x=0.4$, $I_y=-0.4$ the squared response is $0.64$. With $I_y=+0.4$ instead it is zero. Both pixels have the same total gradient energy $0.32$. This is why an ink-location model or a plain edge-density model can miss the measurement. The missing term is $-2 I_x I_y$.

Write $v=(-1,1)$ in column-row coordinates. The pixel contributes $v^\top(\nabla I\nabla I^\top)v$ before spatial weighting. Reversing dark and light locally leaves the square unchanged. Rotating an edge by a right angle generally changes it. This is the same local matrix used in classical vision to study how a small displacement changes an image. Here we use a signed spatial window.

If handwriting looks like thin strips of ink, the gradient points approximately normal to a stroke. Across one strip of width scale $\epsilon$, each derivative grows as $1/\epsilon$ and the integration region shrinks as $\epsilon$. The integrated square therefore grows as $1/\epsilon$ at fixed peak intensity. Denser ink counts quadratically. A normal parallel to $v$ contributes most, one perpendicular to $v$ least. Curvature can matter by changing the sequence of normals. A loop contributes through its local edges. This model has no explicit topological variable telling it whether the loop closes.

For a smooth, well separated strip the leading integral is in the note. The continuum expression fails as a literal description when the pen is only a few pixels wide. The exact finite-difference identity on page 2 is more useful. Moving the two derivatives past the slowly changing sine costs a second difference of that sine in the interior. Edges of the image need a separate correction. We measured both. The resulting first-gradient estimate has 4.65% relative RMS error on the audit 3s and 9s.

### What the two classes actually do

The mean of $G=-\sum h(DI)^2$ was $+5.93$ on 3s and $-7.29$ on 9s. The decomposition below splits each digit at successive zeros of the sine. The band index is $\lfloor\theta/\pi\rfloor$, with $\theta=2\pi(x/27+y/14)$. Entries are **signed contributions** averaged over each class.

| Band | 3 | 9 | 3 minus 9 |
|---|---:|---:|---:|
| 0 | −0.00 | 0.00 | −0.00 |
| 1 | 3.87 | 0.65 | 3.22 |
| 2 | −5.42 | −8.63 | 3.21 |
| 3 | 9.79 | 3.42 | 6.37 |
| 4 | −2.30 | −2.82 | 0.51 |
| 5 | 0.00 | 0.09 | −0.09 |

The 3 has more energy in positive band 3, especially at the rightward bend and lower-left arc. The 9 has more in negative band 2 on its upper loop. Both differences push in the same direction. This is a class-average reading of the maps. It need not describe every handwriting style.

## Why a string of characters can do this

Take the last two bytes of the short program, ASCII 118 and 126. For each class $k$ the machine raises them to power $11+k$ and keeps the signed low 64 bits. Dividing by $2^{63}$ makes the scale readable. A single character picks ten related coefficients from a fixed table. There is no special geometric meaning in the shape of the glyph “v”. The geometry becomes visible **after** expanding the columns and taking their difference.

| Class | Coefficient on feature 53 | Coefficient on feature 54 | Difference $\beta$ |
|---|---:|---:|---:|
| 3 | +0.31759 | −0.94971 | −1.26730 |
| 9 | −0.32885 | +0.92913 | +1.25798 |

The pair of features is $M-T,M+T$. The shared portion multiplies the sum of the columns and $T$ multiplies their difference. In the same units, feature 52 is $-2M$. You can compute the rest of each score, $R_k$, using only the first 52 features. In particular,

$$s_9-s_3=(R_9-R_3)+2.525279\,T.$$

Positive favors 3 because the program minimizes its scores. The two slopes are the smallest and largest of all ten. At fixed residuals, increasing $T$ can never dislodge an already winning 3. It can never bring a losing 9 into first place. A negative change does the reverse. Swapping the bytes reverses this channel in every score. Replacing just one byte usually changes the shared component too.

This explains a job done by the chosen bytes. It does not reconstruct the author's search or prove that optimizing this pair contrast was the objective. Of 9,025 printable endings, 76 have a larger slope gap. The uniquely best ending in the supplied test-set exercise optimizes a more complicated tradeoff over all ten classes and the common component.

## A worked intervention

![Two displacements of a selected 9](two-moves.png)

Use canonical training image **195**, indexed from zero. This illustration was chosen after exploration. We took the first development 3 or 9 initially correct, retaining all ink under both shifts, with both the scalar intervention and the full image preserving the label on the left and producing its opposite on the right. Only **24 of 8,097** development 3s and 9s qualified. The aggregate test uses all 3,983 audit 3s and 9s.

1. The original $T$ is $-9.16729$. Its pairwise margin $s_9-s_3$ is $-24.06006$, hence the residual gap is about $-0.91010$. The 9 wins until $T$ rises to approximately $0.36039$. This is also the first crossing against any of the nine rivals for this image.
2. Store the sine and cosine measurements of the same edge field as a single complex number, $V=0.70603-8.98142i$. From the original image alone, predict the new $T$ by taking the imaginary part of $e^{i\phi} V$. The two shifts both have length $\sqrt{20}$ pixels.
3. Two down and four left give phase $-0.03324$ radians. The estimate is $-9.000$ and the measured value is $-8.779$. Substituting that measurement into the original scores gives a margin of $-23.079$. The 9 stays.
4. Two down and four right give phase $1.82844$ radians. The estimate is $+2.971$ and the measured value is $+3.241$. Substituting the latter gives a margin of $+7.275$. All ten scores are checked. Class 3 now has the lowest score at $-57.986$, compared with $-50.711$ for 9 and $-50.365$ for 5.

In this example moving the whole image gives the same two winners, with quite different margins of $-62.670$ and $+49.878$. Across the audit set the distinction is critical. On the right, 1,462 ten-way winners change when only $T$ is replaced. With the whole image shifted, 1,088 of the true 3s become 8s and 1,322 of the true 9s become 7s. A nearly total reversal of the **ranking** of one channel has a very different meaning from an exchange of two predicted classes.

### Why test a local edit too?

The Fourier shift theorem holds for all translated interior fields. We wanted evidence that **this particular approximation to the field** predicts a local intervention that does not simply translate it. We reflected the most energetic interior square horizontally. This reuses all its pixel values but changes orientation, positions and seams. A tempting shortcut was to evaluate the sinusoid just at the patch center, flip the sign of the gradient cross term and keep the trace fixed. For width seven, this produced roughly 83% relative RMS error on an exploratory development subset. The field varies across a patch and the edit changes seam energy.

Recompute the gradient squares at all affected pixels and keep the spatial weights. The relative error of the change falls to 2.32% on the audit set. For the predicted ten-way changes we applied the product approximation to all second derivatives and added its change to the original exact scores. This needs both the original scores and the edited pixels. On images with changed winners it recovered 1,009 of 1,027 new winners. Using only the edited surrogate recovered 909. These are tests of the classifier's computation. We did not measure how humans read the edited digits.

## What the statistical mechanics analogy buys you

For an isolated score comparison you can replace an enormous number of pixel interactions by a few observables. But which observable is sufficient depends on the question. For the instantaneous contribution of the last pair, $M,T$ are exact. To predict what happens when the image moves, the cosine companion usually matters. For an edit to a specific stroke you need information about that stroke. A scalar can be useful at equilibrium and insufficient for predicting a perturbation.

The exact classifier treats $T$ like a control variable. Draw ten straight lines $R_k+\beta_k q$ on a board. The lowest line is the predicted digit. Given the present winner, the left and right intersections that first dethrone it bound an interval of acceptable reconstructions. You may throw away any precision that leaves $q$ inside the interval. Keeping the original scalar exactly is unnecessary for that decision.

- **Raw image.** A 28 by 28 eight-bit array uses 6,272 bits in that format. This says nothing by itself about its entropy.
- **Label information.** On the canonical test 3/9 subset, the sign has 0.819 bits of empirical mutual information with the label. The value is a plug-in estimate for that binary task.
- **Intermediate code.** One bit selects one of two development means, −4.310 or +4.278 for $G$. Four bits select 16. The latter retained 19,946 decisions on 20,000 audit images. Zeroing the channel retained 19,293. Thus the extra fidelity over a strong residual baseline is 653 decisions net.
- **Exact replay.** An audit-specific ordered quantizer of exact $T$ needs 22 scalar cells. Five fixed-length bits index them. You still need to store the thresholds and representatives. The development set needed 35 cells. We did not fit the 22-cell quantizer on development or claim it generalizes.
- **Parameters and computation.** The 54 ASCII bytes cost 432 stored bits. The full 147-byte source additionally describes the feature extractor, the exponent rule and the minimization, assuming Python and NumPy. Neither byte count pays for library implementations, the inference work or the original search. The residual still needs other exact contributions. We have not produced a four-bit classifier.

## Five questions a skeptical researcher should ask

**1. Isn't your main result just the Fourier shift theorem?**

The rotation law itself is standard. It says nothing about which digits concentrate at which phase, whether a first-gradient surrogate predicts a second-derivative measurement, how badly the finite frame breaks the prediction, or whether the margin crosses zero. Those are the measured parts. Related models have already used phase compensation. The contribution here is a quantitative case study of these particular bytes.

**2. Why couldn't ordinary edge density, with a more favorable phase, do the same thing?**

We gave direction-free edge energy a post-audit phase search over 360 angles using only development labels for selection. Its audit AUC rose from .851 to .892 at the same frequency. Squared ink reached .865. The unadjusted directional measurement achieved .9965. This controls for phase within one frequency. It does not exclude other features or a richer position-only model.

**3. Could you have picked a dramatic pair of shifts and ignored the failures?**

We selected the pair during development, committed the audit protocol before looking at the last 20,000 images and reported all 45 shifts in a rectangle. The largest AUC miss was .0425 at two down and zero across. On the right, even simply multiplying the sine measurement by a negative cosine reverses rankings. The full rotation matters more for predicting individual magnitudes, reducing relative RMS error from 82.5% to 14.1%. On the left the simple rule was slightly better.

**4. If the approximation is this accurate, can a calibration curve make it exact?**

A nondecreasing scalar calibration cannot keep all winners here. Image 46724 has smaller $G$ than image 53612, but its admissible reconstruction must lie above approximately −5.315, while the second must lie below approximately −5.641. More bits cannot repair this ordering conflict. Additional side information could.

**5. Does this qualify as independent evidence or a new compression law?**

The audit was withheld from our exploratory choices. It may have been used by the original optimizer. Images may share writers. An independent implementation detects programming mistakes, not selection bias. The finite-sample interval result concerns one particular scalar with residual scores available. No universal lower bound on MNIST model size follows.

## Assessment

**Category 3 — suitable for a short technical article.** The combination of a signed edge measurement, a forecast from the original image and a sample-specific precision limit is worth sharing. The strongest objection is that standard Fourier analysis and known gradient descriptors already suggest much of the explanation. The value is in how tightly it connects to observed decisions, including where it fails. A broader research-paper claim would require more independent evidence. A focused next test would freeze the phase model and vary the registration rule on writer-disjoint images, if writer identities become available.
