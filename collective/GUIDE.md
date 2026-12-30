# How to explain the result at a blackboard

Start with two questions. Can you tell what a classifier will do to any digit? Can you tell what it would do if you erased its second weight? In this model you can answer the first and still have two incompatible answers to the second.

## Draw the 7 first

![Two possible implementations of the same function, before and after deleting the second letter](twins.png)

This is Solstice's 147-byte variant of Miles Cranmer's program. Its 54 letters pick **54 vectors** out of a shared menu. There are ten numbers in a vector, one for each digit. The number you multiply that vector by is an image feature. The program adds the vectors after multiplying them by those features. It predicts the digit with the smallest total.

A space is a real letter here. It costs a byte and has a nonzero column. An at sign selects an all-zero vector because even the lowest power, $64^{11}$, disappears on wrapping to 64 bits.

The first three letters are space, **u**, space. On this 7, features 2 and 3 both read **37.5225**. They agree on every other image too. In slot 2 the letter **u** gives digit 3 a coefficient of +0.78107 and digit 7 a coefficient of −0.85458. So it increases the advantage of 7 over 3 by

$$
37.5225(0.78107-(-0.85458))\simeq61.37.
$$

The space contributes zero to these two digits. The rest of the model favors 3 by 31.24. With the **u**, 7 wins by 30.13 over 3. Erasing the **u** lets 3 win. Erasing the space preserves that comparison.

Now swap slots 2 and 3 **before** doing the experiment. No observation of the original ten scores, even on every possible image, can distinguish the two spellings in ideal arithmetic. Each observer sees $m(w_2+w_3)$. Overwriting slot 2 leaves either $mw_2$ or $mw_3$ from the original spelling. This is why “erase the letter u in this pair” and “erase slot 2” are different scientific questions. On 40,000 digits the latter experiment changes 7,728 winners under one implementation and 46 under the other.

## Why do two slots agree?

Compute the horizontal and vertical derivatives of an image. Local derivatives depend on the direction of a stroke. Multiply appropriate derivatives by the original ink. Take signed averages that count ink from one part of the digit positively and another negatively. The periods are long compared to a pixel, so the result describes where a kind of edge is concentrated.

One of the two triples per frequency has the form

$$
 (q,\;-q/2-\sqrt3\,m/2,\;-q/2+\sqrt3\,m/2).
$$

Here $q$ and $m$ are two distinct spatial measurements. The three numbers sum to zero. The **other** triple adds a common term to all three entries. At zero frequency the sine vanishes and both triples have equal second and third entries. This explains the repeated slots near the beginning of the key. At other frequencies a zero sum can coexist with three distinct measurements.

For Solstice the 54 readings span 43 independent directions when borders can contain ink, or 42 with a two-pixel blank border. At a nonzero frequency, the unseen sine or cosine partner of a measurement can become visible after moving an image. The [two ampersands](latent/README.md) are a worked case where even a 3 by 3 neighborhood of shifts misses one direction essential to a later move.

### So why pay for a third letter?

Write the readings as $a,b,-a-b$. The score contribution is

$$
 a(w_1-w_3)+b(w_2-w_3).
$$

Deleting the third reading is easy. The two **differences of columns** pose the actual problem. Generally they are absent from the menu. A third independently chosen letter offers many more pairs of coefficients. You can keep all three letters and reconstruct the third number at runtime. You can also store the two unrestricted differences and pay for their precision. Neither operation automatically produces a shorter source file.

At 93 legal one-byte choices, one three-phase group gives $93^3-93+1=804,265$ distinct score maps. A repeated axis with the same three slots gives $93^2\cdot94/2=406,503$. The first count follows because every nonzero difference in the digit-1 minus digit-0 column values identifies its two ordered endpoints. The second uses the unordered sum on the repeated axis. The [integer checks](layout_fit/PROBE.md) establish these properties for this specific table. Equal counts can still describe almost disjoint sets of maps after a rotation. And unequal counts can still produce similar accuracy. [The joint experiment](layout/RESULTS.md) measures the part that counting cannot predict.

## How can one tiny stroke reveal a whole classifier?

![Bar positions and observed score gaps](responses.png)

Use a horizontal bar of three adjacent pixels on black. Its levels are 117, 213, 117. The observer knows the ends agree, but has to infer both positive byte levels. Move it to nineteen known places, well inside the image. At a fixed frequency its response goes around a circle as the bar moves. With all the frequencies added, the responses form a short Fourier series.

1. Each position gives nine score differences against digit 9. For the 54-slot key there are 17 real coefficients per difference, one constant and eight sine–cosine pairs. The longer key has 19. The chosen positions separate those coefficients. Nineteen arbitrary neighboring positions need not work.
2. One frequency tells us a combination of **two differences of weight vectors** with multipliers determined by the bar's brightnesses. Even after rounding, the same two brightnesses must work for nine score gaps at once. This rules out most possible brightness pairs.
3. For each surviving pair use the easiest frequencies first. List every pair of three-letter contributions compatible with the measured intervals. Subtract one candidate, then resolve another frequency. Whenever no combination fits, discard that branch. The badly conditioned constant term is much easier once the oscillating terms are gone.
4. The two actual rounded tables each leave just the true brightnesses and four spellings. A stronger [separation calculation](latent/calibration/README.md) covers every error up to 0.005 per normalized gap. Two error boxes of radius 0.005 could intersect only if their exact tables differed by at most 0.010 in each entry. All inequivalent alternatives are excluded.

The dictionary and absolute units matter. This is not a claim that nineteen labels from an unfamiliar classifier suffice. With only winning labels, even fixing the other 52 characters leaves 40 unequal replacements of **ff** consistent with those bars. Three specially chosen *handwritten digits* instead determine that pair, if the rest of the key is visible. Hide the neighboring character too and 61 triples survive. A [target-blind query rule](labels/README.md) needs six answers for **ff**, all on examples that the target gets wrong.

## What a measurement tells us about handwriting

![A selected nine and the effect of competing edits](strokes/nine.png)

Row 3770 is a deliberately selected 9. Its last three readings are approximately $(1.965,5.640,-7.604)$. Their sum is zero. Write the last two as $m-T,m+T$. Then $T\simeq-6.622$. The last two letters, **v** and **~**, give a coefficient of $-0.268$ on $T$ for digit 7 and $+1.258$ for digit 9. Their difference times $T$ is about +10.10, favoring 9. Its total lead over 7 is +7.824. Turn off $T$ and the lead becomes −2.280.

Erasing the marked square also turns the 9 into a 7 for this model. Does it work by turning off $T$? Apply **only** the change in $T$ produced by erasing the square. The lead grows to +8.276. Keeping $T$ fixed and applying every other change gives −4.385. Add the two changes and the lead ends at −3.933. The signal actually resisted the switch.

That sign is unusual. The [audit](strokes/RESULTS.md) counts its frequency on other 9s. A more common phenomenon is that the rest of the key already does enough to cause the switch. The [offline experiment](experiment.html) lets you move the square and check all ten scores.

In the training-tail reproduction, **v~** ranks 6 against 9 most cleanly, moves the 3-versus-9 score gap fastest per unit change, and most often switches 9 to 7 when disabled. Each is a different property. **ff** makes the distinction especially clear. Its contrast ranks 1 against 3 at AUC 0.9664, but two equal weights cancel that contrast exactly. The shared measurement survives.

## What makes the letters work together?

Imagine sliding a thick stroke right. Pixels at its left edge darken while pixels on the right brighten, assuming bright ink. Several frequency groups move together. If one contribution to the correct digit's lead rises while another falls, the total can be stable.

![Local motion creates opposite signed changes](generative/signs.png)

For two contributions $A,B$ to a margin on one digit class, the difference between intact variance and variance after independently redrawing the two contributions is $2\operatorname{Cov}(A,B)$. This exact statement extends by summing over the pairs of groups we separate. To predict **decisions**, we then approximate the probability that each margin becomes negative. This approximation can fail, especially if a distribution has asymmetric tails.

We test three claims in increasing order of difficulty.

1. Keep the rest of the string visible and hide a letter. Class means and covariances retrieve 94/111 omitted letters in the two published keys. Keeping all covariances inside each frequency and discarding the rest retrieves 54. Hiding six neighboring letters lowers the full model's result to 44/108.
2. Exchange frequency groups between two examples of the same digit. Use the correlations to forecast which exchange will be most damaging. The [experiment](RESULTS.md) includes all 255 and 511 ways of cutting the two keys into two nonempty sets of frequencies.
3. Hide the entire key. Train from class means and covariances alone, then replace the correlations with zero or with correlations predicted by small movements of strokes. The [whole-key comparison](RESULTS.md) checks real digits and internally recombined states. We also vary actual handwriting by shear, rotation, thickness and width. Internal edits need no human label judgment, but the states they create can be physically impossible.

These claims concern different knowledge. A **score** constrains the weights. A **winning label** constrains inequalities. A **class covariance** says which candidate weights would tend to work well. Only the first experiment with a bar gives the particular guarantees above.

## Five questions worth asking

**1. Isn't the swap example obvious once you see the duplicate?** Yes. The hard direction is showing that these two swaps exhaust all ambiguity under the specified observations, including other strings and other brightnesses. A swap supplies a counterexample. The exclusion calculation tells us exactly which fixed edits are recoverable.

**2. Does rank 42 give a 42-byte solution?** It gives an activation basis on a restricted image domain. A byte selects a column from a menu. The two operations have different costs. Count the key, the feature computation and the decoder separately, then count the whole executable program.

**3. Are you storing the original string inside the answers?** The experiment asks how much of a known model can be inferred. Its 171 numbers may require far more bits than the 54 characters. Even exact observations can carry many bits. This is an identification result with a noise tolerance. It offers no compression ratio.

**4. Why believe any stroke interpretation if every quadratic model has a gradient and Hessian?** Exact score reconstruction is a correctness check. The harder tests restrict information, compare with energy and seam terms, try to forecast actual switches, use new models, and report failures. The 9 demonstrates disagreement between two interventions, not general human recognition of an altered digit.

**5. Did the experiment discover how the authors trained the weights or why this is the optimal design?** No. It describes the consequences of the available weights and some properties of other fitted strings. We can explain why the third direction changes the available maps exactly. A finite search budget confounds ease of finding those maps with the best achievable accuracy. Neither the forecast nor the rank calculation resolves that optimization question.
