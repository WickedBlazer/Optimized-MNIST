# Same width, almost disjoint exact score maps

Two 120° layouts can have the same rank, the same number of printable score maps and the same weakest-direction width, yet disagree on almost all of the **maps they can express**. This statement concerns equality of functions on arbitrary images, including borders. It gives no bound on how often the winning digit changes. Two different score functions can even agree on every winning label.

For each pair of registered layouts the table counts possible common contributions of **one** rotated odd triple to the ten scores, with the 93-letter alphabet used in the experiment. A triple of three phases has 804,265 possible maps. A triple repeating a phase has 406,503.

| Pair of layouts | Common maps per odd triple |
|---|---:|
| Angles differ by 20°, 30°, 40° or any other nonmultiple of 60° | 1, the zero contribution |
| Three phases at angles 60° apart | 25,669 |
| Three phases and a repeat, same angle | 8,649 |
| Three phases and a repeat, 60° apart | 277 |
| Repeats at same angle, same retained axes with their roles exchanged | 8,649 |
| Repeats at same angle, same repeated axis with different other axis | 4,371 |
| Other distinct repeats at the same angle | 93 |

For the three pairs of full phase layouts 60° apart, the fraction of all score maps in the intersection is $(25{,}669/804{,}265)^8$, about $1.08\times 10^{-12}$. This fraction is a count over maps. It does not describe the likelihood under training, or imply that the two classifiers are far apart on real handwriting.

## Why angles matter arithmetically

The original three coordinates sum to zero. Orthogonally projecting a triplet of signed integer weights onto this plane subtracts the average weight, so its entries are rational. Repeated layouts first add the two columns on the repeated axis. In either case rotating the layout acts on a projected coefficient vector $v$ by

$$
  v \longmapsto (\cos\theta)v+(\sin\theta/\sqrt3)Jv,
  \qquad J=P-P^{-1}
$$

where $P$ cycles the three coordinates (use the inverse cycle if transposing the action). On this plane $J^2=-3I$. For any nonzero rational $v$, the two vectors $v$ and $Jv$ form a rational basis.

If two layouts share a nonzero coefficient vector for any digit, rotation by their angle difference $\delta$ carries a nonzero rational vector into a rational vector. Consequently $\cos\delta$ and $\sin\delta/\sqrt3$ are both rational. Our angles are rational multiples of a full turn, so $2\cos\delta$ is an algebraic integer, being a sum of two roots of unity. Its rationality makes it one of $-2,-1,0,1,2$. The case zero would give an irrational $\sin\delta/\sqrt3$. This proves that the difference must be a multiple of 60°. All-zero contributions can always be made with three `@` letters.

## Why a sign change matters

A rotation by 60° gives a cyclic permutation and a sign reversal. Let $A$ contain the scalar digit-1 minus digit-0 coefficients of all $n$ usable letters, with integer subtraction after signed wraparound. The `@` column is zero on all ten scores. All ordered **nonzero** differences in $A-A$ are unique. This is a finite property of this alphabet checked in [overlap.py](overlap.py).

On two independent axes, each full phase triple has scalar coefficients $(a-c,b-c)$ with $a,b,c\in A$. Matching the sign-reversed pair requires $(a'-c',b'-c')=(c-a,c-b)$. If $a,b,c$ are all distinct, the first difference forces $c'=a$ while the second forces $c'=b$. This is impossible. If the triple uses just two letters, exchanging those letters negates the projected coefficients of **all ten** digits. The zero map works as well. Thus $1+3n(n-1)$ maps are shared.

## Counting the remaining cases

Write $S=A+A$, $D=A-A$. The code verifies $|S|=n(n+1)/2$, $S\cap D=A$ and $S\cap(-S)=\{0\}$ for both the 93- and 95-letter alphabets. In particular $S\cap(-A)=\{0\}$. Use a permutation of the three phase names to place the repeated axis first and omitted axis last. This makes the possible scalar coefficient pairs $S\times A$.

* Against an unrotated phase triple both coordinates must lie in $D$, giving $A\times A$. All $n^2$ choices are realized as ten-vectors by setting the phase triple's last letter and one copy of the repeated letter to `@`.
* Against a sign-reversed phase triple both coordinates must belong to $-A$. If both are nonzero, their differences from zero have to use the same reference letter $c$, so they must be equal. Either coordinate may instead be zero. All $1+3(n-1)$ possibilities are realized with that one nonzero letter and `@`.
* Against a repeat on the same axes with roles exchanged, the intersection is $A\times A$. Against a repeat retaining the first repeated axis but using the third axis as the second input, the other pairs have form $(s-a,-a)$ with $s\in S$, $a\in A$. Since $A\subset S$, this forces $a=0$ and leaves $|S|$ choices. The other forms are $(-s,a-s)$, $(-a,s-a)$ and $(a-s,-s)$. In each case one common coordinate has to belong to both $S$ and $-S$, or to both $A$ and $-S$. It must vanish, leaving $n$ choices. Choosing `@` for any forced zero, and for the extra summand where needed, realizes every surviving pair as ten-vectors.

The scalar test yields upper bounds. The explicit constructions give matching lower bounds since they work simultaneously for every digit. Within one layout the scalar coefficient pair also identifies the ten-vector map by uniqueness of ordered differences and unordered sums. The same conclusions hold for equality after removing common class offsets.

## From one triple to the full program

The [independent rank certificate](../layout_fit/PROBE.md) proves that the 46 independent feature coordinates allow no further linear trade between groups on arbitrary inputs. Thus if $m$ maps survive in one changed block, the total intersection for two registered layouts is

$$
 n^{27}(nB)(nB-n+1)m^8, \qquad B=n(n+1)/2.
$$

The first factor counts unchanged ordinary slots. The other two factors before $m^8$ count the even and odd DC triples. This assumes the original transform and the same known score units. Allowing arbitrary rescalings or requiring only the same labels changes the question.

[The exact count table](overlap.json) covers all 171 registered pairs. To reproduce it, run `python -m collective.layout.overlap` from the repository root. No trained weights or data enter the count.
