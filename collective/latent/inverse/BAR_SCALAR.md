# One score difference can suffice in exact arithmetic

An independent certificate uses only the digit 1 score minus the digit 0 score at each of the same 19 bar locations. For the two published keys and ten fitted power-table keys, the 19 **exact** numbers determine both unknown positive brightnesses and all the classifier's scores on every image. The string is determined up to exactly the same two DC swaps as in the nine-gap experiment. This result uses the known layout, absolute score units, 95-letter dictionary and exact real arithmetic. It is a uniqueness proof for these twelve targets. The practical floating-point decoder still observes nine gaps per location.

Run from the repository root, with assertions enabled. The optional digit check reads the first 40,000 training images and checks the slot-intervention counts using literal NumPy FFTs.

~~~sh
python -m collective.latent.inverse.bar_scalar
python -m collective.latent.inverse.bar_scalar --digits
~~~

## A scalar version of the bar equations

Use the independent checker [bar_scalar.py](bar_scalar.py). Let $g$ be the wrapped twelfth power of an ASCII code minus its wrapped eleventh power, subtracting as unbounded integers. Write $a,b,c,d,e,f$ for the six scalar $g$ values of one block. Keep the main derivation's $X=2a-b-c$, $Y=2d-e-f$, $D=f-e$, $H=c-b$, $J=a+b+c$. For the last three-slot block take $d=e=f=0$.

The design matrix is invertible for 57 slots. Reducing a primitive 756th root to 2 modulo 757 and replacing the cosine and negative sine columns by unscaled sums and differences of opposite powers gives determinant 338. Each column scaling is invertible. The 54-slot design uses a subset of the columns. Thus the 19 scalar observations uniquely determine the corresponding scalar $x_k,y_k$ in the bar derivation. The $y_0$ term is absent.

Use raw levels $A=117,B=213$ for the target and multiply the main derivation's $x_k,y_k$ by $255^2\cdot2^{63}$. For $k=3u+v$, $\psi=2\pi u/54$ the equations become

$$
x_k=2B^2X_k+A^2(3X_k+Y_k)\cos\psi,
$$

$$
y_k=2B^2D_k+A^2(3D_k+H_k)\cos\psi-
8ABJ_k\sin\psi/\sqrt3.
$$

## Why another choice of levels cannot mimic the target

**Step 1.** An alternative pair of positive real levels $A',B'$ must have rational squares. At $u=0$ the five scalars $(x_0,x_1,x_2,y_1,y_2)$ are $R' V'+S' W'$ with $R'=2B'^2+3A'^2$ and $S'=A'^2$. The vectors $V',W'$ use the three $X'$ and two $D'$ entries, and the three $Y'$ and two $H'$ entries respectively. Their entries are integers of magnitude below $2^{66}$. For each actual target the five observations are integers. Divide them by their common gcd. The resulting primitive vector has an entry of magnitude larger than $2^{66}$. Every integer vector along this line is an integer multiple of that primitive vector by Bézout's identity. No nonzero $V'$ or $W'$ could lie on it. Hence the columns must have rank two, and two equations force rational $R',S'$.

**Step 2.** For $u=1,2,3$, the cosine is irrational. Indeed $2\cos\psi$ is an algebraic integer strictly between 1 and 2. Equality of $x_k$ therefore forces equality of both rational coefficients separately. Across the six full blocks with $u>0$ write $X$ for the vector of six $X_k$ values and $Z=3X+Y$. Every alternative has

$$
X'=\lambda X,\quad Z'=\mu Z,\qquad
\lambda=B^2/B'^2>0,\quad\mu=A^2/A'^2>0.
$$

Let $\mathcal V$ be the finite set of all $2a-b-c$, with $M=\max_{t\in\mathcal V}|t|$. The checker writes $X=mw$ with $w$ primitive. Since $X'$ is integral, $X'=nw$ for an integer $n$ between 1 and $M/\lVert w\rVert_\infty$. The only $n$ giving six entries in $\mathcal V$ is $m$ in every case. So $X'=X$. Likewise write $Z=m'w'$ with $w'$ primitive and test positive integers through $4M/\lVert w'\rVert_\infty$. Requiring $nw'-3X$ to lie in $\mathcal V$ coordinatewise leaves only $m'$. Thus $Z'=Z$. Both positive levels are forced. The check uses only $x_k$ for this step.

## Finishing the letter check

The exact integer table of $2a-b-c$ over one head and an unordered pair of tails has 433,106 distinct values. The only collision comes from the 95 constant triples giving zero. Every actual target triple is nonconstant. For $u>0$, recovering $X_k,Y_k$ therefore determines both triples up to tail order and fixes $J_k$. Removing the known $J_k$ term from the second equation and separating the irrational cosine again determines $D_k,H_k$. These recover each tail order. The partial last block uses just $X_k,H_k$.

For $u=0$ search the integer table for $R X_k+S Y_k=x_k$, using the known positive levels. There is one pair of nonzero values in every case. For $k=1,2$ testing the two possible signs of each tail difference against $R D_k+S H_k=y_k$ leaves a single ordering, with identical tails counted once. At DC there is no sine observation. Exactly the two tail swaps remain possible. Both leave every score unchanged on arbitrary inputs by the DC feature identities.
