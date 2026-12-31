# From a letter to a picture

The [guide](guide.html) compares 7 and 3. Each slot $j$ pairs an image measurement $f_j$ with a letter that selects ten weights. For ASCII value $b$, digit $k$ gets the signed 64-bit result of $b^{11+k}$ divided by $2^{63}$. The lowest cost wins, so a **positive** gap favors 7.

$$
s_k=\sum_{j=1}^{54}w_{j,k}f_j,\qquad
G=s_3-s_7=\sum_j (w_{j,3}-w_{j,7})f_j.
$$

## What the first six letters can see

Use ink $I$ from 0 to 1 on a $28\times28$ grid with a **blank outermost ring**. Columns $x$ increase rightward and rows $y$ downward. Write $g_x=D_x I$ and $g_y=D_y I$ for centered differences with one-sided endpoints. Let $h=h_xh_y$ with each factor equal to half at its two endpoints and one elsewhere.

$$
E=\sum h(g_x+g_y)^2,\qquad
m=E/\sqrt3,\qquad
t=\frac{\sum h(g_x^2-g_y^2)}{E}.
$$

Here $m$ measures changes in brightness along the down-right diagonal. The numerator of $t$ compares variation across columns with variation across rows. For $E>0$ the six measurements are exactly

$$
(f_1,\ldots,f_6)=m(-2,1,1,2t,-t,-t).
$$

The first three letters are space, `u`, space. Divide all costs by the positive $m$ to preserve their order. **Only one image number, $t$, remains in this block.** The ten costs from these six slots become ten straight lines in $t$.

$$
\frac{1}{m}\sum_{j=1}^6 w_{j,k}f_j
=(w_{2,k}-w_{1,k})+(2w_{4,k}-w_{5,k}-w_{6,k})t.
$$

The `u` sets part of each intercept. It gives 7 a head start over 3 on both training images, +61.37 on the 7 (row 16871) and +61.03 on the 3 (row 5531), in the guide’s units. The complete string gives +30.13 and −16.19.

## Where the pixel maps come from

The nine blocks of six slots use $(u,v)=(0,0),(0,1),\ldots,(2,2)$ in row-major order. Put $\phi=2\pi(ux/54+vy/28)$, $c=\cos\phi$, $s=\sin\phi$, and $D_\pm=D_x\pm D_y$. At each pixel [engine.js](engine.js) forms

$$
\begin{aligned}
2L &= I[cD_-I-D_-(cI)],\\
P &=-D_+(cI)D_+I,\qquad M=-D_-(sI)D_-I,\\
Q(z)&=D_x(zI)g_x-D_y(zI)g_y.
\end{aligned}
$$

Multiply each of the following entries by $2h/\sqrt3$ and sum over pixels to get the six features. Here $\lambda=\sqrt3/2$.

$$
\begin{aligned}
&2L+P,\quad 2L-P/2-\lambda Q(s),\quad 2L-P/2+\lambda Q(s),\\
&Q(c),\quad -Q(c)/2-\lambda M,\quad -Q(c)/2+\lambda M.
\end{aligned}
$$

This moves one derivative in the [Fourier formula](../strokes/README.md#from-letters-to-maps) onto the masked ink by discrete summation by parts. For either axis, $\sum h A D B=-\sum h (D A) B$ when $A$ vanishes on the boundary. The totals equal the first 54 [FFT readings](../../seed.py) on $I$ scaled by $9072/\sqrt3$ in real arithmetic. The distribution across pixels is one accounting choice.

**The second row always sums to zero.** For the last trio `Sv~`, this gives $f_{52}+f_{53}+f_{54}=0$. Its cost vector is $f_{52}(w_{52}-w_{54})+f_{53}(w_{53}-w_{54})$. A third letter can change both coefficients even with only two independent measurements.

## Why sliding the 3 changes the answer

Shift row 5531 two pixels left. All ink remains at least two pixels inside the frame both times. Thus the derivative patterns shift intact and each phase changes by $-2\pi u/27$. Only the last two horizontal frequency bands change their totals. Slots 1–18 stay fixed, slots 19–36 add +7.38 to the gap, and slots 37–54 add +16.26.

Zoom in on `&zw` at slots 37–39. Here $\alpha,\beta,\gamma$ denote the three weight differences $w_{j,3}-w_{j,7}$. Set

$$
r=2(\alpha+\beta+\gamma),\qquad p=\alpha-(\beta+\gamma)/2,\qquad d=\sqrt3(\gamma-\beta)/2.
$$

For $C_x=\cos(2\pi x/27)$ and $S_x=\sin(2\pi x/27)$ the same three-slot gap can be written as a sum of three products. Read each row as a **fixed mask** times a **moving image measurement**, summed across the grid.

| Fixed mask | Moving measurement | Change in 7's lead |
|---|---|---:|
| $r(C_x-C_{x+1})/\sqrt3$ | $I(x,y)I(x+1,y)$ | +10.64 |
| $-2pC_x/\sqrt3$ | $-I(D_x+D_y)^2 I$ | +8.78 |
| $2dS_x/\sqrt3$ | $I(D_y^2-D_x^2)I$ | −1.79 |

The first row follows by pairing neighboring pixels in $\sum C_x I D_x I$. The vertical part cancels because $C_x$ is constant down each column. Each mask combines weights from multiple letters. The three rows together change the gap by +17.64 using unrounded values. The entire model goes from −16.19 to +7.45. The same handwriting crossed a decision boundary by moving against fixed masks.
