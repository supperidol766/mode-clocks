# A Crossing Criterion for Deep Linear Learning Curves

Train five positive weights so that their product tends to $3.5$. In the example below, both runs start at 1 and B stays ahead. Keep the initial weights and change the target to $7.5$. B leads again, but A overtakes it at $t\simeq0.04494713$.

For either target, A and B start with the same output, velocity, and acceleration. Can we tell from the weights and the target whether they will cross?

[Download ZIP with PDF](https://github.com/supperidol766/mode-clocks/archive/refs/heads/main.zip) · [PDF preview](theory/proof.pdf) · [LaTeX source](theory/proof.tex) · [Python script](verification/verify.py) · [Results](verification/results.json)

<details>
<summary><strong>Read the proof here</strong></summary>

### Time to reach a given output

Take one decoupled mode from [Saxe, McClelland, and Ganguli, Eq. (14)](https://arxiv.org/pdf/1312.6120v3#page=7). Let $m$ count the weights in the product. Use positive initial weights, a fixed target $s$ with $0<u_0=u(0)<s$, and a time constant of one. Euclidean gradient flow for the loss $(s-u)^2/2$ gives

$\displaystyle u=\prod_{j=1}^m x_j,\qquad \dot x_j=(s-u)u/x_j.$

Multiply each weight equation by $2x_j$. Every squared weight has the same derivative, so we can write $x_j^2=q_j+z$ with $q_j=x_j(0)^2$. Then

$\displaystyle P(z)=\prod_{j=1}^m(q_j+z),\qquad u^2=P(z),\qquad \dot z=2u(s-u).$

The two runs may need different displacements to reach the same output $U$. For each run the displacement is $P^{-1}(U^2)$ since $P'>0$ on $[0,\infty)$. Differentiating $u^2=P(z)$ gives

$\displaystyle \dot u=(s-u)k(u),\qquad k(U)=P'\big(P^{-1}(U^2)\big).$

Here $k(u)=u^2\sum_j x_j^{-2}=\lVert\nabla_x u\rVert^2$. The time to reach $U$ is

$\displaystyle T(U)=\int_{u_0}^U\frac{dv}{(s-v)k(v)},\qquad u_0\le U<s.$

Since $k(s)>0$, the integral diverges as $U$ tends to $s$. The output increases to $s$ and its speed tends to zero. The residual decays at limiting rate $k(s)$ since $-d\log(s-u)/dt=k(u)$.

### Which run leads first?

Fix $m$, $s$, and $u_0$ for both runs. Identical polynomials give identical curves. Otherwise label the runs so that

$\displaystyle P_B(z)-P_A(z)=cz^r+O(z^{r+1}),\qquad c>0.$

The constant terms agree and both polynomials are monic, so $1\le r\le m-1$. Suppose the outputs agree through order $j-1$. Then $\dot z=2u(s-u)$ gives $z_B-z_A=O(t^{j+1})$. We can therefore use $z_B$ in both polynomials when comparing the coefficients of $t^j$.

Starting with $j=1$, these coefficients agree up to $j=r-1$. At $j=r$ the difference comes from $cz_B^r$. Use $\dot z_B(0)=2u_0(s-u_0)$ and divide the difference of squares by $u_B+u_A$ to get

$\displaystyle u_B(t)-u_A(t)=\frac{c[2u_0(s-u_0)]^r}{2u_0}t^r+O(t^{r+1}).$

B leads for small positive times. For distinct polynomials, matching through acceleration forces $r\ge 3$, so with at most three weights the curves must coincide.

### When can A catch up?

If $m=r+1$, B leads for all $t>0$. For $m=r+2$, compare the rates at the target. If $k_B(s)<k_A(s)$, A overtakes B exactly once. If $k_B(s)\ge k_A(s)$, B leads at every finite positive time.

To prove this, fix $U=\sqrt{P_B(z)}$. Write the displacement of A as $z+D(z)$. Since $P_A(z+D)=P_B(z)$ and $P_A$ is strictly increasing, $D$ has the sign of $P_B(z)-P_A(z)$. Differentiation gives

$\displaystyle 1+D'(z)=\frac{k_B(U)}{k_A(U)}>0.$

Near zero $D(z)=cz^r/P_A'(0)+O(z^{r+1})$, so $D'>0$. For $z,a>0$ set

$\displaystyle G(z,a)=\frac{P_A(z+a)-P_A(z)}{z^r}.$

### How many times can the speed order change?

For fixed $a>0$, the binomial expansion of $P_A(z+a)-P_A(z)$ has positive coefficients in degrees 0 through $m-1$. Thus $G$ has positive coefficients for the powers $z^{-r}$ through $z^{m-1-r}$. Also $G_a>0$.

If $m=r+1$, then $P_B-P_A=cz^r$. Hence $D>0$ and $G(z,D)=c$. The largest exponent in $G$ is zero, so $G_z<0$ and $D'=-G_z/G_a>0$.

If $m=r+2$, write $P_B-P_A=z^r(c+dz)$. On the interval where $D>0$ we have $G(z,D)=c+dz$. The extra linear term leaves $G_{zz}>0$. Differentiate twice. At a zero of $D'$ all terms containing $D'$ drop out, giving

$\displaystyle G_{zz}+G_a D''=0,\qquad D''=-G_{zz}/G_a<0.$

Thus $D'$ changes from positive to negative at each zero. There can be at most one such zero.

Only $d<0$ allows $D$ to vanish again. At $z_\ast=-c/d$ its derivative is $dz_\ast^r/P_A'(z_\ast)<0$. Beyond this point interchange the runs. Put $x=z+D(z)$ and $E(x)=z-x>0$. Now $P_B(x+E)=P_A(x)$. Subtract $P_B(x)$ and divide by $x^{r+1}$ to get

$\displaystyle \frac{P_B(x+E)-P_B(x)}{x^{r+1}}+\frac{c}{x}+d=0.$

For fixed $E>0$ the quotient contains only nonpositive powers of $x$ with positive coefficients. The left side decreases strictly in $x$ and increases in $E$. Hence $E'>0$. Since $x$ increases with $z$, we have $D'<0$ from here on.

### From speeds to arrival times

Since $U$ increases with $z$, the rate gap $k_B-k_A$ has at most one zero above $u_0$. At any such zero it changes from positive to negative. Write $F=T_B-T_A$. Then $F(u_0)=0$ and

$\displaystyle F'(U)=\frac{1/k_B(U)-1/k_A(U)}{s-U}.$

If $k_B(s)\ge k_A(s)$, the gap is positive throughout $(u_0,s)$. If the gap vanishes at $s$, it cannot have an earlier zero. Thus $F$ decreases and B reaches every interior output first.

If $k_B(s)<k_A(s)$, then $F$ decreases until the rates agree and increases afterwards. The numerator in $F'$ tends to a positive constant, so $F$ diverges logarithmically to $+\infty$. It has exactly one interior zero. Both runs reach that output together and A reaches every higher output first.

For any $m\ge r+2$ we can construct a pair that crosses once. Take a monic $P_A$ with $m$ distinct negative roots. Choose $Z>0$, set $s^2=P_A(Z)$, and put

$\displaystyle P_B(z)=P_A(z)+\varepsilon z^r(Z-z).$

Choose disjoint intervals around the roots, all below zero. For small positive $\varepsilon$ the signs at the endpoints of each interval remain opposite, so $P_B$ still has $m$ negative roots.

On $(0,Z)$ we have $G(z,D)=\varepsilon(Z-z)$. Every integer power of $z$ is convex there and $z^{-r}$ is strictly convex. Thus $G_{zz}>0$ and every stationary point of $D$ is a strict maximum. Since $D$ is positive inside and zero at both ends, it has exactly one maximum. Both displacements at $s$ equal $Z$, so $k_B(s)-k_A(s)=-\varepsilon Z^r$. The same arrival time argument gives one crossing. For $m>r+2$ this proves existence only.

### Turning of the weights

Write $n=\dot x/\lVert\dot x\rVert$ and $h=\lVert\dot n\rVert^2$. The normal acceleration $\lVert\dot x\rVert\dot n$ is orthogonal to $\nabla u$. It contributes zero directly to $\ddot u$. With two runs matched through acceleration, the squared turning rates enter the next derivative.

Put $p_j=n_j^2=x_j^{-2}/\sum_i x_i^{-2}$, $C=\sum_j p_j^2$ and $\mathcal D=d/d\log u$. Using $k=u^2\sum_jx_j^{-2}$ gives

$\displaystyle \mathcal D\log x_j=p_j,\quad \mathcal Dp_j=-2p_j(p_j-C),\quad \mathcal D\log k=2(1-C).$

Since $n_j=\sqrt{p_j}$, we have $\mathcal D n_j=-n_j(p_j-C)$. Hence

$\displaystyle \mathcal D^2\log k=8\sum_j p_j(p_j-C)^2=8h(u/\dot u)^2.$

Matching the first two output derivatives fixes $k$ and $k'$ at $u_0$. Write $\Delta$ for B minus A. Expand $\mathcal D^2\log k$ and differentiate $\dot u=(s-u)k(u)$ twice. At initialization we get

$\displaystyle \Delta\mathcal D^2\log k=\frac{u_0^2}{k(u_0)}\Delta k'',\qquad \Delta u^{(3)}=(s-u_0)\dot u_0^2\Delta k''.$

Eliminating $\Delta k''$ gives

$\displaystyle u_B^{(3)}(0)-u_A^{(3)}(0)=8\dot u_0\big(h_B(0)-h_A(0)\big).$

For four weights take $s=4$ and

$\displaystyle q_A=(168,56,12,9)/24,\qquad q_B=(252,24,21,8)/24.$

Dividing 21 by each entry of $(3,9,42,56)$ and $(2,21,24,63)$ gives these vectors. The two integer tuples have the same sum, sum of squares, and product. This fixes the constant, linear, and quadratic coefficients of $P$ since $P(z)=P(0)\prod_j(1+z/q_j)$.

Direct multiplication gives $P_B-P_A=5z^3/2$. Both accelerations start at $18935/64$, although $h_A(0)\simeq7.70$ and $h_B(0)\simeq14.95$. B leads at third order and keeps the lead by the case $m=r+1$.

</details>

## The argument

[Saxe, McClelland, and Ganguli, Eq. (14)](https://arxiv.org/pdf/1312.6120v3#page=7) give the loss for one scalar mode. We compare two initializations under continuous gradient flow. Both runs use the same number of positive weights and start at the same output below a common target $s$.

Within a run, all squared weights increase by the same amount $z$. Write $q_j=x_j(0)^2$ and $P(z)=\prod_j(q_j+z)$. At output $U$ the speed is $(s-U)k(U)$, where

$$
k(U)=P'\big(P^{-1}(U^2)\big).
$$

[Labarrière et al., Section 2, Eq. (5)](https://arxiv.org/pdf/2412.16765v3#page=6) give the common displacement identity. Marcotte et al. ([Example 2.5](https://arxiv.org/pdf/2508.07370v2#page=4) and [Theorem 3.11](https://arxiv.org/pdf/2508.07370v2#page=9)) show how conserved quantities let us write the dynamics in terms of the output and initialization.

Suppose the outputs agree through acceleration and B pulls ahead at third order. With four weights B keeps the lead. With five weights A overtakes B exactly once if $k_B(s)<k_A(s)$ and never catches up otherwise. Here $k(s)$ is the limiting decay rate of the residual. Both output speeds tend to zero.

With five weights the first difference can also come at fourth order. Then the initial leader stays ahead. Section 5 relates a third-order lead to the turning of the weights. The proof concerns one decoupled mode and gives no crossing criterion for discrete gradient descent or SGD.

## A numerical example

Start with $q_A=(1/4,1/2,1,2,4)$. Define B by

$$
P_B(z)=P_A(z)+z^3(1-z)/10.
$$

The signs of $P_B$ alternate at $-5,-3,-3/2,-3/4,-3/8,0$. Each interval contains one root. Negating the five roots gives the initial squared weights for B.

The initial velocity and acceleration agree within each pair. Changing the target changes both derivatives. The third derivative of B exceeds that of A by $37.5$ at $s=3.5$ and by $659.1$ at $s=7.5$.

The rates $k_A$ and $k_B$ agree at just one output above 1, namely $U_\ast\simeq4.24844651$. At $s=3.5$ neither run gets that far. At $s=U_\ast$ both approach it without crossing. At $s=7.5$ both pass it.

| Target 7.5 | Value |
|---|---:|
| Time when B reaches $U_\ast$ | 0.02749216 |
| Time when A reaches $U_\ast$ | 0.02749847 |
| Time when A catches B | 0.04494713 |
| Output at the crossing | 6.87765796 |

B reaches $U_\ast$ about $6.31\times10^{-6}$ time units before A. The speeds agree at this output, where B has its largest lead in time. A then gains time at every higher output and draws level at $6.87765796$.

All twelve checks passed. Integrating the arrival times and applying fourth-order Runge–Kutta to the weights gave the same crossing time to eight decimal places. Doubling the step count from 2,500 to 5,000 left those digits unchanged. The simulations stop at $t=0.1$. The claims for all positive times follow from the proof.

## Reproduce the example

From the repository root, create a virtual environment on macOS or Linux.

```bash
python3 -m venv ../curves-venv
source ../curves-venv/bin/activate
python -m pip install -r verification/requirements.txt
python verification/verify.py --mode formal --out verification/runs/formal
```

Use a fresh output directory for each run. The script writes `results.json` and exits with a nonzero status if a check fails. For a shorter run, use `--mode smoke --out verification/runs/smoke`.

Both modes passed on CPU with Python 3.12.16 and NumPy 2.3.5, and with Python 3.14.0 and NumPy 2.5.5.

To rebuild the PDF, run `pdflatex proof.tex` twice in `theory/` with TeX Live and `newtx` installed.

## Disclosure

AI assistance was used to develop the proofs, draft the text, write the code, and check the results.
