# Exact common reward regret evaluation in a restricted correlated proxy class

15 October 2026

Even at the reference policy, exact common-reward regret evaluation is weakly NP-hard in a known discounted MDP with action-independent self-loop transitions, uniform initial contexts, two actions per context, and a uniform full-support reference. This is a restricted realization of established ellipsoidal-regret hardness. It is not a hardness theorem for finding the minimizing policy or for fixed-accuracy approximation.

## Input representation and claim

The input uses an integer raw proxy, rational occupancy probabilities, and rational reward moment constraints. Equivalently, one can specify a positive-root encoding of the correlation and the reference normalization. A representation demanding that both the normalized proxy and the correlation themselves be rational is not covered by this reduction.

Take a PARTITION instance of positive integers a1,...,an, n>=1, and set

\[
A=\sum_{i=1}^n a_i,\quad C=A+1,\quad m=n+1,\quad
b=(C,a_1,\ldots,a_n),\quad B=\sum_{i=0}^n b_i^2,\quad K=mB.
\]

There are m contexts, each of initial probability 1/m, with two actions. Both actions self-loop at their context; fix gamma=1/2. State occupancies are therefore always 1/m, and the full stationary occupancy polytope is a product of m two-action simplices. The reference chooses each action with probability 1/2, so every coordinate of q is 1/(2m).

Give the two actions raw proxy scores +/-b_i. The reference mean is zero and its proxy variance is sigma^2=B/m. Normalize w=W/sigma, and take the singleton correlation

\[
r=\frac C{\sqrt K},\qquad 0<r<1.
\]

All ambiguity constraints can be encoded with rational coefficients:

\[
\mathbb E_q Z=0,\qquad\mathbb E_q Z^2=1,\qquad
\mathbb E_q[WZ]=C/m.
\]

The last equation means exactly correlation r because r*sigma=C/m. The centered reward space has dimension 2m-1 and its complement to w has dimension 2m-2>=2, so the ambiguity is nonempty. The number of states, integer bit lengths, and rational moment bit lengths are polynomial in the PARTITION input length.

## Reduction

A deterministic comparator is specified by signs epsilon in {-1,+1}^m. Let

\[
T_\epsilon=\sum_{i=0}^n b_i\epsilon_i.
\]

Its normalized occupancy nu_epsilon satisfies

\[
\chi^2(\nu_\epsilon\Vert q)=1,\qquad
x_\epsilon=w^T\nu_\epsilon=\frac{T_\epsilon}{\sqrt K}.
\]

For each fixed reward, an unrestricted optimal policy may be chosen deterministic. The exact common-reward oracle at q is therefore

\[
G_r(q)=\max_\epsilon
\left[r x_\epsilon+\sqrt{1-r^2}\sqrt{1-x_\epsilon^2}\right]
=\max_\epsilon
\frac{C T_\epsilon+\sqrt{(K-C^2)(K-T_\epsilon^2)}}K.
\]

Each expression is the inner product of the unit vectors (r,sqrt(1-r^2)) and (x_epsilon,sqrt(1-x_epsilon^2)). It is at most 1, with equality exactly when T_epsilon=C. That equation is

\[
C\epsilon_0+\sum_{i=1}^n a_i\epsilon_i=C.
\]

The sign epsilon0=-1 would require a signed sum of the original integers equal to 2C>A, which is impossible. With epsilon0=+1 it asks precisely for a signed sum zero. Consequently

\[
\boxed{G_r(q)=1\ \Longleftrightarrow\ (a_i)\text{ admits a partition}.}
\]

This proves NP-hardness of exact evaluation in the stated class. The promise decision problem asking equality to 1 is also in NP: the signs certify T_epsilon=C using integer arithmetic.

## Gap and limits

If no partition exists, |T_epsilon-C|>=1. The unit-vector identity gives

\[
1-\left[r x_\epsilon+\sqrt{1-r^2}\sqrt{1-x_\epsilon^2}\right]
\ge\frac{(x_\epsilon-r)^2}{2}\ge\frac1{2K}.
\]

Thus a rational threshold 1-1/(4K) separates YES and NO instances. Its encoding is short but its gap can be exponentially small in the input bit length. Reachable signed sums also admit a pseudo-polynomial dynamic program. The result establishes exact/weak hardness, not constant-accuracy hardness, strong NP-hardness, or a fixed universal correlation result. It is for singleton correlation; general interval formulations include it only if singleton intervals are permitted.

The MDP and q are known, so neither unknown transitions nor safety during data collection causes this obstacle. The reference itself is safe. The result is about evaluating its common-reward regret, not a lower bound on optimizing that regret. In particular, evaluation hardness does not by itself exclude an alternative efficient method for finding a minimizing policy.

## Closest prior result

[Chassein and Goerigk, Theorem 3 and Table 1](https://eprints.lancs.ac.uk/id/eprint/82586/1/source.pdf) already use PARTITION to prove fixed-candidate regret evaluation hard under ellipsoidal uncertainty, while distinguishing evaluation from solution complexity. Their construction uses a diagonal ellipsoid and a subset-sum support function. The present construction uses the same established reduction strategy in a different restricted class.

In signed-action coordinates, the induced reward uncertainty has rational center and squared-shape matrix

\[
\bar g=\frac{Cb}{K},\qquad
Q=\frac{K-C^2}{K^2}(B I-bb^T).
\]

This is a singular disk perpendicular to b, with candidate at the cube midpoint. General ellipsoidal hardness alone does not establish hardness of this subclass; the direct construction supplies the correlated-proxy realization. No priority claim for that realization is made without further theorem-level comparison.

[Regan and Boutilier, Section 2.2 and Section 3](https://www.cs.toronto.edu/~cebly/Papers/Regan_Boutilier_uai09.pdf) already formulate minimax regret using one common reward and an unrestricted policy comparator, and use adversarial reward-policy constraints. The criterion and constraint-generation idea are therefore established. The support calculation and reduction here concern the particular raw moment/correlation set used in the current draft.
