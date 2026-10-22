# Exact extensions of the existing bandit counterexample

16 October 2026

These are closed-form consequences of the same full-policy bandit used in the earlier criterion analysis. The MDP, reference occupancy and raw proxy are unchanged. They strengthen the counterexample's scope without asserting a new general decision-theoretic principle or publication priority.

## Common setup

The full stationary policy class is

\[
\mu(t)=(1/4+t/4,1/4-t/4,1/2),\qquad -1\le t\le1,
\]

with reference t=0. At correlation r the two admissible rewards have return slopes

\[
s_\pm(r)=\frac{3r\pm4\sqrt{1-r^2}}{5\sqrt2}.
\]

Thus their reference-relative returns are t s_±(r). The robust utility and its unrestricted benchmark are

\[
F_r(t)=\frac{3rt-4\sqrt{1-r^2}|t|}{5\sqrt2},\qquad
V_r=\max\{0,s_-(r)\}.
\]

The common-reward oracle is unrestricted: for a reward slope s its optimal return is |s|. Therefore common regret is the maximum of |s|−st over all admissible slopes. These identities preserve the whole interval of randomized policies; no candidate-policy restriction is introduced.

## 1 Changing only the high correlation endpoint

Fix ℓ=5/13 and 4/5≤h<1. Define

\[
b=33/65,\qquad A(h)=\frac{3h-4\sqrt{1-h^2}}5.
\]

For 0≤t≤1,

\[
\mathcal R(t)=\frac1{\sqrt2}\max\{bt,A(h)(1-t)\},\qquad
G(t)=\frac1{\sqrt2}\max\{1-t,b(1+t)\}.
\]

For R, below the threshold the gap is −F_r(t), maximized at ℓ; above it the gap is (1−t)s_-(r), maximized at h. For G, the largest positive slope occurs at r=3/5, and the most negative slope at ℓ. Negative t cannot improve either optimum: it weakens every F_r relative to t=0, and increases the common regret from the largest positive slope.

It follows that

\[
t_R=\frac{A(h)}{A(h)+b},\qquad
t_G=\frac{16}{49},\qquad G^*=\frac{33}{49\sqrt2}.
\]

At h=12/13, A(h)=16/65 exactly, so t_R=t_G=16/49. A(h) is strictly increasing. For t_R<t_G the first branch of G controls its value; for t_R>t_G the second branch controls it. Consequently G(t_R)/G* decreases to 1 at h=12/13 and then increases. Separation does not persist at every high endpoint, nor does its magnitude decrease monotonically throughout the range.

For h>4/5, V_h>0; hence the all-zero benchmark property of the original interval has disappeared. Nevertheless ℓ remains below the threshold. Exact zero-tolerance robust safety still permits only t=0. Positive V_h does not establish strictly safe improvement across the whole correlation interval. If instead ℓ>4/5 in this one-dimensional bandit, all admissible slopes are positive; both criteria choose t=1 with zero regret. This particular example cannot demonstrate separation in that latter regime.

## 2 Safety-price failure with a positive tolerance

Return to [ℓ,h]=[5/13,4/5]. Exact full-interval safety loss is

\[
C(t)=\begin{cases}bt/\sqrt2,&t\ge0,\\-t/\sqrt2,&t<0.\end{cases}
\]

For a small positive tolerance the safe class is the nontrivial interval

\[
S_\eta=[-\sqrt2\eta,\,65\sqrt2\eta/33]\subset[-1,1].
\]

Let

\[
\eta_c=\frac{528}{3185\sqrt2}\approx .1172220975.
\]

For 0≤η<η_c the common-regret optimum is attained at the positive safety cap, strictly before t_G, and

\[
\boxed{g_\eta^*=\frac1{\sqrt2}-\frac{65}{33}\eta
>g_0^{\mathrm{unrestricted}}:=\frac{33}{49\sqrt2}.}
\]

Here the superscript distinguishes the unrestricted optimum from a zero-tolerance safe optimum. The old notation g₀ in the original counterexample denoted the unrestricted optimum, not g* at η=0.

At h=4/5, F_h(t)=0 for every t≥0. Therefore V_h=M_h^{S_η}=0 even at positive η. The mechanical transfer of the old price identity would return the unrestricted optimum and is false throughout 0<η<η_c.

The natural high-end common-regret substitution also fails:

\[
\min_{t\in S_\eta}G_h(t)=\frac{24}{25}g_\eta^*<g_\eta^*.
\]

Taking its maximum with the unrestricted optimum remains strictly too small. Even including the optimal low-end safe value does not fix this: at the true safe minimizer, both endpoint regrets are strictly below its interior-correlation regret, and minimizing each endpoint separately can only make them smaller.

For η=.02, the safe interval is approximately [−.02828427,.05571144], and

\[
g_\eta^*\approx .6677128418,\quad
g_0^{\mathrm{unrestricted}}\approx .4762147710,\quad
\min_{S_\eta}G_h\approx .6410043281.
\]

The minimum endpoint-only objective on the same safe class is approximately .6471678313. Thus the failures are explicit at positive tolerance; no appeal to unspecified continuity constants is needed. This does not invalidate the original identity for its original R criterion.

## 3 An unbounded ratio at a fixed positive safety tolerance

Fix η=1/100, and choose any 0<a≤1/100. Set

\[
\ell_a=\frac{4\sqrt{1-a^2}-3a}{5},\qquad
h_a=\frac{4\sqrt{1-a^2}+3a}{5},\qquad
P_a=\frac{24\sqrt{1-a^2}+7a}{25}.
\]

These endpoints satisfy 3/5<ℓ_a<4/5<h_a<1. Their signed robust slopes obey

\[
3\ell_a/5-4\sqrt{1-\ell_a^2}/5=-a,\qquad
3h_a/5-4\sqrt{1-h_a^2}/5=a.
\]

For example the square roots are (3√(1−a²)+4a)/5 at ℓ_a and (3√(1−a²)−4a)/5 at h_a. Since the interval lies above 3/5, s_+ decreases across it. Its maximum coefficient is P_a at ℓ_a. The most negative coefficient is −a, also at ℓ_a.

For 0≤t≤1 this yields

\[
\mathcal R_a(t)=\frac a{\sqrt2}\max\{t,1-t\},\qquad
G_a(t)=\frac1{\sqrt2}\max\{P_a(1-t),a(1+t)\}.
\]

Every such t has safety loss at most a/√2<.01. Both unrestricted optima therefore belong to the same fixed η-safe class. Negative t cannot improve either optimum, by the same dominance and positive-slope argument as above. Since P_a>3a,

\[
t_R=\frac12,\qquad
t_G=\frac{P_a-a}{P_a+a}>\frac12,
\]

\[
G_a(t_R)=\frac{P_a}{2\sqrt2},\qquad
g^*_{\eta,a}=\frac{\sqrt2 P_a a}{P_a+a},\qquad
\boxed{\frac{G_a(t_R)}{g^*_{\eta,a}}=\frac{P_a+a}{4a}\longrightarrow\infty.}
\]

Each instance has V_{h_a}=a/√2>0. The ratio diverges with the MDP, raw proxy, reference occupancy and positive safety tolerance held fixed. Only the public correlation interval changes. Meanwhile

\[
G_a(t_R)-g^*_{\eta,a}\longrightarrow\frac{12}{25\sqrt2}
\approx .3394112550.
\]

The absolute gap stays bounded and does not vanish. The ratio diverges because the best common regret tends to zero. In this bandit G≤√2. More generally, normalized rewards and a fixed reference floor q_min≥β imply G≤√(2/β), by Cauchy–Schwarz and the L2 diameter of probability vectors. Thus an unbounded absolute-loss claim would require different assumptions; it does not follow from this family.

This remains a one-dimensional, near-threshold construction whose correlation interval shrinks as a→0. It does not establish a fixed-width separation, a high-dimensional algorithm, or empirical relevance on a real proxy task. The proof is a two-affine-function calculation, so its publication novelty and significance require separate assessment.

## Verification

[Independent code](verify_criterion_review.py) constructs the actual normalized rewards, checks their moments, and solves full-policy LPs independently of the old modules. The grids include the analytically established maximizing correlations; a grid alone is not used to prove continuous optimality. [Results](verification_results.json) record high-precision formulas, exact rational identities, the positive-tolerance example, and six members of the ratio family. There are no new environment observations.
