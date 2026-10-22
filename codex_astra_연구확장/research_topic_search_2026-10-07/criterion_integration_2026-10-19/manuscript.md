# Robust Value Regret Does Not Control Common Reward Regret

Research draft | 19 October 2026 | Finite MDPs with correlated proxy rewards

**Abstract.** A policy can be nearly optimal for a regret criterion built from worst-case policy values and still be far from optimal when evaluated against an oracle using the same realized reward. We quantify this distinction within a raw Pearson correlation model of proxy rewards. In a fixed two-context MDP, with a fixed proxy, full-support reference occupancy, and positive safety tolerance, we construct correlation intervals for which every fixed-factor approximate robust-value solution with factor less than two has an unbounded common-reward regret ratio. Its excess common regret remains bounded away from zero. An exact tradeoff curve characterizes the factor and additive precision needed to admit a common-regret optimum. The intervals shrink around a safety threshold, so this is a specific criterion-mismatch result rather than an unbounded absolute-loss claim. We also explain why correlation endpoint reduction and a robust-value safety-price identity do not transfer. For the common-reward objective, an explicit reward cover retains the full policy comparator and provides safety and a computable gap to the optimum at the same safety tolerance. Model-transfer bounds account for changes in the reference occupancy and reward normalization. Existing small-model computations illustrate the certificates; their scope does not establish efficient general learning.

## 1 The criterion is part of the guarantee

A correlated proxy describes uncertainty about which reward is correct. A policy-quality criterion specifies which decisions are good under that uncertainty. These are separate choices. Optimizing a worst-case value, comparing separately worst-case values, and comparing policies under one common realized reward need not return the same decision.

For correlation $r$, let $F_r(\mu)$ be a policy's worst guaranteed return and $V_r=\max_{\nu}F_r(\nu)$. Robust-value regret is $\mathcal R(\mu)=\sup_r[V_r-F_r(\mu)]$. Both policies receive a worst-case evaluation, potentially from different rewards. In contrast, common-reward regret is $G(\mu)=\sup_{r,Z}\max_{\nu}(\nu-\mu)^T Z$: the comparator and candidate use the same $Z$. We retain all stationary randomized policies as decisions and an unrestricted inner oracle. Safety constrains only the candidate's loss relative to a fixed reference.

Common-reward minimax regret is established in reward-uncertain MDPs [1]. The robust-value criterion is explicitly suggested for uncertain correlation in Appendix I of Liu, Sun, and Zheng [2]. Our question is whether accuracy for that criterion supplies accuracy for common-reward regret while preserving baseline safety. The answer is negative even without transition estimation or a finite candidate bank.

The main contribution is a realizable quantitative counterexample with a complete approximate-solution guarantee, followed by its exact tradeoff curve. The proof is elementary once the reward geometry is reduced to scalar slopes. Its value is to identify precisely which guarantee cannot be transferred. The computation and transfer results specialize established minimax-regret and perturbation methods; they supply a correct route for the common-reward target, rather than a new general optimization principle.

<!-- pagebreak -->

## 2 Raw correlation and the common reward objective

Consider a finite discounted MDP. Occupancies are normalized to mass one, and their full feasible set is $\mathcal U=\{\mu\ge0:E\mu=b\}$, where $b=(1-\gamma)d_0$. Fix $q\in\mathcal U$ with every coordinate positive. The operational raw proxy is centered and normalized under $q$, giving $q^Tw=0$ and $q^T(w\odot w)=1$. The reward set is

$$
\mathcal Z_r=\{Z:q^TZ=0,\ q^T(Z\odot Z)=1,\ q^T(w\odot Z)=r\},\quad r\in[\ell,h].
$$

Assume $0<\ell\le h<1$ and a nonzero residual reward space. Write $D=\operatorname{diag}(\sqrt q)$, $m=\sqrt q$, $v=Dw$, and $T=I-mm^T-vv^T$. For any occupancy put $z_\mu=D^{-1}(\mu-q)$, $x_\mu=v^Tz_\mu$, and $p_\mu=Tz_\mu$. Parameterizing $DZ=rv+\sqrt{1-r^2}u$, with $u\perp m,v$ and $\Vert u\Vert=1$, gives

$$
F_r(\mu)=r x_\mu-\sqrt{1-r^2}\Vert p_\mu\Vert.
$$

The same parameterization yields the common-reward oracle exactly:

$$
G_r(\mu)=\max_{\nu\in\mathcal U}\{r(x_\nu-x_\mu)+\sqrt{1-r^2}\Vert p_\nu-p_\mu\Vert\},\quad G=\sup_rG_r.
$$

For robust-value regret the final norm instead becomes $\Vert p_\mu\Vert-\Vert p_\nu\Vert$. The triangle inequality proves $G(\mu)\ge\mathcal R(\mu)$, but this pointwise comparison does not order the two criteria's optimizers. Also, $\mathcal R$ is not generally maximin over the union reward set: its benchmark $V_r$ changes with $r$.

Define $C(\mu)=\sup_{r,Z}-(\mu-q)^TZ$ and $\mathcal S_\eta=\{\mu\in\mathcal U:C(\mu)\le\eta\}$. The target value is $g_\eta^*=\min_{\mathcal S_\eta}G$. The inner comparator stays unrestricted even when the outer decision is safe. Safety means loss under admissible rewards, rather than a physical collision constraint.

For geometric context, let $K=\ker(ED)$, $a_K=\operatorname{Proj}_Kv$, and $c=\Vert a_K\Vert<1$. At a fixed $r$, the convex hull of the projected rewards is

$$
\mathcal E_r=\{g\in K:\Vert g\Vert^2+(r-a_K^Tg)^2/(1-c^2)\le1\}.
$$

A one-dimensional complementary space can give only the ellipsoid boundary as the actual image; its hull preserves all linear comparisons. The interval uses the union of these correlation-specific sets. Reimposing the same numerical raw correlation after changing the proxy by a policy-irrelevant component changes this information model. The construction below fixes the raw score itself.

<!-- pagebreak -->

## 3 A fixed safe MDP with an unbounded regret ratio

Use two equiprobable contexts, two self-looping actions in the first context, and one self-looping action in the second, with fixed $\gamma=1/2$. The full occupancy class is

$$
q=(1/4,1/4,1/2),\qquad \mu(t)=(1/4+t/4,1/4-t/4,1/2),\quad -1\le t\le1.
$$

Let $k_0=(1,-1,0)/\sqrt2$ and $u=(1/2,1/2,-1/\sqrt2)$. Together with $m=\sqrt q$ these are orthonormal. Fix $v=(3k_0+4u)/5$, $e=(4k_0-3u)/5$, and $w=D^{-1}v$. The complete reward set at $r$ contains exactly $DZ_\pm=rv\pm\sqrt{1-r^2}e$. Its two reference-relative return slopes are

$$
s_\pm(r)=(3r\pm4\sqrt{1-r^2})/(5\sqrt2).
$$

Fix the safety tolerance $\eta=1/100$. For $0<a\le1/100$ vary only the correlation interval:

$$
\ell_a=(4\sqrt{1-a^2}-3a)/5,\qquad h_a=(4\sqrt{1-a^2}+3a)/5.
$$

Put $P_a=(24\sqrt{1-a^2}+7a)/25$. The minimum slope is $-a/\sqrt2$ at $\ell_a$ and the maximum slope is $P_a/\sqrt2$, also at $\ell_a$. The minus slope at $h_a$ is $a/\sqrt2$, so $V_{h_a}>0$ in every instance. For $t\in[0,1]$ the exact objectives reduce to

$$
\mathcal R_a(t)=a\max\{t,1-t\}/\sqrt2,\qquad
G_a(t)=\max\{P_a(1-t),a(1+t)\}/\sqrt2.
$$

Every policy in this nonnegative interval is safe because $C_a(t)=at/\sqrt2<\eta$. Negative policies cannot improve either optimum. Consequently the unique robust-value optimum is $t_R=1/2$, whereas

$$
t_G=(P_a-a)/(P_a+a),\quad g_{\eta,a}^*=\sqrt2P_aa/(P_a+a),\quad
\frac{G_a(t_R)}{g_{\eta,a}^*}=\frac{P_a+a}{4a}.
$$

**Theorem 1.** In this fixed MDP, with the proxy, reference, and positive safety tolerance fixed, the regret ratio above tends to infinity as $a\downarrow0$. Moreover $G_a(t_R)-g_{\eta,a}^*\to12/(25\sqrt2)>0$.

The correlation width is $6a/5$ and shrinks around the fixed threshold $4/5$. The optimal common regret tends to zero; the absolute gap stays bounded. At $a=.01$, $G_a(t_R)=.340384233$ and $g_{\eta,a}^*=.013996753$, a ratio of $24.3188$. This is a criterion mismatch in an exactly known small MDP, not an assertion of general computational hardness or an empirically measured real-task loss.

<!-- pagebreak -->

## 4 The separation survives approximate robust value optimization

The preceding result might seem dependent on selecting one exact optimizer. The full tradeoff curve removes that concern. Write $P=P_a$, $\mathcal R_a^*=a/(2\sqrt2)$, and, for $k\ge1$, define

$$
\Psi_a(k)=\min\{G_a(t):t\in\mathcal S_\eta,\ \mathcal R_a(t)\le k\mathcal R_a^*\},\qquad
k_c=2(P-a)/(P+a).
$$

**Theorem 2.** For $1\le k\le k_c$, $\Psi_a(k)=P(1-k/2)/\sqrt2$. For $k\ge k_c$, $\Psi_a(k)=g_{\eta,a}^*$. A minimizing policy is $t_k=\min\{k/2,t_G\}$. Thus for every fixed $1\le k<2$, all safe $k$-approximate robust-value optimizers have a divergent common-regret ratio. For sufficiently small $a$,

$$
\Psi_a(k)/g_{\eta,a}^*=(2-k)(P+a)/(4a),\qquad
\Psi_a(k)-g_{\eta,a}^*\longrightarrow12(2-k)/(25\sqrt2).
$$

**Proof of Theorems 1 and 2.** The minus slope increases across the interval, and the plus slope decreases because $\ell_a>3/5$. Substitution at the endpoints gives the two affine branches in Section 3. For $t<0$, the high endpoint has $V_h=a/\sqrt2$ and $F_h(t)=ts_+(h)<0$, so $\mathcal R_a(t)>a/\sqrt2$. Such policies cannot be $k$-approximate for $k<2$. For nonnegative policies the approximation set is exactly $[1-k/2,k/2]$, and safety does not cut this interval. Common regret decreases until its two branches intersect at $t_G>1/2$ and increases afterwards. Its constrained optimum is therefore at $\min(k/2,t_G)$. For $k\ge2$, $t_G$ remains feasible. Negative policies have even larger positive-slope regret and cannot improve this value. Substituting the intersection and taking $P_a\to24/25$ proves both limits.

An additive error guarantee behaves differently. The smallest relaxation $\delta$ in $\mathcal R\le\mathcal R^*+\delta$ that admits $t_G$ is

$$
\delta_c=a(P_a-3a)/(2\sqrt2(P_a+a)).
$$

For fixed absolute $\delta>0$, this threshold is eventually crossed. The impossibility concerns relative accuracy below factor two, or additive precision proportional to $a$, not all solvers with a fixed absolute tolerance. In this family, the proxy maximizer $t=1$ is safe, has $\mathcal R=2\mathcal R^*$, and satisfies $G_a(1)/g_{\eta,a}^*=1+a/P_a\to1$.

![Exact tradeoff at a equal to 0.01](figures/criterion_frontier.png)

Figure 1. The best common regret achievable within a robust-value approximation budget. At factor 1.5 even the best eligible policy has ratio at least 12.1594. The curve is analytic, with full occupancy LP cross-checks; it is not a sampled learning experiment.

<!-- pagebreak -->

## 5 Endpoint rules and exact computation

The same bandit also separates continuous correlation optimization from endpoint optimization. On $[\ell,h]=[5/13,4/5]$ the largest positive slope occurs at the interior correlation $r=3/5$. Exact common regret and its endpoint approximation are

$$
G(t)=\max\{1-t,(33/65)(1+t)\}/\sqrt2,
$$

$$
G_E(t)=\max\{(63/65)(1-t),(33/65)(1+t)\}/\sqrt2.
$$

The exact minimizer is $t_G=16/49$ with value $.476214771$, while the endpoint minimizer $t_E=5/16$ reports $.471177884$ but has true regret $.486135912$. Failure therefore affects the globally optimized returned policy, not only arbitrary-policy evaluation.

The failure persists for a positive safety tolerance. At $\eta=.02$, the safe interval is $[-\sqrt2\eta,65\sqrt2\eta/33]$. Its exact common-regret optimum is

$$
g_\eta^*=1/\sqrt2-(65/33)\eta=.667712842.
$$

Here $F_h(t)=0$ for every nonnegative $t$, so $V_h=\max_{\mathcal S_\eta}F_h=0$. A mechanical transfer of the robust-value safety-price formula would incorrectly return the unrestricted common optimum $.476214771$. Using the optimized high-end common regret instead gives $.641004328$, still too small. The old identity remains valid for its original criterion and follows from a generic two-loss cap identity. No error in the cited proxy paper [2] is implied: its Appendix I proposes the robust-value target, not our later endpoint or price claims.

For general MDPs the exact scalar support needed for any fixed comparator is

$$
\phi(A,B)=\max_{r\in[\ell,h]}\{Ar+B\sqrt{1-r^2}\},\qquad B\ge0.
$$

If $A,B>0$, clip $A/\sqrt{A^2+B^2}$ to the interval; if $A\le0$, use $\ell$; the case $B=0$ is linear. Also

$$
\phi(A,B)=\min_{\lambda,\rho\ge0}\{h\lambda-\ell\rho+\sqrt{(A-\lambda+\rho)^2+B^2}\}.
$$

This disk-and-strip support dual gives an exact SOCP with one cone per comparator vertex. It may have exponentially many vertices. Exact fixed-policy evaluation is weakly NP-hard even in a restricted contextual-bandit construction with rational raw moments and an instance-dependent singleton correlation. The reduction encodes PARTITION through $G_r(q)=1$ exactly when a signed sum hits a target. It does not establish fixed-correlation hardness, constant-accuracy hardness, or hardness of finding an optimizing policy. Ellipsoidal evaluation hardness and conic comparator cuts are established [3]; the direct reduction realizes a particular correlated-proxy subclass.

<!-- pagebreak -->

## 6 A certificate with the full policy comparator

For a known model, finite attainable rewards provide both a relaxation lower bound and an omitted-direction upper bound. Let $\mathcal V=T\ker(ED)$ have positive dimension. Relevant rewards can be represented by $Z_{\theta,u}=D^{-1}(\cos\theta v+\sin\theta u)$, where $u$ ranges over the unit sphere of $\mathcal V$ and $\theta\in[\arccos h,\arccos\ell]$. Cover the sphere to angular error $\alpha$ and include correlation-angle endpoints in a grid with maximum gap $\Delta$.

Each grid reward $Z_j$ is admissible. Compute $H_j=\max_{\nu\in\mathcal U}\nu^TZ_j$ using an ordinary MDP LP, and set $G_N(\mu)=\max_j(H_j-\mu^TZ_j)$ and $C_N(\mu)=\max_j-(\mu-q)^TZ_j$. With $\kappa=\sec(\Delta/2)$, $\delta=1-\cos\alpha$, and $s=\sqrt{1-\ell^2}$,

$$
G_N(\mu)\le G(\mu)\le\kappa G_N(\mu)+s\delta H_\mu,
$$

$$
\max(0,C(\mu))\le\kappa\max(0,C_N(\mu))+s\delta R_\mu.
$$

Here $R_\mu\ge\Vert TD^{-1}(\mu-q)\Vert$ and $H_\mu\ge\max_\nu\Vert TD^{-1}(\nu-\mu)\Vert$. For $B=TD^{-1}$ with columns $B_i$, a flow-sensitive radius is another ordinary support LP:

$$
H_\mu=\max_{\nu\in\mathcal U}\sum_i\nu_i\Vert B_i-B\mu\Vert.
$$

**Theorem 3.** For fixed $\eta>0$, solve the sampled LP $v_N=\min_{C_N\le\eta}G_N$. Evaluate the optimizer's exact safety using $C=\phi(-x_\mu,\Vert p_\mu\Vert)$. If necessary mix its occupancy toward $q$ by fraction $\lambda=\eta/\max(0,C)$; otherwise use $\lambda=1$. Recover a stationary policy from $\widehat\mu=q+\lambda(\mu_N-q)$. Then it is safe and

$$
v_N\le g_\eta^*\le G(\widehat\mu)\le U_N,
\qquad U_N=\kappa G_N(\widehat\mu)+s\delta H_{\widehat\mu}.
$$

As both cover resolutions vanish, $U_N-v_N\to0$ with exact LP solves. The comparison remains to the original same-$\eta$ optimum over all policies.

**Proof outline.** A nearest direction loses at most $s\delta\Vert p\Vert$. A correlation-angle vector lies in the nonnegative span of adjacent grid vectors with coefficient sum at most $\kappa$. This proves the two upper bounds; safety needs zero clipping. The sampled feasible set contains the true safe set, giving the lower bound. Safety is positively homogeneous about $q$, which proves occupancy repair. Its mixed fraction tends to zero for fixed positive $\eta$, and convexity of $G_N$ gives convergence. Jensen's inequality proves the flow radius.

A cube cover uses $(2N+1)^d-(2N-1)^d$ directions in residual dimension $d$: the method remains exponential in $d$. Support and master LP residuals, discarded-subspace errors, and numerical guards must be added in implementation. This specializes existing scenario and missing-value certificates [1,4,5]; it is not a dimension-independent algorithm. Radial convergence at $\eta=0$ is not claimed.

<!-- pagebreak -->

## 7 Moving model geometry and the existing evidence

When transitions change, the reference occupancy and the raw proxy normalization change too. Let $P,Q$ share the raw proxy, reference policy, initial distribution, discount, and correlation interval. Suppose the reference coordinates are uniformly at least $\beta>0$ and raw proxy standard deviations at least $\sigma_0>0$ across the public model class and fitted center. If the maximum transition-row $L_1$ error is $e$, same-policy occupancies differ by at most $d_P=\min\{2,\gamma e/(1-\gamma)\}$. Smooth normalization and the full ambient projection $T$ give explicit finite constants with

$$
\sup_\pi\lvert G_P(\pi)-G_Q(\pi)\rvert\le\Delta_G,\qquad
\sup_\pi\lvert C_P(\pi)-C_Q(\pi)\rvert\le\Delta_C.
$$

Both errors are $O(d_P)$ under the stated floors. Each model defines its own $q$-normalized reward ambiguity; this does not transport a fixed physical reward vector. The comparator remains the same unrestricted stationary-policy class, evaluated in its respective model, with changing occupancies. Explicit constants and their derivation appear in the accompanying technical source.

**Proposition 4.** Suppose $\Delta_C<\eta$ and a policy is nominally $(\eta-\Delta_C)$-safe and within $\xi$ of that nominal optimum. It is safe in $P$ and

$$
G_P(\widehat\pi)-g_\eta^*(P)\le\xi+2\Delta_G+
\frac{2\Delta_C}{\eta+\Delta_C}G_Q(\pi_0).
$$

To prove it, transport an actual same-$\eta$ optimizer into $Q$, where its loss is at most $\eta+\Delta_C$. Mix its nominal occupancy toward $q_Q$ by $(\eta-\Delta_C)/(\eta+\Delta_C)$ and use convexity and uniform transfer. Mixing action probabilities is not identified with mixing occupancies. An alternative computable bracket uses a nominal optimum lower bound at $\eta+\Delta_C$ and a returned-policy upper bound at $\eta-\Delta_C$, shifted by $\Delta_G$.

Existing computations provide three distinct kinds of evidence:

| Setting | Result | Scope |
|---|---|---|
| Five known small MDPs | All five certified at safety .05 and gap .05 | Full comparator, reward cover |
| One unknown transition probability | 67 of 80 jointly certified | Specialized family certificate |
| Given relative-error model classes | 9 of 12 certified | No data-acquisition efficiency claim |

In the known models, certified excess-regret bounds ranged from .010023 to .045104. The largest combined correlation and direction grid contained 13,842 rewards. In the unknown-probability experiment, there were 13,998,592 historical simulated observations. Thirteen runs were censored: eight met the actual performance target without certification and five did not. Actual safety violations were zero. This experiment used a specialized one-parameter confidence-set certificate, rather than implementing the general two-solve transfer construction.

The general constants can be uninformative: one previously checked rare-visits perturbation changed regret by at most .001175 on inspected policies while its explicit model-pair bound was 7.99014. The present frontier checks used no new environment observations. Earlier calibration and paired-prior experiments optimize $\mathcal R$ and are not evidence of learning performance for $G$.

<!-- pagebreak -->

## 8 Interpretation and relation to earlier work

The practical conclusion is about the meaning of an optimization guarantee. A highly accurate robust-value compromise can systematically exclude policies with much smaller realized-reward regret. The counterexample uses the full policy class, normalized actual rewards, a fixed positive tolerance, and a nonzero high-correlation benchmark. Its exact frontier makes the approximation qualification explicit. It does not say that robust-value regret is an invalid objective; it says that the objective answers a different question.

The construction is deliberately narrow. The interval width tends to zero, its high-end robust benchmark and best common regret tend to zero, and there is only one decision coordinate. The ratio is unbounded, while the absolute gap approaches a finite positive number. A fixed absolute numerical tolerance eventually permits a common-regret optimum. These facts delimit the conclusion and motivate treating it as a precise theoretical warning rather than broad empirical evidence against proxy optimization.

Common-reward minimax regret, scenario generation, and error control from incomplete value representations precede this work [1,4,5]. Ellipsoidal support cones and fixed-candidate evaluation hardness also precede it [3]. The midpoint approximation result for a linear center objective in [3] is compatible with our result: an R-optimal compromise is not a midpoint linear-objective solution. Our repeated factor two concerns approximation of a different objective, not a contradiction of that result. Weighted reward projection is established in reward-comparison work [6,7]; here the raw moment promise specifies the projected uncertainty set.

The principal result is the explicit failure of approximation transfer in the correlated-proxy model. The certificate and moving-model results describe how to target common regret correctly, with costs and assumptions kept visible. The current evidence supports a focused theoretical note. It does not yet supply a scalable general algorithm, a minimax-optimal learning rate, or a real proxy task where the distinction changes a consequential decision.

## References

[1] K. Regan and C. Boutilier. Regret-based Reward Elicitation for Markov Decision Processes. UAI, 2009. [Paper](https://www.cs.toronto.edu/~cebly/Papers/Regan_Boutilier_uai09.pdf).

[2] Z. Liu, X. Sun, and Z. Zheng. Robust Optimization for Mitigating Reward Hacking with Correlated Proxies. 2026, Appendix I. [Paper](https://arxiv.org/html/2604.12086v1).

[3] A. Chassein and M. Goerigk. Minmax regret combinatorial optimization problems with ellipsoidal uncertainty sets. European Journal of Operational Research, 2017. [Author manuscript](https://eprints.lancs.ac.uk/id/eprint/82586/1/source.pdf).

[4] K. Regan and C. Boutilier. Robust Policy Computation in Reward-uncertain MDPs using Nondominated Policies. AAAI, 2010. [Paper](https://www.cs.toronto.edu/~cebly/Papers/Regan_Boutilier_aaai10.pdf).

[5] K. Regan and C. Boutilier. Robust Online Optimization of Reward-uncertain MDPs. IJCAI, 2011. [Paper](https://www.cs.toronto.edu/~cebly/Papers/ReganBoutilier_onlineMDP_ijcai11.pdf).

[6] STARC: A General Framework for Quantifying Differences Between Reward Functions. ICLR, 2024. [Paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/20bd42d82998bc61732c00452228e814-Paper-Conference.pdf).

[7] Goodhart's Law in Reinforcement Learning. ICLR, 2024. [Paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/6ad68a54eaa8f9bf6ac698b02ec05048-Paper-Conference.pdf).
