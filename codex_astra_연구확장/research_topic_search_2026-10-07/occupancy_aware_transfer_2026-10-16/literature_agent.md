# Primary-source audit: relative occupancy transfer and its limits

16 October 2026. Read-only review of the previous transfer argument; this file is new-stage work. Sources were checked against original papers or author manuscripts. No generic perturbation, confidence-set, or coverage principle below should be described as new.

The reset-kernel route is valid for the full stationary-policy comparator, including policies whose reset chain has transient states. Its useful specialization is a computable certificate for model-dependent Pearson reward ambiguity. It does not establish universal independence from rare visitation, optimal rates, or a new stationary-distribution perturbation theorem.

## 1. The primary tree theorem includes reducible chains

Anantharam and Tsoucas, *A proof of the Markov chain tree theorem*, Statistics & Probability Letters 8 (1989), 189–192, states the general finite-stochastic-matrix theorem on journal p. 190, equation (1). Its proof on p. 191 explicitly separates recurrent classes and transient states. Arborescences have maximal cardinality; their weights are products of transition probabilities. The theorem expresses the Cesàro limiting transition probabilities as ratios of sums of these weights. For one recurrent class, every positive-weight maximal arborescence is a spanning tree with S−1 edges. Transient roots have zero weight. [Original author-hosted paper](https://people.eecs.berkeley.edu/~ananth/1987-1989/MC_TreeTheorem.pdf).

The original general theorem is due to Leighton and Rivest, MIT-LCS-TM-249, November 1983. The official repository abstract confirms that its statement concerns a general finite Markov chain, rather than only an irreducible one. The 28 MB CSAIL scan exceeded the browser fetch limit; the complete 1989 original proof above was readable and supplies the needed reducible qualification. [MIT report record](https://dspace.mit.edu/entities/publication/56bc1a10-1ee1-4a61-a8a3-c2d08f1b7e28).

### Our specialization, derived from that established theorem

For a fixed stationary policy π and common initial distribution ρ, define

\[
R_M^\pi(s,s')=\gamma P_M^\pi(s,s')+(1-\gamma)\rho(s'),\qquad 0<\gamma<1.
\]

The normalized discounted state occupancy d_M^π solves d=dR_M^π. This reset chain is unichain even if ρ has zeros: every nonempty closed class must contain every state in supp(ρ), since each such reset transition has positive probability. Two disjoint closed classes are therefore impossible. Its recurrent class is precisely the set reachable from supp(ρ). Other states may be transient. If ρ is strictly positive on all states, the reset chain is irreducible for every π.

Suppose two models satisfy, for every state-action row and every off-diagonal next-state coordinate, the deterministic inequalities

\[
l_R R_Q(s'\mid s,a)\le R_P(s'\mid s,a)\le u_R R_Q(s'\mid s,a),
\qquad 0<l_R\le u_R<\infty.
\]

At a zero reference entry these inequalities require the other entry to be zero as well. Diagonal entries do not enter the tree products. Mixing these inequalities with the same π preserves them. If τ_j(M,π) is the root-j spanning-tree sum, every tree has S−1 factors, so

\[
l_R^{S-1}\tau_j(Q,\pi)\le\tau_j(P,\pi)\le u_R^{S-1}\tau_j(Q,\pi).
\]

Normalizing the tree sums gives

\[
\boxed{(l_R/u_R)^{S-1}d_Q^\pi(j)
\le d_P^\pi(j)\le(u_R/l_R)^{S-1}d_Q^\pi(j).}
\]

The same statement holds for state-action occupancy after multiplying by π(a|s). It is an inequality statement: no 0/0 ratio is formed for a transient state or an unused action. Shared support gives the same recurrent support for each compared pair. Bounds holding for every action row and every model in the confidence class hold for all stationary policies by algebra, without a union bound over policies. Different policies may have different recurrent supports.

For S=1 the exponent is zero and the occupancy comparison is exact. For larger S this elementary bound can be loose. It is a standard tree-theorem corollary, including its unichain extension, not a new general relative-perturbation result.

## 2. Direct relative stationary-distribution perturbation already exists

Thiede, Van Koten, and Weare, *Sharp entrywise perturbation bounds for Markov chains*, SIAM J. Matrix Anal. Appl. 36(3), 917–941 (2015), studies relative invariant-distribution error directly. Theorem 3 and Corollary 2, manuscript pp. 11–12, assume two stochastic matrices F,F̃ dominate a common **irreducible substochastic** matrix S₀. Their Corollary 2 gives

\[
\max_m|\log\pi_m(\widetilde F)-\log\pi_m(F)|
\le\sum_{i\ne j}\frac{|\widetilde F_{ij}-F_{ij}|}{Q_{ij}(S_0)}.
\]

Here Q is a specified hitting probability in the chain augmented with a cemetery state. Theorem 4 shows near-sharpness of these coefficients; Theorem 5 computes them in O(S³). A common irreducible lower matrix permits some support changes. Their introduction equation (6) also records earlier same-sparsity relative bounds. These results are closer to the reset-ratio idea than a generic absolute simulation lemma. [Full author manuscript](https://arxiv.org/pdf/1410.1431).

Do not apply the displayed logarithmic theorem directly on a policy-induced transient state: its positivity/irreducible-lower-matrix assumptions then fail. One can restrict to a verified common recurrent class, or use the general tree argument above. A public lower matrix that is irreducible at one policy need not stay irreducible over all policies.

O’Cinneide, *Entrywise perturbation theory and error analysis for Markov chains*, Numerische Mathematik 65 (1993), 109–120, gives a directly relevant prior result. Corollary 1 says that irreducible generators with off-diagonal relative error at most ε<1 have coordinatewise stationary relative error bounded by \(((1+\epsilon)/(1-\epsilon))^S-1\). This is a global relative-data result, not a q_min-based normwise one. The original journal-scan excerpt containing Corollary 1 and equations (2.8)–(2.9) was readable through search indexing; full-volume PDF retrieval exceeded the browser size limit. Consequently the exact general Theorem 1 and optimal constants were **not** independently checked here. [Original journal scan](https://gdz.sub.uni-goettingen.de/download/pdf/PPN362160546_0065/PPN362160546_0065.pdf).

An additional close paper, Xue (1997), *A note on entrywise perturbation theory for Markov chains*, explicitly sharpens O’Cinneide’s bound. Only its original publisher abstract was accessible here; do not cite an unchecked best-possible formula. [Publisher record and abstract](https://www.sciencedirect.com/science/article/pii/S0024379597800109).

## 3. Weighted simulation, coverage, and local variance are standard tools

Uehara and Sun, *Pessimistic Model-based Offline Reinforcement Learning under Partial Coverage*, has an occupancy-weighted simulation bound in Appendix G, Lemma 9, and a realizable-model confidence-set/pessimism guarantee in Theorem 1. Definition 1 controls squared transition-model error under the comparator occupancy relative to its data-distribution average, rather than through a minimum data probability. Remark 4 gives an L2 density-ratio alternative for factored MDPs. Theorem 1 is simultaneous over comparators in the policy class, but its numerical bound depends on the comparator’s coverage. The reward is fixed and bounded in this formulation. [Author manuscript, 52-page version](https://arxiv.org/pdf/2107.06226); [ICLR 2022 record](https://openreview.net/forum?id=tyrJsbKAe6).

For common-realized-reward regret, the oracle policy can vary with the adversarial reward. A useful uniform regret certificate must control all relevant oracle policies, or prove a valid restriction. A small coverage constant for one selected comparator does not bound that reward-wise supremum. The paper’s simultaneous statement does not make the worst relevant coverage constant small automatically. It also does not transport a model-dependent Pearson reward set without additional analysis.

Agarwal, Kakade, and Yang, *Model-Based Reinforcement Learning with a Generative Model is Minimax Optimal*, COLT 2020, already gives the componentwise resolvent identity in Lemma 3, propagated local variance in Lemma 5, and Bernstein control with a decoupling construction in Lemma 7 and Proposition 10. These are in Sections 4.1–4.2, PDF pp. 7–9. The assumptions include bounded known rewards and generative transition samples per state-action row. The value function depends on those samples, so fresh fixed-value concentration cannot simply be applied to it. These results establish that local variance and coordinatewise analysis can improve crude worst-row bounds; they do not directly establish changing-q Pearson regret certification. [Original proceedings paper](https://proceedings.mlr.press/v125/agarwal20b/agarwal20b.pdf).

## 4. Confidence classes and zero-support qualifications

The following are consequences of the proposed route, not new claims attributed to the papers.

- Compute the reset-entry ratios over the **entire confidence class** and an admissible nominal model. Ratios verified only at true/fitted endpoints or only for a policy bank are insufficient for a uniform all-model/all-policy assertion.
- An empirical zero transition count does not certify a structural zero. If one model can have a positive off-diagonal reset edge while another has zero, a positive finite multiplicative interval does not cover that pair. Either a public structural-support restriction, a valid positive lower interval, or another perturbation argument is needed.
- A positive initial probability ρ(s') gives a positive floor (1−γ)ρ(s') for that reset column, regardless of P. Root-only initialization does not supply this floor for all columns.
- Obtaining relative precision for an entry of size p may itself cost order 1/p observations at a fixed relative target. Removing an explicit q_min factor from a deterministic theorem does not remove all rare-event sample cost.
- Common support of each policy’s two reset kernels and full support of the **reference occupancy** are different conditions. Pearson moment constraints on a coordinate with q_i=0 do not constrain its reward. If an allowed comparator visits such a coordinate, the worst comparison can be unbounded. A support restriction must preserve the intended full comparator, or the benchmark changes.
- A global confidence event can support data-dependent selection and optional stopping. It must be constructed for the observation design and all allowed looks; deterministic all-policy transfer does not repair an invalid confidence allocation.

## 5. What can and cannot be removed from the previous q_min bound

The previous `common_regret_learning_2026-10-16/general_transfer_agent.md` controls the full operator B_q=T_qD_q⁻¹ in unweighted Euclidean norm. Its β⁻³ᐟ² term arises from an inverse-square-root derivative at q_i≥β. That argument throws away the actual policy-comparison weights. A sharper weighted or relative bound can avoid that particular worst-coordinate factor. It must retain some control of the reward geometry and of how policy occupancies compare with the reference q.

An explicit occupancy-level warning is useful. Let

\[
q_t=((1-t)/2,(1-t)/2,t),\quad a=(1,-1,0),
\quad\Delta=(-1/2,-1/2,1),\qquad0<t<1.
\]

The raw-proxy variance is 1−t, hence it need not vanish. With m_q=√q, v_q=D_q(a−qᵀa)/σ_q and T_q=I−m_qm_qᵀ−v_qv_qᵀ, the vector D_q⁻¹Δ is orthogonal to both m_q and v_q. Thus

\[
\|T_{q_t}D_{q_t}^{-1}\Delta\|_2
=\sqrt{\frac1{1-t}+\frac1t}
=\frac1{\sqrt{t(1-t)}}.
\]

The residual support at any fixed interior Pearson correlation r is therefore √(1−r²)/√(t(1−t)). It diverges as t→0 even with a well-conditioned proxy variance. This demonstrates that unrestricted rare-reference coordinates cannot be discarded from the reward geometry. It is an occupancy/reward-geometry example, **not** by itself an unknown-transition minimax lower bound or an MDP embedding.

All-policy quantities such as sup_π Σ_i μ_Q^π(i)²/q_Q(i), or sharper residual/difference analogues, can replace a bare minimum reference probability. They are coverage assumptions or computable geometric constants. They can still be large. A claim that the new result is universally q_min-free would be misleading unless all remaining constants and the observation model are stated.

## 6. A sufficient statistical cost for relative entry intervals

This subsection is an elementary derivation, not a new experiment or a necessary sample lower bound. Let A_rows be the number of unknown transition rows, each observed through N fixed IID next-state samples. Let J=A_rows S be the number of row-coordinate pairs and suppose every true coordinate obeys a public floor p≥p₀>0. Feasibility requires Sp₀≤1. Public structural-zero coordinates can instead be omitted, with J counting the remaining positive coordinates; an observed zero does not make a structural-zero assumption valid.

For 0<ρ_rel<1 set ε=ρ_rel/(1+ρ_rel), and let p̂ be a coordinate’s empirical frequency. The binomial multiplicative Chernoff inequality gives

\[
\Pr(|\widehat p-p|>\epsilon p)\le2\exp(-Np\epsilon^2/3).
\]

For completeness, if X is the sum of N Bernoulli(p) variables, independence and 1+x≤eˣ give

\[
\mathbb E[e^{\lambda X}]=(1-p+pe^\lambda)^N
\le\exp[Np(e^\lambda-1)].
\]

Exponential Markov inequality optimized at λ=log(1+ε) bounds the upper tail by exp(−Np[(1+ε)log(1+ε)−ε])≤exp(−Npε²/3). The analogous negative-λ optimization bounds the lower tail by exp(−Npε²/2), for 0<ε<1. A union bound over all J coordinates yields

\[
\Pr\left(\exists(s,a,s'):\ |\widehat p-p|>\epsilon p\right)
\le2J\exp(-Np_0\epsilon^2/3).
\]

On the complementary event,

\[
p\ge\frac{\widehat p}{1+\epsilon}\ge(1-\rho_{rel})\widehat p,
\qquad
p\le\frac{\widehat p}{1-\epsilon}=(1+\rho_{rel})\widehat p.
\]

Consequently a sufficient per-row fixed count is

\[
\boxed{N=\left\lceil\frac{3\log(2J/\delta)}{p_0\epsilon^2}\right\rceil.}
\]

The hypothetical total transition budget is A_rows N, not JN. No independence between coordinates is needed for the union bound; each row’s multinomial coordinates are individually binomial. Adding the common reset component preserves the interval with factors 1±ρ_rel. A fixed-N result is not an anytime result: repeated allowed counts need their own joint confidence allocation, or a valid confidence sequence.

The display may be enormous when both p₀ and ρ_rel are small. For example p₀=10⁻⁴, ρ_rel=10⁻⁴, J=36, and δ=0.05 require more than 2.18×10¹³ samples per row under this sufficient formula. This number is a conservative mathematical budget, **not** generated observations and **not** evidence that this cost is necessary. The relative deterministic certificate therefore must not be described as cheaper learning merely because an explicit q_min factor vanished.

## 7. Defensible scope of the continuation

The useful result to pursue is an explicit, computable unknown-model certificate that combines established relative reset-kernel perturbation with the exact common-reward Pearson support, changing reference q and raw-proxy normalization, and a lower/upper bracket for the full same-η comparator. Its practical value should be demonstrated on exactly the same confidence classes and data as the earlier certificate, including rare-reference cases and certification failures.

The existing literature already supplies occupancy weighting, relative invariant-distribution control, local-variance simulation, confidence-set pessimism, and coverage-based policy comparison. This audit does not establish that their particular combination for this reward ambiguity is novel enough for a venue. It does establish the correct citation and assumption boundaries, and removes irreducibility as an objection to the unichain tree specialization. No previous-stage source, data, protocol, or result file was changed.
