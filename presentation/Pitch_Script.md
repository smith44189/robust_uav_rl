# Pitch Script — Teaching Drones to Trust the Right Signals

> 5분 발표용 · 총 목표 305초 (~5.1분) · 영어 대사 + 한국어 딜리버리 노트
> 대사는 슬라이드 발표자 노트(PowerPoint Presenter View)에도 삽입됨.


## Slide 1 — Title  *(~15s)*

**Say:**  Good morning. What happens when an enemy doesn't jam your drone with brute force, but quietly lies to it? My work — Teaching Drones to Trust the Right Signals — builds autonomy that survives exactly that.

**딜리버리:**  천천히, 청중 눈 맞추며. 'quietly lies to it'에서 한 박자 쉬고 강조. 제목은 읽지 말고 던지듯.


## Slide 2 — Background  *(~30s)*

**Say:**  Electronic warfare is changing. Old jamming was brute force: overpower the signal, loud and easy to detect. The new threat is cognitive — the enemy learns your drone's AI and feeds it believable false information. So our autonomy can't just handle random noise; it has to survive the smartest deception a thinking adversary can invent.

**딜리버리:**  'brute force → cognitive' 대비를 손동작으로. 마지막 문장이 이 발표의 미션 선언 — 힘줘서.


## Slide 3 — Problem  *(~35s)*

**Say:**  Here is the concrete problem. A reconnaissance drone must fly to its targets, but the jammer spoofs its GPS. The drone still sees a position — it is just the wrong one. Its body is untouched; only its eyes are fooled. Speed and attitude sensors stay honest — only GPS is a lie. Our goal: keep tracking the true target even while perception is actively hijacked.

**딜리버리:**  오른쪽 그림 가리키며: 초록=진짜, 빨강=속은 위치. 'only its eyes are fooled'가 핵심 직관 — 또박또박.


## Slide 4 — How it works (game)  *(~35s)*

**Say:**  We frame this as a two-player game. The true state goes to the jammer, who adds a deception vector. The drone sees a fake position and acts on it — but here is the key: it is scored on the truth it cannot see. The drone minimizes tracking failure, the jammer maximizes it, but the lie must be physically plausible — bounded in size and drift rate, like real GPS spoofing.

**딜리버리:**  흐름도를 왼→오로 손으로 훑기. 'scored on the truth it cannot see'에서 멈춤 — 게임의 반전 포인트.


## Slide 5 — Method  *(~30s)*

**Say:**  How do we train that? Adversarial reinforcement learning. Instead of random noise, the drone trains against an AI jammer that keeps getting smarter. They improve together, in a zero-sum game. At equilibrium, the drone is robust to the worst realistic deception — a worst-case, H-infinity guarantee.

**딜리버리:**  'against an AI jammer that keeps getting smarter'가 AI 활용의 핵심 — 강조. H-infinity는 이름만 언급, 수식 금지.


## Slide 6 — Key idea 1 — asymmetry  *(~30s)*

**Say:**  Two ideas make it work. First: train with privilege, deploy blind. In simulation we know the truth; the real drone will not. So we split the roles. The player — the actor — practices blind, exactly like the deployed drone. The coach — the critic — sees the truth, but only during training. A truth-aware coach guides a blind player.

**딜리버리:**  player/coach 비유로 쉽게. 오른쪽 파랑(player)·초록(coach) 박스 가리키기. 'only during training' 강조.


## Slide 7 — Key idea 2 — novelty  *(~42s)*

**Say:**  Second — and this is our contribution. Existing methods give the coach only the truth. But the deception itself is information: how far, and which way, am I being fooled? Truth alone hides how the lie built up over time — a blind spot the theory calls aliasing. So we give the coach both: the truth and what the drone actually saw. Now it reads the accumulated deception and grades the player correctly — an unbiased critic, grounded in 2025 theory.

**딜리버리:**  가장 중요한 슬라이드 — 가장 또렷하게, 살짝 느리게. 'the deception itself is information' 한 박자 쉼. 'we give the coach BOTH'에서 두 손 모으는 제스처. novelty임을 분명히.


## Slide 8 — Results  *(~35s)*

**Say:**  Does it pay off? Under random jamming, even an undefended AI copes — everyone looks fine. But as the attack gets smarter, the undefended AI collapses, and so does the truth-only critic. Ours — the blue line — stays low across every attack. Under the smartest, worst-case attack, our policy has two-point-seven times less tracking failure than an undefended AI.

**딜리버리:**  그래프 곡선을 손으로 따라가며: 왼쪽(평시)엔 다 낮다 → 오른쪽으로 갈수록 빨강·회색 치솟고 파랑만 낮게. '2.7x' 또박또박.


## Slide 9 — Results & discussion  *(~30s)*

**Say:**  And here is why. As the lie accumulates, our policy stays flat — while the truth-only critic collapses. That is the blind spot, confirmed. Now, an honest trade-off: our policy is slightly more cautious in peacetime, but decisively safer under attack. For safety-critical electronic warfare, the worst case is what matters.

**딜리버리:**  정직한 trade-off를 먼저 인정 → 그래서 더 신뢰감. 'the worst case is what matters'로 마무리 톤.


## Slide 10 — Conclusion  *(~23s)*

**Say:**  To conclude: cognitive threats demand cognitive robustness. We built a drone policy robust to a learning deceiver, with a theoretically grounded critic — robust where it counts: two-point-seven times safer under the smartest attack. Next, we will add detect-and-adapt to recover full peacetime performance. Thank you.

**딜리버리:**  속도 살짝 올려 힘있게. 'Thank you' 후 Q&A 자신있게 대기. 총 5분 목표.


---

## 예상 질의응답 (Q&A 대비 — 심사 항목 'Q&A responsiveness')

**Q1. Why not simply train with random noise (domain randomization)?**
A. We did — it is one of our baselines (DR-TD3). Under random jamming it looks
fine, but under the worst-case learned attack it collapses just like the
undefended AI. Averaging over random noise does not cover the worst case, which
is exactly what a cognitive adversary exploits.

**Q2. The robustness tax — isn't the peacetime cost a problem?**
A. Honestly, yes: our policy is more cautious when there's no attack. But for
safety-critical EW the worst case dominates. And our next step, detect-and-adapt,
recovers peacetime performance by sensing whether it is under attack.

**Q3. How realistic is the deception model?**
A. It is bounded by measured covert GPS-spoofing limits — magnitude around one
meter and a limited pull-off rate — so the attack is physically plausible, not an
arbitrary vector.

**Q4. What exactly is the AI novelty over prior asymmetric actor-critic?**
A. Prior work feeds the critic only the true state. We feed it the true state AND
the drone's (spoofed) observation. That removes an aliasing blind spot and makes
the critic unbiased — grounded in ICML-2025 asymmetric actor-critic theory.

**Q5. Does this transfer to real hardware?**
A. We train in a Crazyflie-matched simulator (gym-pybullet-drones) with physics
parameters from the reference paper. Hardware-in-the-loop is the planned next step.

**Q6. Single adversary — could the policy overfit to one attacker?**
A. Possible; that is why we evaluate against a *newly trained* best-response
attacker, not the training partner. Training against an adversary population is
future work to further reduce overfitting.

**Q7. What does 'tracking failure' mean on the y-axis?**
A. Per-step deviation from the true target (position + attitude cost). Lower is
better. We use per-step, not cumulative, so early-crash policies are not unfairly
flattered.
