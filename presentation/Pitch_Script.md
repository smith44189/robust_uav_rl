# Pitch Script — Teaching Drones to Trust the Right Signals

> 5분 발표 · 총 목표 300초 (~5.0분) · 영어 대사 + 한국어 딜리버리 노트
> 대사는 PowerPoint 발표자 노트에도 삽입됨. (v2: 방법 최소화, jamming/jargon 제거, novelty 이원화)


## Slide 1 — Title  *(~15s)*

**Say:**  Good morning. What happens when an enemy doesn't overpower your drone with brute force, but quietly lies to it? My work — Teaching Drones to Trust the Right Signals — builds autonomy that survives exactly that.

**딜리버리:**  천천히, 눈 맞추며. 'quietly lies to it'에서 한 박자 쉼. 제목은 읽지 말고 던지듯.


## Slide 2 — Background  *(~30s)*

**Say:**  Electronic warfare is changing. Conventional attack is brute force — drown the signal with raw power. Loud, and easy to detect. The modern threat is cognitive: deception. The enemy learns your drone's AI and feeds it a believable lie. So our autonomy can't just handle random noise — it has to survive the smartest lie a thinking adversary can craft.

**딜리버리:**  'brute force → deception' 대비를 손동작으로. 마지막 문장이 미션 선언 — 힘줘서. (물리적 방해 단어는 쓰지 말고 deception/spoofing으로 통일)


## Slide 3 — Problem  *(~35s)*

**Say:**  Here is the concrete problem. A reconnaissance drone must reach its targets, but the adversary spoofs its GPS. The drone still sees a position — it is just the wrong one. Its body is untouched; only its eyes are fooled. Speed and attitude sensors stay honest — only the GPS position is a lie. Our goal: keep reaching the true target even while perception is actively deceived.

**딜리버리:**  오른쪽 그림: 초록=진짜, 빨강=속은 위치. 'only its eyes are fooled'가 핵심 직관 — 또박또박.


## Slide 4 — The game  *(~35s)*

**Say:**  We frame this as a tug-of-war over one number — the tracking error. The drone pulls that error down; the adversary pulls it up. Same score, opposite directions — that's what zero-sum means. The catch is on the right: the drone is scored on the true position it cannot see. So to win, it must learn to distrust its own eyes.

**딜리버리:**  핵심 수정 슬라이드. 'one number'를 강조 — 목표는 하나, 방향만 반대. 'distrust its own eyes'로 마무리.


## Slide 5 — Method (1 slide)  *(~30s)*

**Say:**  How do we train that? Adversarial reinforcement learning. Instead of fixed or random deception, the drone trains against an AI adversary that keeps getting smarter. They compete and improve together, so the drone is pushed to handle ever-harder lies — and ends up robust to the worst realistic deception. We train in simulation, where we know the truth, and deploy on the drone, which only has its spoofed view.

**딜리버리:**  방법은 이 한 장뿐 — 개념만. 'an AI adversary that keeps getting smarter'가 AI 활용 핵심. 수식·용어 금지.


## Slide 6 — What's new (novelty ×2)  *(~35s)*

**Say:**  So what's new? Two firsts. First, a new threat model: prior robust methods treat the attack as physical force or noise. We model it as a deceiver that learns — attacking what the drone perceives, not its body. That's much closer to real cognitive electronic warfare. Second, we don't just test against average noise — we prove robustness against the single smartest attacker we can build. That's the standard for a real safety guarantee.

**딜리버리:**  novelty 슬라이드 — 가장 또렷하게. 왼쪽 카드=새 위협모델, 오른쪽 카드=worst-case 증명. 두 손으로 좌우 가리키며.


## Slide 7 — How we prove it  *(~35s)*

**Say:**  How do we prove that? A fair test needs the strongest possible attack. So for each finished drone, we freeze it — then train a brand-new adversary whose only job is to break that exact drone. That is its true worst case. If the drone stays on target even here, it is genuinely robust — not just lucky against noise.

**딜리버리:**  오른쪽 3단계 도식 위→아래로 손. 'freeze it → train its worst attacker → does it hold' 리듬 있게.


## Slide 8 — Results  *(~35s)*

**Say:**  And here is the payoff. Under random spoofing, every AI copes — they all look fine on the left. But as the attack gets smarter, conventional AI collapses — the gray and orange lines shoot up. Ours, the blue line, stays low across every attack. Under the worst-case attack, our drone has about two times less tracking failure than conventional AI.

**딜리버리:**  곡선을 손으로: 왼쪽(평시) 다 낮다 → 오른쪽 회색·주황 치솟고 파랑만 낮게. '~2×' 또박또박. (기존 2.7×에서 정정됨)


## Slide 9 — Scoreboard & trade-off  *(~30s)*

**Say:**  The same story in one number: under the worst-case attack, ours scores about half the failure of both a no-defense AI and a standard-robustness AI. And an honest trade-off — our drone is a little more cautious in peacetime, but decisively safer under attack. For safety-critical missions, the worst case is exactly what matters.

**딜리버리:**  큰 숫자 3개(10.5 / 20.8 / 19.8) 가리키기. trade-off를 먼저 인정 → 신뢰감. 마지막 문장 톤 올려 마무리 준비.


## Slide 10 — Conclusion  *(~20s)*

**Say:**  To conclude: cognitive threats demand cognitive robustness. We trained a drone robust to a deceiver that learns — with two firsts: a realistic deception threat model, and a proof against the worst-case attacker. Robust where it counts: about two times safer under the smartest attack. Next, detect-and-adapt to recover full peacetime performance. Thank you.

**딜리버리:**  속도 살짝 올려 힘있게. 'Thank you' 후 Q&A 자신있게. 총 ~5분.


---

## 예상 질의응답 (Q&A 대비)

**Q1. Why not just train with random deception?**
A. We did — it's one of our baselines ('standard robustness'). It looks fine
under random spoofing, but collapses under the worst-case attack, just like an
undefended AI. Averaging over random noise doesn't cover the worst case — which
is exactly what a learning adversary exploits.

**Q2. Isn't the peacetime trade-off a problem?**
A. Honestly, yes — our drone is more cautious when there's no attack. But for
safety-critical missions the worst case dominates. Our next step,
detect-and-adapt, senses whether it's under attack and recovers peacetime
performance.

**Q3. How realistic is the spoofing model?**
A. The lie is bounded by measured covert GPS-spoofing limits — about a meter of
offset and a limited drift rate — so it's physically plausible, not an arbitrary
jump. Note this is pure perception spoofing; we do not add physical noise.

**Q4. What makes the attacker 'worst-case'?**
A. We freeze the trained drone and train a fresh adversary whose only objective
is to break that specific drone. We never reuse the training partner — a
co-trained pair flatters itself. This is the standard worst-case evaluation.

**Q5. Does it transfer to real hardware?**
A. We train in a Crazyflie-matched physics simulator; parameters follow published
quadrotor work. Hardware-in-the-loop is the planned next step.

**Q6. What is 'tracking failure' on the axis?**
A. Per-step deviation from the true target — position and attitude. Lower is
better. Per-step (not cumulative) so an early crash isn't unfairly rewarded.

**Q7. Is this specific to GPS?**
A. No — the same idea covers any perception channel an adversary can deceive.
GPS position is the clearest, highest-impact case to demonstrate it.
