# Pitch Script — Teaching Drones to Trust the Right Signals

> 5분 발표 · 본문 11장 · 총 목표 300초 (~5.0분) · 영어 대사 + 한국어 딜리버리 노트
> 부록 A1/A2는 Q&A 대비 backup (대사 없음). PowerPoint 발표자 노트에도 대사 삽입됨.


## Slide 1 — Title  *(~12s)*

**Say:**  Good morning. What happens when an enemy doesn't overpower your drone with brute force, but quietly lies to it? My work — Teaching Drones to Trust the Right Signals — builds autonomy that survives exactly that.

**딜리버리:**  천천히, 눈 맞추며. 'quietly lies to it'에서 한 박자 쉼.


## Slide 2 — Background  *(~28s)*

**Say:**  Electronic warfare is changing. Conventional attack is brute force — drown the signal with raw power. Loud, easy to detect. The modern threat is cognitive: deception. The enemy learns your drone's AI and feeds it a believable lie. So our autonomy must survive the smartest lie a thinking adversary can craft — not just random noise.

**딜리버리:**  'brute force → deception' 대비를 손동작으로. 물리적 방해 단어는 쓰지 않음.


## Slide 3 — Problem  *(~30s)*

**Say:**  The concrete problem: a reconnaissance drone must reach its targets, but the adversary spoofs its GPS. It still sees a position — just the wrong one. Its body is untouched; only its eyes are fooled. Speed and attitude stay honest — only GPS is a lie. The goal: keep reaching the true target while perception is deceived.

**딜리버리:**  오른쪽 그림: 초록=진짜, 빨강=속은 위치. 'only its eyes are fooled' 또박또박.


## Slide 4 — The game (zero-sum)  *(~30s)*

**Say:**  We frame this as a two-player, zero-sum game over one number — the tracking error. The drone pulls it down, the adversary pulls it up. Formally, a zero-sum Markov game: the drone minimizes, the adversary maximizes, the same cost. The catch — the drone is scored on the true position it cannot see. So it must learn to distrust its own eyes.

**딜리버리:**  흐름도 왼→오. 'zero-sum Markov game' 밴드 짚기. 'distrust its own eyes'로 마무리.


## Slide 5 — RL in one picture (+POMDP)  *(~30s)*

**Say:**  How does it learn? Reinforcement learning — trial and error. The agent, our drone, takes an action, motor commands; the environment, flight physics, returns a new state and a reward. Reward is simply how close it gets to the true target. The twist: a spoofer corrupts the state before the drone sees it — so it only ever gets a fake view. That makes it partially observable, a POMDP.

**딜리버리:**  RL 루프를 손으로 한 바퀴: agent→action→environment→state+reward→(spoofer)→다시 agent. RL 처음 듣는 청중 기준으로 천천히. POMDP 한 줄로 마무리.


## Slide 6 — Method — RDDPG (+asymmetric AC)  *(~28s)*

**Say:**  Our method is RDDPG — deep reinforcement learning built for this game. The drone trains against an AI adversary that keeps getting smarter, and competing they reach the game's balance point — the drone becomes optimal against the worst-case adversary. One design detail that matters: it's asymmetric — during training the critic uses the true state, but the drone that deploys acts only on the spoofed view.

**딜리버리:**  RDDPG=이 게임용 RL 한 줄. asymmetric actor-critic 한 줄 정의 밴드 짚기 (훈련=진실, 배포=속은 눈). 깊이 들어가지 말 것.


## Slide 7 — What's new  *(~32s)*

**Say:**  So what's new? Two firsts. First, the threat model: prior robust methods treat the attack as physical force or noise. We model it as a deceiver that learns — attacking what the drone perceives, not its body. Much closer to real cognitive electronic warfare. Second, we don't just test against average noise — we prove robustness against the single smartest attacker we can build.

**딜리버리:**  novelty 슬라이드 — 또렷하게. 왼쪽=새 위협모델, 오른쪽=worst-case 증명. 두 손으로 좌우.


## Slide 8 — Attack taxonomy  *(~30s)*

**Say:**  To test that fairly, we use three attack patterns, hardest last. Random spoofing — the offset wanders randomly; that's the everyday case. Persistent spoofing — it drifts steadily one way; that tests resistance to accumulated deception. And the worst case — we freeze the drone and train a brand-new adversary whose only job is to break that exact drone. These three are the x-axis of the next slide.

**딜리버리:**  세 카드 왼→오로. 마지막 카드(worst-case)에서 'freeze → train its nemesis' 강조. 다음 장 x축임을 예고.


## Slide 9 — Results  *(~32s)*

**Say:**  Here's the payoff. Under random spoofing, every AI copes — they all look fine on the left. But as the attack gets smarter, conventional AI collapses — gray and orange shoot up. Ours, the blue line, stays low across every attack. Under the worst-case attack, our drone has about two times less tracking failure than conventional AI.

**딜리버리:**  곡선 손으로: 왼쪽 다 낮다 → 오른쪽 회색·주황 치솟고 파랑만 낮게. '~2x' 또박또박.


## Slide 10 — Scoreboard & trade-off  *(~26s)*

**Say:**  The same story in one number. Under the worst-case attack, ours scores about half the failure of both a no-defense AI and a standard-robustness AI. An honest trade-off: our drone is a little more cautious in peacetime, but decisively safer under attack — and for safety-critical missions, the worst case is what matters.

**딜리버리:**  큰 숫자 3개 가리키기. trade-off 먼저 인정 → 신뢰. 마지막 문장 톤 올려 마무리 준비.


## Slide 11 — Conclusion & future work  *(~22s)*

**Say:**  To conclude: cognitive threats demand cognitive robustness. We trained a drone robust to a deceiver that learns — with two firsts: a realistic deception threat model, and a proof against the worst-case attacker. About two times safer under the smartest attack. Next, detect-and-adapt to recover peacetime performance, and extensions toward multi-agent team reconnaissance. Thank you.

**딜리버리:**  힘있게. future work는 빠르게 스치듯. 'Thank you' 후 Q&A 대기. 총 ~5분.


---

## 예상 질의응답 (Q&A 대비)

**Q1. Why not just train with random deception?**
A. We did — it's a baseline ('standard robustness'). Fine under random spoofing,
but it collapses under the worst-case attack, just like an undefended AI.
Averaging over random noise doesn't cover the worst case — what a learning
adversary exploits.

**Q2. Isn't the peacetime trade-off a problem?**
A. Honestly yes — more cautious with no attack. But for safety-critical missions
the worst case dominates, and our next step (detect-and-adapt) recovers peacetime
performance by sensing whether it's under attack.

**Q3. How realistic is the spoofing model?**
A. Bounded by measured covert GPS-spoofing limits — about a meter of offset and a
limited drift rate — physically plausible, not an arbitrary jump. Pure perception
spoofing; no physical noise added.

**Q4. What makes the attacker 'worst-case'?**
A. We freeze the trained drone and train a fresh adversary whose only goal is to
break that specific drone — never reusing the training partner (a co-trained pair
flatters itself). Standard worst-case (exploitability) evaluation.

**Q5. What is 'asymmetric actor-critic'?**
A. During training the critic may use the true state (we have it in simulation);
the actor — what actually flies — only uses the spoofed view. Extra training
signal without cheating at deployment.

**Q6. Does it transfer to hardware?**
A. Trained in a Crazyflie-matched physics simulator with parameters from published
quadrotor work; hardware-in-the-loop is the planned next step.

**Q7. What is 'tracking failure' on the axis?**
A. Per-step deviation from the true target — position and attitude. Lower is
better; per-step (not cumulative) so an early crash isn't unfairly rewarded.

**Q8. What's on the roadmap? (MMDDPG / log-barrier / multi-agent)**
A. Fractional objective (MMDDPG) for a sharper worst-case ratio; a log-barrier
critic for training stability; and multi-agent extension for cooperative team
reconnaissance.
