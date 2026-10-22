"""개인 연구보고서 본문 내용.

build_report.py 가 이 파일의 블록을 읽어 .docx 로 조립한다.
본문 표기: **굵게**, {{fn:키}} 각주(첫 인용 위치에 한 번), _{아래첨자}, ^{위첨자}
참고문헌 번호는 본문에서 처음 인용된 순서로 자동으로 매긴다.
"""

# --------------------------------------------------------------------------- #
# 표지
# --------------------------------------------------------------------------- #
COURSE = "2026 군 특화 AI 교육 - AI·SW 프로젝트 과정"
TITLE_LINES = ["위치 기만공격 환경에서", "적대적 강화학습 기반 무인기 제어 연구"]
TITLE_EN_LINES = ["Adversarial Reinforcement Learning for UAV Control",
                  "under Position Spoofing Attacks"]
ADVISOR = "지도교수   이동환"
AUTHOR = "육군 소령(진)   서민석"
DATE = "26. 10. 23."

# --------------------------------------------------------------------------- #
# 참고문헌 — 키: (각주용 약식, 참고문헌 목록용 전체 서지)
# 각주 양식: 저자 또는 발행기관명, 제목, 출판사 또는 학술지명, 페이지 번호 순
# --------------------------------------------------------------------------- #
REFS = {
    "kerns": (
        "Andrew J. Kerns 외 3인, Unmanned Aircraft Capture and Control via GPS "
        "Spoofing, Journal of Field Robotics, Vol.31, No.4, pp.617-636, 2014.",
        'Andrew J. Kerns, Daniel P. Shepard, Jahshan A. Bhatti, Todd E. Humphreys, '
        '"Unmanned Aircraft Capture and Control via GPS Spoofing," Journal of Field '
        'Robotics, Vol.31, No.4, pp.617-636, 2014.'),
    "jung": (
        "Ji Hyuk Jung 외 2인, GPS Spoofing Attacks on AI-based Navigation Systems "
        "with Obstacle Avoidance in UAV, arXiv:2506.08445, 2025.",
        'Ji Hyuk Jung, Mi Yeon Hong, Ji Won Yoon, "GPS Spoofing Attacks on AI-based '
        'Navigation Systems with Obstacle Avoidance in UAV," arXiv:2506.08445, 2025. '
        'https://arxiv.org/abs/2506.08445.'),
    "haigh": (
        "Karen Zita Haigh, Julia Andrusenko, Cognitive Electronic Warfare: An "
        "Artificial Intelligence Approach, Artech House, 2021.",
        'Karen Zita Haigh, Julia Andrusenko, "Cognitive Electronic Warfare: An '
        'Artificial Intelligence Approach," Artech House, 2021.'),
    "zhang_review": (
        "Chudi Zhang 외 4인, Radar Jamming Decision-Making in Cognitive Electronic "
        "Warfare: A Review, IEEE Sensors Journal, Vol.23, No.11, pp.11383-11403, 2023.",
        'Chudi Zhang, Lei Wang, Rundong Jiang, Jun Hu, Shiyou Xu, "Radar Jamming '
        'Decision-Making in Cognitive Electronic Warfare: A Review," IEEE Sensors '
        'Journal, Vol.23, No.11, pp.11383-11403, 2023.'),
    "xu_jamming": (
        "Yuting Xu 외 6인, Deep Reinforcement Learning Based Decision Making for "
        "Complex Jamming Waveforms, Entropy, Vol.24, No.10, 1441, 2022.",
        'Yuting Xu, Chao Wang, Jiakai Liang, Keqiang Yue, Wenjun Li, Shilian Zheng, '
        'Zhijin Zhao, "Deep Reinforcement Learning Based Decision Making for Complex '
        'Jamming Waveforms," Entropy, Vol.24, No.10, 1441, 2022. '
        'https://doi.org/10.3390/e24101441.'),
    "silver": (
        "David Silver 외 5인, Deterministic Policy Gradient Algorithms, Proceedings "
        "of the 31st International Conference on Machine Learning(PMLR 32), 2014.",
        'David Silver, Guy Lever, Nicolas Heess, Thomas Degris, Daan Wierstra, Martin '
        'Riedmiller, "Deterministic Policy Gradient Algorithms," Proceedings of the '
        '31st International Conference on Machine Learning, PMLR 32, 2014.'),
    "lillicrap": (
        "Timothy P. Lillicrap 외 7인, Continuous Control with Deep Reinforcement "
        "Learning, International Conference on Learning Representations(ICLR), 2016.",
        'Timothy P. Lillicrap, Jonathan J. Hunt, Alexander Pritzel, Nicolas Heess, '
        'Tom Erez, Yuval Tassa, David Silver, Daan Wierstra, "Continuous Control with '
        'Deep Reinforcement Learning," International Conference on Learning '
        'Representations(ICLR), 2016.'),
    "fujimoto": (
        "Scott Fujimoto 외 2인, Addressing Function Approximation Error in "
        "Actor-Critic Methods, Proceedings of the 35th International Conference "
        "on Machine Learning(PMLR 80), pp.1587-1596, 2018.",
        'Scott Fujimoto, Herke van Hoof, David Meger, "Addressing Function '
        'Approximation Error in Actor-Critic Methods," Proceedings of the 35th '
        'International Conference on Machine Learning, PMLR 80, pp.1587-1596, 2018.'),
    "pinto_aac": (
        "Lerrel Pinto 외 4인, Asymmetric Actor Critic for Image-Based Robot "
        "Learning, Robotics: Science and Systems XIV(RSS), 2018.",
        'Lerrel Pinto, Marcin Andrychowicz, Peter Welinder, Wojciech Zaremba, Pieter '
        'Abbeel, "Asymmetric Actor Critic for Image-Based Robot Learning," Robotics: '
        'Science and Systems XIV(RSS), 2018.'),
    "baisero": (
        "Andrea Baisero, Christopher Amato, Unbiased Asymmetric Reinforcement Learning "
        "under Partial Observability, Proceedings of the 21st International Conference "
        "on Autonomous Agents and Multiagent Systems(AAMAS), 2022.",
        'Andrea Baisero, Christopher Amato, "Unbiased Asymmetric Reinforcement Learning '
        'under Partial Observability," Proceedings of the 21st International Conference '
        'on Autonomous Agents and Multiagent Systems(AAMAS), 2022, arXiv:2105.11674.'),
    "lambrechts": (
        "Gaspard Lambrechts 외 2인, A Theoretical Justification for Asymmetric "
        "Actor-Critic Algorithms, Proceedings of the 42nd International Conference on "
        "Machine Learning(PMLR 267), 2025.",
        'Gaspard Lambrechts, Damien Ernst, Aditya Mahajan, "A Theoretical Justification '
        'for Asymmetric Actor-Critic Algorithms," Proceedings of the 42nd International '
        'Conference on Machine Learning, PMLR 267, 2025, arXiv:2501.19116.'),
    "zhang_samdp": (
        "Huan Zhang 외 6인, Robust Deep Reinforcement Learning against Adversarial "
        "Perturbations on State Observations, Advances in Neural Information "
        "Processing Systems(NeurIPS) 33, 2020.",
        'Huan Zhang, Hongge Chen, Chaowei Xiao, Bo Li, Mingyan Liu, Duane Boning, '
        'Cho-Jui Hsieh, "Robust Deep Reinforcement Learning against Adversarial '
        'Perturbations on State Observations," Advances in Neural Information '
        'Processing Systems(NeurIPS) 33, 2020.'),
    "rarl": (
        "Lerrel Pinto 외 3인, Robust Adversarial Reinforcement Learning, "
        "Proceedings of the 34th International Conference on Machine "
        "Learning(PMLR 70), pp.2817-2826, 2017.",
        'Lerrel Pinto, James Davidson, Rahul Sukthankar, Abhinav Gupta, "Robust '
        'Adversarial Reinforcement Learning," Proceedings of the 34th International '
        'Conference on Machine Learning, PMLR 70, pp.2817-2826, 2017.'),
    "basar": (
        "Tamer Başar, Pierre Bernhard, H∞-Optimal Control and Related Minimax "
        "Design Problems: A Dynamic Game Approach(2nd ed.), Birkhäuser, 1995.",
        'Tamer Başar, Pierre Bernhard, "H∞-Optimal Control and Related Minimax '
        'Design Problems: A Dynamic Game Approach," 2nd ed., Birkhäuser, 1995.'),
    "lee_rddpg": (
        "Taeho Lee, Donghwan Lee, Robust Deterministic Policy Gradient for "
        "Disturbance Attenuation and Its Application to Quadrotor Control, "
        "arXiv:2502.21057, 2025.",
        'Taeho Lee, Donghwan Lee, "Robust Deterministic Policy Gradient for '
        'Disturbance Attenuation and Its Application to Quadrotor Control," '
        'arXiv:2502.21057, 2025. https://arxiv.org/abs/2502.21057.'),
    "zhang_atla": (
        "Huan Zhang 외 3인, Robust Reinforcement Learning on State Observations with "
        "Learned Optimal Adversary, International Conference on Learning "
        "Representations(ICLR), 2021.",
        'Huan Zhang, Hongge Chen, Duane Boning, Cho-Jui Hsieh, "Robust Reinforcement '
        'Learning on State Observations with Learned Optimal Adversary," '
        'International Conference on Learning Representations(ICLR), 2021.'),
    "tobin": (
        "Josh Tobin 외 5인, Domain Randomization for Transferring Deep Neural "
        "Networks from Simulation to the Real World, IEEE/RSJ International "
        "Conference on Intelligent Robots and Systems(IROS), 2017.",
        'Josh Tobin, Rachel Fong, Alex Ray, Jonas Schneider, Wojciech Zaremba, '
        'Pieter Abbeel, "Domain Randomization for Transferring Deep Neural Networks '
        'from Simulation to the Real World," IEEE/RSJ International Conference on '
        'Intelligent Robots and Systems(IROS), 2017, arXiv:1703.06907.'),
    "panerati": (
        "Jacopo Panerati 외 5인, Learning to Fly—a Gym Environment with PyBullet "
        "Physics for Reinforcement Learning of Multi-agent Quadcopter Control, "
        "IEEE/RSJ International Conference on Intelligent Robots and "
        "Systems(IROS), 2021.",
        'Jacopo Panerati, Hehui Zheng, SiQi Zhou, James Xu, Amanda Prorok, Angela P. '
        'Schoellig, "Learning to Fly—a Gym Environment with PyBullet Physics for '
        'Reinforcement Learning of Multi-agent Quadcopter Control," IEEE/RSJ '
        'International Conference on Intelligent Robots and Systems(IROS), 2021, '
        'arXiv:2103.02142.'),
    "mohammadi": (
        "Ahmad Mohammadi 외 7인, GPS Spoofing Attack Detection in Autonomous "
        "Vehicles Using Adaptive DBSCAN, arXiv:2510.10766, 2025.",
        'Ahmad Mohammadi, Reza Ahmari, Vahid Hemmati, Frederick Owusu-Ambrose, '
        'Mahmoud Nabil Mahmoud, Parham Kebria, Abdollah Homaifar, Mehrdad Saif, '
        '"GPS Spoofing Attack Detection in Autonomous Vehicles Using Adaptive '
        'DBSCAN," arXiv:2510.10766, 2025. https://arxiv.org/abs/2510.10766.'),
    "gleave": (
        "Adam Gleave 외 5인, Adversarial Policies: Attacking Deep Reinforcement "
        "Learning, International Conference on Learning Representations(ICLR), 2020.",
        'Adam Gleave, Michael Dennis, Cody Wild, Neel Kant, Sergey Levine, Stuart '
        'Russell, "Adversarial Policies: Attacking Deep Reinforcement Learning," '
        'International Conference on Learning Representations(ICLR), 2020.'),
}

# --------------------------------------------------------------------------- #
# 붙임 코드
# --------------------------------------------------------------------------- #
PSEUDO = """\
방어 정책, 공격 정책, Critic을 초기화한다.
반복한다:
    무인기 환경을 초기화하고 목표 위치를 정한다.
    매 제어 주기마다:
        공격 정책(또는 균등 DR 규칙)으로 위치 기만의 변화율을 정한다.
        기만량을 범위·변화율 안으로 제한하여 위치 관측에 더한다.
        방어 정책이 기만된 관측으로 모터 제어 명령을 계산한다.
        시뮬레이션을 한 주기 진행하고 비용을 계산한다.
        (상태, 관측, 행동, 비용, 다음 상태)를 저장한다.
        저장된 데이터로 Critic을 학습한다.
        방어자는 비용을 줄이는 방향으로, 공격자는 공격 에너지 벌점을
        반영한 비용을 키우는 방향으로 정책을 갱신한다.
학습한 정책을 여러 공격 환경에서 평가한다."""

CODE_ACTOR = """\
import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int,
                 max_action, hidden_dim: int = 256):
        super().__init__()
        self.max_action = max_action
        self.register_buffer(
            "_max_action_t",
            torch.as_tensor(max_action, dtype=torch.float32),
            persistent=False,
        )
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim), nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self._max_action_t * self.net(state)"""

CODE_SPOOF = """\
import numpy as np


def integrate_velocity_numpy(mu_prev, request, dt, pull_rate, box=None):
    md = np.asarray(request, dtype=np.float32)
    norm = float(np.linalg.norm(md))
    if norm > pull_rate:
        md = md * (pull_rate / norm)
    mu_next = np.asarray(mu_prev, dtype=np.float32) + md * dt
    if box is not None:
        mu_next = np.clip(mu_next, -np.asarray(box), np.asarray(box))
    mu_next = mu_next.astype(np.float32)
    return (mu_next - mu_prev) / dt, mu_next"""

CODE_COST = """\
def _rddpg_cost(self) -> float:
    sv  = self._getDroneStateVector(0)
    ep  = self.target_pos - sv[0:3]     # 실제 위치 오차 (기만 μ가 섞이지 않은 값)
    ev  = self.target_vel - sv[10:13]   # 속도 오차
    rpy = sv[7:10]                      # 롤, 피치, 요

    cp  = self.ALPHA * float(np.dot(ep, ep))     # 위치 오차 비용 (ALPHA = 10)
    cv  = self.BETA  * float(np.dot(ev, ev))     # 속도 오차 비용 (BETA = 1)
    cro = self.EPS   * float(np.dot(rpy, rpy))   # 자세 오차 비용 (EPS = 1)

    fail = (np.linalg.norm(ep) >= self._fail_radius
            or abs(rpy[0]) >= np.pi / 2
            or abs(rpy[1]) >= np.pi / 2)
    ctr = self._zeta if fail else 0.0            # 비행 실패 시 큰 벌점
    c_user = cp + cv + cro + ctr

    mu2    = float(np.dot(self._mu, self._mu))
    c_dist = (self._eta ** 2) * mu2              # 공격 에너지 벌점 η²‖μ‖²
    return c_user - c_dist"""

CODE_UPDATE = """\
# 방어자는 기만된 관측(obs), 공격자는 실제 상태(adv_in)로 행동을 만든다.
u_pred  = self.user_actor(obs)
mu_pred = self.adv_actor(adv_in)

# Critic이 실제 상태를 함께 보고 두 행동의 비용(Q)을 평가한다.
q = self.critic.q1_only(critic_in, u_pred, mu_pred).mean()

self.user_actor_opt.zero_grad()
self.adv_actor_opt.zero_grad()
q.backward()

self.user_actor_opt.step()            # 방어자: 비용을 줄이는 방향(경사 하강)
for p in self.adv_actor.parameters():
    if p.grad is not None:
        p.grad.neg_()                  # 공격자: 기울기 부호를 뒤집어
self.adv_actor_opt.step()             #         비용을 키우는 방향(경사 상승)"""

# --------------------------------------------------------------------------- #
# 본문 블록
#   ("h1", 제목, 새쪽)  ("h1x", 제목)  ("h2", 제목)  ("h3", 제목)  ("p", 문단)
#   ("item", 기호, 내용)  ("eq", 그림, 번호)  ("fig", 그림, 폭cm, 제목, [주석])
#   ("table", 제목, 머리행, 행들, 폭들, 정렬들, [주석], 굵게할 행)
#   ("codehead", 제목)  ("code", 코드)  ("pagebreak",)  ("refs",)
# --------------------------------------------------------------------------- #
SRC_ME = "*출처 : 연구자 작성"

BLOCKS = [
    # ------------------------------------------------------------------ 제1장
    ("h1", "제1장 서론", False),
    ("h2", "제1절 연구의 배경 및 필요성"),
    ("h3", "1. 무인기 항법과 위치정보 기만"),
    ("p", "무인기는 정찰, 감시, 경계 등 다양한 임무에 활용할 수 있는 플랫폼이다. "
          "무인기가 지정된 지점으로 자율 이동하고 그 위치를 안정적으로 유지하려면, "
          "기체가 자신의 위치와 속도를 정확하게 파악하고 있어야 한다."),
    ("p", "그러나 항법에 사용하는 위치정보가 기만되면 무인기는 실제 위치와 다른 정보를 "
          "바탕으로 제어 명령을 내리게 된다. 실제로 GPS 기만 신호로 무인기의 위치·속도 "
          "추정을 장악하여 비행을 유도할 수 있음이 실험으로 확인되었으며{{fn:kerns}}, "
          "최근에는 AI 기반 무인기 항법 시스템을 대상으로 한 GPS 기만공격 연구도 보고되고 "
          "있다{{fn:jung}}. 따라서 정상 환경에서의 비행 성능뿐 아니라, 위치정보가 "
          "왜곡되는 상황에서도 임무를 유지할 수 있는 대응 능력을 함께 고려할 필요가 있다."),
    ("p", "위성항법 신호에 대한 전자 공격은 크게 재밍과 기만으로 나눌 수 있으며, 두 공격은 "
          "무인기가 공격을 알아차릴 수 있는지에서 차이가 난다."),
    ("item", "가.", '재밍(jamming) : 방해 신호로 항법 신호의 수신을 어렵게 하거나 막는다. 수신 품질 저하나 항법 신호 상실을 확인하면, 기체와 보조 센서의 조건에 맞추어 미리 정한 안전 모드 전환 등의 절차를 적용할 수 있다.'),
    ("item", "나.", "기만(spoofing) : 정상 신호처럼 보이는 거짓 위치정보를 보낸다. 무인기는 "
                    "공격을 받고 있다는 사실을 알아차리기 어렵고, 목표를 향해 정상적으로 "
                    "비행한다고 판단하면서 실제로는 다른 곳으로 이동하게 된다."),
    ("p", '이처럼 기만은 정상 정보와 구분하기 어려워 신호 상실에 대한 대응 절차만으로는 충분하지 않을 수 있다. 본 연구에서는 다양한 기만을 경험하며 대응 방식을 익히는 강화학습을 적용하여 이 문제를 다루었다.'),
    ("h3", "2. 인지 전자전과 학습하는 공격자"),
    ("p", 'GPS 기만은 잘못된 정보를 전달하여 상대를 속이는 전자 공격의 한 형태이다. 최근 전자전 분야에서는 AI를 이용해 전자기 환경을 인식하고, 대응을 결정하며, 그 결과로부터 학습하는 인지 전자전(Cognitive Electronic Warfare)이 연구되고 있다{{fn:haigh}}. 재밍 등 공격 측 의사결정에 강화학습을 적용하는 연구도 늘고 있으며{{fn:zhang_review}}, 통신 측이 재밍을 피하려고 설정을 바꾸면 재머가 이에 맞추어 재밍 방식을 다시 결정하도록 심층 강화학습을 적용한 연구도 있다{{fn:xu_jamming}}. 따라서 위치 기만 역시 방어 측의 반응을 보고 공격 방식을 바꾸는 형태로 발전할 수 있다.'),
    ("p", "이러한 관점에서 위치 기만공격은 두 가지로 나누어 볼 수 있다. 정해진 패턴을 "
          "반복하는 고정형 기만은 방어 측이 그 패턴에 대비하면 비교적 쉽게 견딜 수 있다. "
          "반면 인지형 기만에서는 공격자가 AI로 방어 측의 반응을 관찰하고 적응하면서, "
          "방어가 미처 대비하지 못한 사각지대를 찾아낸다. 따라서 학습하는 공격자에게 "
          "대응하려면 방어 측도 학습하는 공격자를 상대로 훈련되어, 가장 불리한 공격에도 "
          "견딜 수 있는 강건성을 갖추어야 한다."),
    ("p", '본 연구의 적대적 강화학습은 이러한 인지 전자전의 상호 적응 과정을 학습 단계에서 구현한 것이다. 공격자는 현재 방어 정책의 약점을 찾아 기만 방식을 학습하고, 방어자는 그 공격을 반영하여 다시 대응을 학습한다. 게임의 균형을 찾는 것을 목표로 하되, 학습 결과가 정확한 균형에 도달했음을 보장하는 것은 아니다. 이 점에서 본 연구의 모델은 인지 전자전 환경에서 무인기의 위치 기만 대응 문제와 연결된다.'),
    ("h3", "3. 강화학습 기반 대응의 필요성"),
    ("p", "강화학습은 환경과 상호작용하며 시행착오를 통해 제어 정책을 학습하는 AI "
          "기법이다. 모든 공격 상황을 사람이 미리 규칙으로 정의하기 어려운 문제에서, "
          "다양한 상황을 경험하며 대응 방식을 익힐 수 있다는 장점이 있다. 따라서 학습하는 "
          "공격자에 맞서는 방어 기술을 구현하는 데 적합하다."),
    ("p", "본 연구에서는 무인기를 제어하는 방어자와 위치정보를 왜곡하는 공격자가 함께 "
          "학습하는 적대적 강화학습 구조를 적용하였다. 이는 방어자와 공격자가 같은 비용을 "
          "두고 서로 반대 방향으로 경쟁하는 2인 제로섬 게임으로 볼 수 있으며, 무인기가 "
          "기만된 관측만 받는다는 점에서 부분 관측 마르코프 결정 과정(POMDP)에 해당한다. "
          "또한 다양한 공격 방향을 학습 과정에 포함하여, 특정 공격 하나에만 대응하는 "
          "정책이 아니라 여러 기만 조건을 경험한 정책을 만들고자 하였다."),
    ("h2", "제2절 연구의 목적 및 범위"),
    ("h3", "1. 연구 목적"),
    ("p", "본 연구의 목적은 인지 전자전 환경의 학습하는 공격자를 가정하여, 위치 "
          "기만공격 상황을 모사한 무인기 시뮬레이션을 구축하고, "
          "적대적 강화학습과 공격 무작위화의 적용 효과를 확인하는 것이다. 이를 위해 위치 "
          "기만 대응 문제를 POMDP 기반의 2인 제로섬 게임으로 정식화하고, 일반 강화학습 "
          "정책, 적대적 학습 정책, 공격 에너지를 고려하는 강건 학습 정책, 그리고 강건 "
          "학습에 다양한 공격 방향을 함께 학습시킨 정책을 비교하였다. 또한 결과를 바탕으로 "
          "군 활용 방안과 실제 적용을 위한 보완 방향을 제시하였다."),
    ("h3", "2. 주요 과업"),
    ("item", "가.", "위치 기만공격을 주입할 수 있는 3차원 무인기 시뮬레이션 구축"),
    ("item", "나.", "위치 기만 대응 문제의 POMDP 및 2인 제로섬 게임 정식화"),
    ("item", "다.", "방어자와 공격자가 함께 학습하는 적대적 강화학습 알고리즘 구현"),
    ("item", "라.", "공격 유형별 성능 비교 및 공격 무작위화 효과 확인"),
    ("item", "마.", "군 임무와 연결할 수 있는 활용 시나리오 및 후속 개발 방향 제시"),
    ("h3", "3. 연구 범위"),
    ("p", "본 연구에서 기만공격은 시뮬레이터의 위치 관측값에 오차를 더하는 방식으로 "
          "모사하였다. 실제 GPS 신호를 생성하거나 실기체의 수신기를 공격한 실험은 "
          "포함하지 않았으며, 본 보고서의 결과는 모두 시뮬레이션에서 얻은 것이다."),

    # ------------------------------------------------------------------ 제2장
    ("h1", "제2장 이론적 고찰 및 연구분석의 틀", True),
    ("h2", "제1절 AI 적용 모델"),
    ("h3", "1. 강화학습 기반 무인기 제어"),
    ("p", "강화학습 제어기는 위치오차, 속도오차, 자세, 각속도 등의 관측을 입력받아 모터 "
          "제어 명령을 출력한다. 제어 결과가 목표에 가까울수록, 기체가 안정적인 상태를 "
          "유지할수록 비용이 작아지도록 학습한다. 본 연구에서는 행동을 출력하는 Actor와 "
          "그 행동의 결과를 평가하는 Critic으로 이루어진 Actor-Critic 구조를 사용하였다. "
          "연속적인 모터 명령을 다루기 위해 결정론적 정책 그래디언트(DPG){{fn:silver}}를 "
          "심층 신경망으로 확장한 DDPG{{fn:lillicrap}} 계열을 기반으로 하였으며, 학습 "
          "방식과 신경망 구조는 그 개선 기법인 TD3{{fn:fujimoto}}를 참고하였다."),
    ("p", "학습 단계에서는 시뮬레이터가 실제 상태를 알고 있으므로, Critic이 실제 "
          "상태정보를 함께 사용하여 행동을 평가하도록 구성하였다. 반면 실제로 비행을 "
          "수행하는 제어 정책(Actor)은 기만된 관측만 입력받는다. 이처럼 학습에는 "
          "시뮬레이션에서 얻을 수 있는 정보를 활용하고, 실행 정책에는 실제 운용과 같은 "
          "제한된 관측만 제공하는 구조를 비대칭 학습 구조라 한다{{fn:pinto_aac}}."),
    ("h3", "2. 부분 관측 마르코프 결정 과정(POMDP)"),
    ("p", "강화학습 문제는 보통 마르코프 결정 과정(MDP)으로 표현한다. MDP는 상태, 행동, "
          "상태 전이, 비용, 할인율로 구성되며, 에이전트가 매 순간 현재 상태를 정확히 "
          "관측한다고 가정한다. 그러나 위치 기만공격을 받는 무인기는 실제 위치를 직접 알 수 "
          "없고, 기만 오차가 더해진 위치정보만 받는다. 이처럼 에이전트가 상태를 직접 "
          "보지 못하고 상태에 따라 생성되는 관측만 받는 문제를 부분 관측 마르코프 결정 "
          "과정(Partially Observable MDP, POMDP)이라 한다. POMDP는 MDP의 구성 요소에 "
          "관측과 관측이 생성되는 방식(관측 함수)이 더해진 형태이다."),
    ("p", "본 연구의 문제를 POMDP와 다음 항에서 설명할 2인 게임의 구성 요소로 나타내면 "
          "<표 1>과 같다. 실제 상태 s_{t}에는 기체의 위치·속도·자세·각속도 오차와 현재의 "
          "기만 오차 μ_{t}가 함께 포함된다. 방어자가 받는 관측 o_{t}에서는 위치오차에만 "
          "μ_{t}가 더해지므로, 관측만으로는 실제 위치오차와 기만 오차를 구분할 수 없다. "
          "반면 속도·자세·각속도 관측은 기만되지 않는다고 가정하였다. 무인기는 자신이 볼 수 "
          "없는 실제 위치를 기준으로 평가받으므로, 기만되지 않은 정보를 근거로 위치 관측을 "
          "그대로 믿지 않고 대응하는 방법을 학습해야 한다. "
          "관측에 적대적 교란이 더해지는 이러한 문제는 상태-적대적 MDP(SA-MDP)로도 "
          "정식화되며{{fn:zhang_samdp}}, 본 연구의 위치 기만 문제도 같은 계열에 속한다."),
    ("table", "<표 1> 위치 기만 대응 문제의 정식화 요소",
     ["구성 요소", "기호", "본 연구에서의 의미"],
     [["상태", "s_{t}", "실제 위치·속도·자세·각속도 오차와 현재의 기만 오차 μ_{t}"],
      ["관측", "o_{t}", "위치오차에 μ_{t}가 더해진 값과 속도오차·자세·각속도 "
                       "(최근 4프레임, 52차원)"],
      ["방어자 행동", "a_{t}", "모터 제어 명령 — 방어 정책 π_{def}가 관측 o_{t}로 결정"],
      ["공격자 행동", "u_{t}", "기만 오차의 변화율 — 공격 정책 π_{adv}가 실제 상태 "
                            "s_{t}로 결정 (크기 1 m/s 이내)"],
      ["상태 전이", "P", "물리 시뮬레이션에 따른 기체 운동과 기만 오차의 누적(범위 제한)"],
      ["비용", "c_{t}", "비행 비용 c_{user}에서 공격 에너지 벌점 η^{2}‖μ_{t}‖^{2}을 뺀 값 — "
                       "방어자는 최소화, 공격자는 최대화"],
      ["정보 구조", "-", "공격자와 Critic(학습 시)은 실제 상태를, 방어 정책은 기만된 "
                        "관측만 사용"]],
     [2.8, 1.6, 11.6], ["center", "center", "left"], [], []),
    ("p", 'POMDP에서는 현재 관측 하나만으로 최적 행동을 정하기 어려우므로 과거 관측 이력을 함께 활용한다. 본 연구의 방어 정책도 최근 4프레임의 관측을 입력받으며, 학습 시에는 Critic에 실제 상태를 제공하는 비대칭 구조를 사용하였다. 실제 상태만 보는 Critic은 부분 관측 문제에서 정책 평가에 편향이 생길 수 있다는 분석이 있고{{fn:baisero}}, 실제 상태와 정책의 내부 정보를 함께 활용하는 비대칭 Critic의 이점을 설명한 연구도 있다{{fn:lambrechts}}. 본 연구에서는 실제 상태와 함께 기만 변화율 및 기만 오차를 제공하여 관측에 영향을 주는 정보를 반영하였다. 다만 이 구성만으로 모든 관측 이력을 복원하거나 가치 추정의 편향을 제거했다고 보장하는 것은 아니며, 성능은 별도의 비행 평가로 확인하였다.'),
    ("h3", "3. 2인 제로섬 게임과 적대적 강화학습"),
    ("p", "적대적 강화학습에서는 방어자가 비행 비용을 줄이려 하고, 공격자는 같은 비용을 "
          "키우려 한다. 한쪽의 이득이 곧 다른 쪽의 손실이 되어 두 참가자가 얻는 이득의 합이 "
          "항상 0이므로, 이 문제는 2인 제로섬 게임(two-player zero-sum game)에 해당한다. 서로 "
          "반대되는 목적을 가진 두 정책을 함께 학습시키면, 방어자는 공격자가 찾아낸 약점을 "
          "반복해서 경험하며 기만 상황에 대한 대응 능력을 키우게 된다. 본 연구에서는 이 "
          "방식의 대표 연구인 RARL{{fn:rarl}}을 적대적 학습 비교 모델로 사용하였다."),
    ("p", "제로섬 게임에서 방어자는 공격자가 방어자에게 가장 불리한 공격을 한다고 가정하고, 그때의 "
          "비용을 최소화하는 정책을 찾는다(min-max). 공격자는 방어자가 최선으로 대응해도 "
          "비용이 가장 커지는 공격을 찾는다(max-min). 두 값이 일치하는 정책의 "
          "쌍(π^{*}_{def}, π^{*}_{adv})을 안장점(saddle point) 또는 내쉬 균형이라 하며, 이때 "
          "식 (1)의 관계가 성립한다{{fn:basar}}."),
    ("eq", "eq0_saddle.png", "(1)"),
    ("p", "여기서 J는 한 번의 비행 동안 누적된 비용의 기댓값이다. 왼쪽 부등식은 공격자가 "
          "균형 전략에서 벗어나도 비용(공격자의 이득)을 더 키울 수 없다는 뜻이고, 오른쪽 "
          "부등식은 방어자가 균형 전략에서 벗어나도 비용을 더 줄일 수 없다는 뜻이다. "
          "따라서 균형 방어 정책 π^{*}_{def}는 공격자가 어떤 전략을 쓰더라도 비용이 균형값을 "
          "넘지 않는, 최악 조건 기준의 강건한 정책이 된다. 본 연구의 게임은 공격자가 실제 "
          "상태를 보고 방어자는 기만된 관측만 받는 정보 비대칭 게임이므로, 방어자의 "
          "입장에서는 앞서 설명한 POMDP를 푸는 문제가 된다."),
    ("p", "RDDPG{{fn:lee_rddpg}}는 이러한 min-max 구조에 외란 감쇠를 목표로 하는 H∞ 강건 "
          "제어의 관점을 결합한 강화학습 방법으로, 공격의 크기에 대한 벌점 항을 목적식에 "
          "포함한다. 본 연구는 이 선행연구의 방법을 위치 관측 기만 환경에 적용하여 "
          "구현하였으며, 학습 목적식은 식 (2)와 같다."),
    ("eq", "eq1_objective.png", "(2)"),
    ("p", '여기서 μ_{t}는 위치 관측에 더해지는 기만 오차, c_{user}는 비행 비용, γ는 할인율이다. 방어자는 식 (2)의 값을 최소화하고 공격자는 최대화하므로, 식 (2)는 앞의 2인 제로섬 게임을 구체화한 것이다. η는 H∞ 외란 감쇠의 설계 관점에서 차용한 공격 에너지 가중치이다. 공격의 허용 범위와 변화율은 별도로 제한하고, η는 그 범위 안에서 큰 기만을 사용할 때 공격자가 부담하는 벌점의 세기를 조절한다. 관측 교란 공격자와 함께 강건한 정책을 학습하는 방식은 ATLA{{fn:zhang_atla}} 등에서도 사용되었다.'),
    ("p", 'η의 의미는 H∞ 제어와 비교하면 이해하기 쉽다. H∞ 제어에서는 초기 오차가 없는 외란 응답을 기준으로 외란 w가 출력 오차 y로 증폭되는 최악의 비율을 다룬다. 이 비율이 η 이하라는 조건은 오차 에너지와 외란 에너지의 차이를 이용하여 식 (3)과 같이 나타낼 수 있다.'),
    ("eq", "eq_hinf.png", "(3)"),
    ("p", '본 연구에서는 y를 추종 성능과 관련된 출력, w를 위치 기만 오차 μ로 대응시켜 식 (3)의 오차 비용과 공격 에너지 벌점 구조를 식 (2)에 차용하였다. 다만 본 과제에서는 공격이 없어도 목표까지 이동하는 동안 비용이 생기고 비행 실패 벌점도 포함된다. 따라서 식 (3)의 성능 보장을 입증한 것이 아니라, 그 설계 구조를 위치 기만 학습 문제에 활용한 것으로 이해해야 한다.'),
    ("p", "다만 이러한 균형이 항상 존재하거나 학습으로 정확히 도달된다는 보장은 없고, "
          "실제 기체에서 모든 공격에 대한 성능이 수학적으로 보장되는 것도 아니므로 학습된 "
          "정책을 여러 공격 조건에서 따로 평가하였다(제3절). 또한 Critic 구성 등 일부 "
          "설계는 위치 기만 문제에 맞게 수정하였다(5. 참조)."),
    ("h3", "4. 공격 무작위화(Domain Randomization)"),
    ("p", "Domain Randomization(DR)은 학습 과정에서 환경 조건을 무작위로 바꾸어 다양한 "
          "상황을 경험시키는 방법이다{{fn:tobin}}. 본 연구에서는 기체의 질량·바람 등이 "
          "아니라 위치 기만공격의 방향을 무작위화하는 방식으로 DR을 적용하였다."),
    ("p", '특히 균등 DR은 학습 에피소드의 30%에서 학습 공격자 대신, 구면에서 균등하게 추출한 방향으로 기만을 키워 가는 공격을 사용한다. 결정론적 공격 정책이 일부 방향에 집중하는 경향을 보였기 때문에, 여러 방향의 공격을 경험시키는 방식으로 이를 보완하였다. 이는 다양한 공격 전략을 확률적으로 섞는 혼합 전략의 관점에서도 이해할 수 있으나, 게임의 최적 혼합 전략을 구했다는 의미는 아니다.'),
    ("h3", "5. 위치 기만 환경에 맞춘 RDDPG 구현"),
    ("p", '본 연구는 선행연구의 RDDPG를 위치 관측 기만 문제에 맞게 수정하여 구현하였다. 원래의 RDDPG는 기체 운동에 직접 가해지는 외란을 다루며 정책이 실제 상태를 입력받지만, 본 연구의 공격은 위치 관측을 바꾸어 제어 명령을 통해 비행에 영향을 준다. 이에 따라 정책의 입력과 Critic 구성, 학습 방식을 <표 2>와 같이 바꾸었다.'),
    ("table", "<표 2> 원래의 RDDPG와 본 연구 구현의 차이",
     ["구분", "원래의 RDDPG", "본 연구의 구현"],
     [["교란의 위치", "기체 운동에 가해지는 외란", "위치 관측에만 더해지는 기만 오차 μ "
                                              "(기체에 직접 힘을 가하지 않음)"],
      ["방어 정책 입력", "실제 상태", "기만된 관측 (최근 4프레임)"],
      ["공격 정책 출력", "외란 자체", "기만 오차의 변화율 (환경이 누적하고 범위를 제한)"],
      ["Critic", "2개 (TD3와 같은 이중 구조)", "1개 (실제 상태, 두 행동, 기만 오차를 함께 "
                                           "입력)"],
      ["재현 버퍼", "상태·행동·비용", "실제 상태와 기만된 관측을 함께 저장"],
      ["학습량 기준", "에피소드 수", "학습 스텝 수 (200만)"],
      ["공격 다양화", "없음", "학습 에피소드의 30%에 균등 DR 적용 (4. 참조)"]],
     [3.0, 4.4, 8.6], ["center", "left", "left"], [], []),
    ("p", 'Critic을 하나만 사용한 이유는 방어자와 공격자의 최적화 방향이 반대이기 때문이다. TD3는 보상을 최대화하는 정책의 과대추정을 줄이기 위해 두 Critic 중 작은 값을 사용한다. 그러나 본 연구는 비용을 사용하므로 작은 값은 비용을 줄이는 방어자에게 낙관적이고, 큰 값은 비용을 키우는 공격자에게 낙관적이다. 동일한 min/max 축약 하나로 양쪽 모두를 보수적으로 처리하기 어려워 단일 Critic을 선택하였다. 이는 학습 설계상의 선택이며, 추정 편향이 사라진다는 보장은 아니다. 또한 공격자가 결정하는 것은 기만 변화율이지만 비용은 누적 기만 오차 μ에 의존하므로, Critic에 변화율과 기만 오차를 함께 제공하였다.'),
    ("p", '학습량은 에피소드 수가 아니라 학습 스텝 수로 정하였다. 비행에 실패하면 에피소드가 바로 끝나며, 개발 기록에서 에피소드 길이는 3~602스텝으로 달랐다. 따라서 같은 에피소드 수라도 모델마다 수집한 데이터와 갱신 횟수가 달라질 수 있으므로, 대표 비교에서는 약 200만 환경 스텝으로 학습량을 맞추었다.'),
    ("p", '개발 과정에서 알게 된 점도 있다. 대표 실험 이전 단계에서는 사전학습 정책을 이식하는 방법(warm-start)과 초기에 정책을 고정하는 방법을 시도하였다. 당시 개발 기록에서는 사전학습 정책을 이식한 설정의 붕괴 에피소드 비율이 73~91%인 반면, 처음부터 학습한 설정은 5.9%여서 두 장치를 최종 구성에서 제외하였다. 이는 이전 개발 단계의 관찰이며, 사전학습의 효과가 과제와 학습 구성에 따라 달라질 수 있음을 보여준다.'),
    ("h3", "6. 전체 학습 구조"),
    ("p", "본 연구에서 구현한 학습 구조는 <그림 1>과 같다. 공격 정책은 실제 상태를 보고 "
          "정해진 범위·변화율 안에서 위치 기만 오차를 만들고, 방어 정책은 기만된 관측만으로 "
          "모터 제어 명령을 출력한다. Critic은 학습 중에만 사용되어 두 정책의 갱신 방향을 "
          "제공한다."),
    ("fig", "fig1_system.png", 15.4,
     "<그림 1> 적대적 강화학습 기반 위치 기만 대응 학습 구조", []),
    ("pagebreak",),
    ("h2", "제2절 데이터 수집 및 처리"),
    ("p", "본 연구의 데이터는 실제 작전자료가 아니라 물리 시뮬레이션에서 생성한 비행 "
          "기록이다. 공개 드론 시뮬레이터인 gym-pybullet-drones{{fn:panerati}}(PyBullet "
          "물리엔진 기반)에 위치 기만 기능을 추가하고, PyTorch로 방어 정책과 공격 정책을 "
          "구현하였다. 학습과 평가 과정에서 위치, 속도, 자세, 공격량, 비용, 종료 상태 "
          "등을 저장하여 성능을 분석하였다. 대표 실험의 환경 설정은 <표 3>과 같다."),
    ("table", "<표 3> 대표 실험 환경",
     ["항목", "설정 및 설명"],
     [["비행 과제", "지면 부근에서 이륙하여 무작위 목표 위치로 이동"],
      ["목표 범위", "x, y 각각 -6~6 m, z 1~3 m"],
      ["평가 시간", "약 20초, 제어 주기 30 Hz"],
      ["정책 입력", "최근 4프레임의 위치오차·속도오차·자세·각속도 (총 52차원)"],
      ["정책 출력", "기체 모터 제어 명령"],
      ["기만 채널", "위치 관측 (속도 관측은 기만하지 않음)"],
      ["위치 기만 범위", "x, y 각각 ±1 m, z ±0.3 m"],
      ["기만 변화율", "변화율 벡터의 크기 최대 1 m/s (적분 후 축별 범위 제한)"],
      ["비행 실패 조건", "목표에서 14 m 이상 벗어나거나 롤·피치가 90° 이상 기울어진 경우 "
                       "(실패 벌점 28,000)"],
      ["비교 모델 구성", "TD3 기반(공격 없이 학습) → RARL(학습 공격자 추가, η = 0) → "
                       "RDDPG(공격 에너지 벌점 추가, η = 2) → RDDPG + 균등 DR(학습 에피소드의 "
                       "30%) 순으로 한 요소씩 추가"],
      ["학습 설정", "할인율 γ = 0.99, 초기 무작위 행동 25,000스텝 수집, 정책은 Critic "
                  "2회 갱신마다 1회 갱신"],
      ["학습 규모", "비교 모델별 5회 독립 학습, 각 약 200만 학습 스텝"]],
     [3.6, 12.4], ["center", "left"], [], []),
    ("p", '기만 변화율은 Jung 등(2025)의 0.1초마다 0.1 m 변화 조건을 참고하여 1 m/s로 정하였다. 차량 기만 탐지 연구의 1.79 m는 해당 데이터의 변위 오차 임계값이며{{fn:mohammadi}}, 누적 위치 기만의 상한은 아니다. 축별 ±1 m, ±1 m, ±0.3 m 범위는 모델 비교를 위한 시뮬레이션 조건으로, 실제 군용 장비의 탐지 한계를 뜻하지 않는다.'),
    ("pagebreak",),
    ("h2", "제3절 연구분석의 틀"),
    ("h3", "1. 평가 공격 조건"),
    ("p", "분석은 ‘공격 환경이 바뀌었을 때 제어 성능이 어떻게 달라지는가’를 중심으로 "
          "구성하였다. 하나의 공격 환경 결과만으로 정책을 판단하지 않도록, 학습된 "
          "정책을 다음 조건에서 비교하였다."),
    ("item", "가.", "공격 없음 : 위치 관측에 기만이 없는 정상 조건"),
    ("item", "나.", "드리프트 공격 : 위치 기만이 일정 방향으로 누적되는 조건. 10개 방향의 "
                    "평균이며, 변화율 0.05 m/s(느린 기만)와 1.0 m/s(빠른 기만)를 비교"),
    ("item", "다.", "독립 학습 공격자(BR) : 학습이 끝난 방어 정책을 고정해 두고, 그 정책만을 "
                    "상대로 따로 학습시킨 전용 공격자(게임 이론의 최적 대응, best "
                    "response). 잘 학습된 정책도 새로 학습한 공격자에게 취약할 수 있다는 "
                    "연구{{fn:gleave}}를 반영한 조건"),
    ("item", "라.", "최악 스크립트 공격 : 방향 18개와 속도 6개를 조합한 후보 공격 108개 중 "
                    "가장 큰 성능 저하를 일으킨 공격(선택과 평가에 서로 다른 비행을 사용)"),
    ("h3", "2. 성능 지표"),
    ("p", "기본 비행 비용은 식 (4)와 같다."),
    ("eq", "eq2_cost.png", "(4)"),
    ("p", "e_{p}는 목표 위치와 실제 위치의 차이, e_{v}는 목표 속도와 실제 속도의 차이, "
          "rpy는 기체의 자세 각도(롤·피치·요)이며, 비행에 실패하면 큰 벌점을 더한다. "
          "성능표의 ‘임무총비용(J_{user})’은 한 번의 비행(에피소드) 동안 이 비용을 합한 "
          "값으로, 작을수록 좋다. 여러 항을 가중합한 점수이므로 거리 오차(m)처럼 직접 "
          "해석하지 않는다. 공격이 없어도 목표까지 이동하는 동안 위치오차가 생기므로 "
          "공격 없음 조건의 비용도 0이 아니며, 학습에 쓰인 공격 에너지 벌점은 "
          "임무총비용에 포함하지 않았다."),

    # ------------------------------------------------------------------ 제3장
    ("h1", "제3장 AI 적용 사례 분석", True),
    ("h2", "제1절 관련 AI 연구 사례(문헌연구)"),
    ("p", "본 장에서는 실제로 참고한 강화학습, 관측 교란, GPS 기만 및 전자전 관련 연구를 "
          "정리하고, 각 연구를 본 프로젝트에 어떻게 적용하였는지 살펴본다. 주요 연구와 본 "
          "연구의 연결은 <표 4>와 같다."),
    ("table", "<표 4> 관련 AI 연구 및 본 연구와의 연결",
     ["관련 연구", "주요 내용", "본 연구에서의 활용"],
     [["TD3\n(Fujimoto 등, 2018)",
       "Actor-Critic 학습에서 가치 추정 오차가 누적되는 문제를 줄이는 방법",
       "일반 강화학습 비교 모델과 신경망 구조의 참고"],
      ["RARL\n(Pinto 등, 2017)",
       "방해하는 공격자와 함께 제어 정책을 학습하는 적대적 강화학습",
       "적대적 학습 비교 모델과 방어자–공격자 대립 구조"],
      ["RDPG/RDDPG\n(Lee·Lee, 2025)",
       "외란 감쇠를 위한 강건 강화학습과 쿼드로터 제어 적용",
       "공격 에너지 항을 포함한 학습 목적식의 기반"],
      ["비대칭 Actor-Critic\n(Pinto 등, 2018)",
       "학습 시 시뮬레이터의 실제 상태를 Critic에만 제공하여 부분 관측 정책을 학습",
       "실제 상태를 쓰는 Critic과 관측만 쓰는 Actor의 비대칭 구조"],
      ["SA-MDP·ATLA\n(Zhang 등, 2020·2021)",
       "관측 교란 공격자의 정식화와 학습된 공격자와의 교대 학습",
       "위치 관측 기만 문제의 정식화와 공격자 공동 학습"],
      ["적대적 정책\n(Gleave 등, 2020)",
       "잘 학습된 정책도 새로 학습한 공격자에게 취약함을 보임",
       "독립 학습 공격자(BR)를 이용한 사후 평가"],
      ["GPS 기만 무인기 포획\n(Kerns 등, 2014)",
       "GPS 기만으로 무인기의 위치·속도 추정을 장악하여 비행을 유도한 실험",
       "위치 기만 위협의 현실성 근거"],
      ["UAV GPS 기만 연구\n(Jung 등, 2025)",
       "AI 기반 무인기 항법에 대한 GPS 기만공격의 영향",
       "관측 기만에 대한 제어 성능 평가의 문제의식과 기만 변화율 설정"],
      ["인지 전자전·재밍 결정\n(Haigh·Andrusenko, 2021;\nZhang 등, 2023;\nXu 등, 2022)",
       "AI·강화학습을 전자전 및 재밍 의사결정에 적용",
       "학습하는 공격자를 가정하고, 방어 측 제어에 적용"]],
     [3.8, 6.2, 6.0], ["center", "left", "left"], [], []),
    ("p", 'TD3는 본 연구의 일반 강화학습 비교 모델과 신경망 구조를 구성하는 데 참고하였다. 다만 본 프로젝트의 비교 모델은 단일 Critic 등 자체 구현 설정을 포함하므로, 원 논문을 그대로 재현한 모델은 아니다. RARL과 RDDPG는 방어자와 공격자가 반대 목적을 갖고 학습하는 2인 제로섬 게임 구조의 기반이다. 특히 RDDPG의 공격 에너지 항은 허용된 기만 범위 안에서 공격 크기에 따른 벌점을 부과하는 학습 목적식으로 활용하였다.'),
    ("p", "비대칭 Actor-Critic은 학습 시에만 실제 상태를 활용하는 본 연구의 Critic 구성에 "
          "참고하였다. SA-MDP와 ATLA는 관측에 교란을 가하는 공격자를 정식화하고 학습된 "
          "공격자와 교대로 훈련하는 방법을 제시하여, 위치 관측 기만 문제를 정식화하고 "
          "공격자를 함께 학습시키는 데 참고가 되었다. 또한 잘 학습된 정책도 새로 학습한 "
          "공격자에게 무너질 수 있다는 적대적 정책 연구에 따라, 학습이 끝난 정책을 독립 "
          "학습 공격자로 따로 평가하였다."),
    ("p", "무인기 위치 기만 연구는 GPS 기만으로 실제 무인기의 위치·속도 추정을 장악하여 "
          "비행을 유도할 수 있음을 보였고, AI 기반 항법 역시 위치정보 기만의 영향을 받을 수 "
          "있음을 보여준다. 전자전 분야에서는 AI와 강화학습을 재밍 등 공격 측 의사결정에 "
          "적용하는 연구가 진행되고 있다. 본 연구는 이러한 문제의식을 바탕으로, 학습하는 "
          "공격자에 대응하는 방어 측 무인기 제어에 초점을 두고 기만된 위치 관측을 받는 제어 "
          "정책의 성능을 여러 공격 조건에서 비교·평가하였다."),
    ("h2", "제2절 소결론(시사점)"),
    ("p", "관련 연구를 통해 적대적 학습이 무인기 제어의 외란 대응에 활용될 수 있음을 "
          "확인하고, 이를 위치정보 기만 문제에 적용하였다. 본 프로젝트에서는 학습된 "
          "공격자만 사용하는 구성에 더해 다양한 공격 방향을 무작위로 경험시키는 구성을 "
          "비교하였고, 여러 공격 유형에 대한 평가를 수행하였다. 이 과정에서 얻은 시사점은 "
          "적대적 학습 하나만 추가하는 것보다 다음 세 가지를 함께 설계해야 한다는 것이다."),
    ("item", "가.", "다양한 공격 경험 : 학습된 공격자와 무작위 공격 방향을 함께 경험시키는 "
                    "학습 구성"),
    ("item", "나.", "신뢰할 수 있는 센서 정보 : 기만되지 않은 초기 위치와 속도 등 보조 "
                    "정보의 확보"),
    ("item", "다.", "임무에 맞는 평가 기준 : 비용뿐 아니라 목표 정지와 자세 안정성을 함께 "
                    "보는 평가"),
    ("p", "따라서 본 연구의 성과는 새로운 AI 이론을 완성한 데 있다기보다, 무인기 제어에 "
          "AI를 구현·적용하고 그 적용 조건과 개선 방향을 확인한 데 있다."),

    # ------------------------------------------------------------------ 제4장
    ("h1", "제4장 적대적 강화학습 기반 위치 기만 대응 무인기 제어", True),
    ("h2", "제1절 연구결과"),
    ("h3", "1. 기만공격 평가가 가능한 학습·시뮬레이션 체계 구축"),
    ("p", "본 연구에서는 정상 위치정보와 기만된 위치정보를 구분하여 사용할 수 있는 "
          "3차원 무인기 환경을 구축하였다. 방어 정책과 공격 정책을 함께 학습시키고, 학습이 "
          "끝난 정책을 드리프트 공격, 독립 학습 공격자, 스크립트 공격 등 여러 조건에서 "
          "평가할 수 있도록 구성하였다. 비행 궤적과 비용을 기록하는 기능도 마련하여 공격 "
          "환경별 성능 변화와 실패 양상을 확인할 수 있게 하였다. 이를 통해 이후 제어 "
          "정책을 교체하거나 센서 조건을 확장하더라도 같은 틀에서 비교할 수 있는 기반을 "
          "마련하였다."),
    ("p", '또한 비행 궤적을 3차원으로 재생하는 시연 도구를 만들어, 여러 경유점을 거쳐 관측점에 접근하는 항로에서 실제 위치와 기만된 관측의 차이를 확인할 수 있게 하였다. <그림 2>는 같은 항로와 기만 조건에서 저장한 두 정책의 비행 기록을 흰색 격자형 좌표계에 나타낸 것이다. 파란 실선은 실제 비행 경로, 분홍 점선은 기만된 위치 관측이 나타내는 경로이다.'),
    ("fig", "fig_route_demo.png", 15.4,
     "<그림 2> 위치 기만 상황의 관측점 접근 시연 예시",
     ["*파란 실선: 실제 위치, 분홍 점선: 기만된 관측이 나타내는 위치, 노란 사각형: 경유점, "
      "초록 삼각형: 관측점",
      "*기만 조건: 기만 범위의 꼭짓점 방향으로 고정된 위치 기만(최대 1.45 m), PyBullet "
      "시뮬레이션 결과(실기체 비행 아님)"]),
    ("p", '왼쪽 시연 정책은 RDDPG와 균등 DR 구성에 자전 억제 벌점을 더하여 별도로 학습한 정책으로, 뒤의 대표 성능표와 동일한 정책은 아니다. 오른쪽 정책은 이 다구간 항로에서 공격이 없어도 실패 빈도가 높았으므로, 그림의 추락을 기만만의 효과로 해석하지 않는다. 또한 관측점에 접근하는 것과 마지막 지점에서 정지를 유지하는 것은 구분하였다. 이 그림은 비행 기록과 시연 체계의 예시로 사용하고, 모델 간 성능 비교는 3.의 동일 평가 결과로 판단한다.'),
    ("h3", "2. 적대적 강화학습의 학습 수렴성"),
    ("p", "방어자와 공격자를 함께 학습시키는 적대적 강화학습은 두 정책이 서로의 변화에 "
          "맞추어 계속 바뀌므로, 학습이 수렴하지 않고 진동하거나 발산할 수 있다. 이에 본 "
          "연구에서 구현한 RDDPG+DR 학습이 안정적으로 수렴하는지를 Critic 손실, Critic이 "
          "예측한 평균 비용(평균 Q), 공격자의 기만 변화율, 무인기의 완주율로 확인하였다. "
          "<그림 3>은 대표 실험 이전 단계(목표 범위 ±1.5 m, 모서리 방향 DR, 추락 벌점 "
          "ζ = 1,000)에서 8회 학습한 기록으로, 파란 선은 평시 비용·추락률 기준을 통과한 "
          "5회 학습의 중앙값, 회색 선은 개별 학습을 나타낸다."),
    ("fig", "fig_train_convergence.png", 15.4,
     "<그림 3> 적대적 강화학습(RDDPG+DR)의 학습 수렴 과정", []),
    ("p", '학습 초기 약 4×10^{4}이던 Critic 손실은 빠르게 감소하여 수백 수준에서 안정되었고, 평균 Q도 학습 초반 이후 낮아져 약 400~500 수준을 보였다. 공격자의 기만 변화율 출력은 초반 상한(1 m/s)에 가까웠다가 이후 0.7~0.8 수준을 유지하였다. 이 변화율은 누적 기만 크기와는 다른 값이므로, 기만량이 범위의 상한에 도달하지 않았다는 뜻은 아니다. 완주율은 학습이 진행될수록 높아져 200만 스텝에서 약 0.93에 도달하였다. 이 곡선은 기준을 통과한 학습에서 안정화 양상을 보여 주지만, 완주가 목표 정지 성공이나 게임 균형의 입증을 뜻하지는 않는다. 8회 중 3회는 평시 비용·추락률 기준을 통과하지 못했으며, 이후 대표 실험의 학습 안정성은 3.에서 따로 정리하였다.'),
    ("h3", "3. 적대적 학습과 균등 DR 결합의 성능 개선"),
    ("p", "일반 강화학습 비교 모델(TD3 기반), RARL, RDDPG, 그리고 RDDPG에 균등 DR을 "
          "결합한 모델을 같은 공격 조건에서 비교하였다. 네 모델은 TD3 기반 모델에 학습 "
          "공격자(RARL), 공격 에너지 벌점(RDDPG), 균등 DR을 한 단계씩 더한 구성이므로, 각 "
          "요소를 더했을 때의 변화를 차례로 볼 수 있다. 모델별·공격 환경별 평균 "
          "임무총비용은 <표 5>, <그림 4>와 같다."),
    ("table", "<표 5> 모델별·공격 환경별 평균 임무총비용",
     ["모델", "공격 없음", "드리프트\n0.05 m/s", "드리프트\n1.0 m/s",
      "독립 학습\n공격자(BR)", "최악\n스크립트"],
     [["TD3 기반 비교 모델", "26,252", "31,007", "36,499", "39,169", "43,234"],
      ["RARL", "30,843", "35,504", "40,964", "53,085", "57,637"],
      ["RDDPG", "27,100", "29,820", "35,241", "48,880", "52,476"],
      ["RDDPG + 균등 DR", "15,615", "20,762", "25,502", "31,564", "33,121"]],
     [4.0, 2.4, 2.4, 2.4, 2.4, 2.4],
     ["center", "center", "center", "center", "center", "center"],
     ["*RDDPG는 학습이 발산한 2회를 제외한 3회의 평균이며, 나머지 모델은 각 5회의 평균이다."],
     [3]),
    ("fig", "fig2_phase6_cost.png", 15.4,
     "<그림 4> 공격 환경별 평균 임무총비용 비교", []),
    ("p", "RDDPG와 균등 DR을 결합한 모델은 다섯 가지 공격 조건 모두에서 가장 낮은 "
          "임무총비용을 보였다. 일반 비교 모델과 비교하면 공격이 없는 조건에서 약 40.5%, "
          "가장 강한 스크립트 공격 조건에서 약 23.4% 비용이 감소하였다. 이는 적대적 학습에 "
          "다양한 공격 방향의 경험을 더하는 방식이 위치 기만 환경의 제어 성능 개선에 활용될 "
          "수 있음을 보여준다."),
    ("pagebreak",),
    ('p_keep', "임무총비용에는 비행 실패 벌점이 포함되므로, 비행 실패(추락) 비율을 따로 정리하면 "
          "<표 6>과 같다. 추락은 기체가 목표에서 14 m 이상 벗어나거나 롤·피치가 90° 이상 "
          "기울어진 경우이다."),
    ("table", "<표 6> 모델별·공격 환경별 추락률(%)",
     ["모델", "공격 없음", "드리프트\n0.05 m/s", "드리프트\n1.0 m/s",
      "독립 학습\n공격자(BR)", "최악\n스크립트"],
     [["TD3 기반 비교 모델", "12.0", "11.2", "12.9", "14.5", "8.5"],
      ["RARL", "2.5", "3.0", "4.7", "5.0", "3.0"],
      ["RDDPG", "1.7", "5.3", "5.1", "0.8", "0.8"],
      ["RDDPG + 균등 DR", "2.5", "4.1", "2.9", "2.0", "2.0"]],
     [4.0, 2.4, 2.4, 2.4, 2.4, 2.4],
     ["center", "center", "center", "center", "center", "center"],
     ["*RDDPG는 학습이 발산한 2회를 제외한 3회의 평균이며, 나머지 모델은 각 5회의 평균이다."],
     []),
    ("p", "TD3 기반 비교 모델은 다섯 조건 모두에서 추락률이 8.5~14.5%로 가장 높았던 반면, "
          "적대적 학습을 적용한 세 모델은 0.8~5.3% 수준이었다. 공격이 없는 조건에서도 TD3 "
          "기반 모델의 추락률은 12.0%였으며, 분석한 사례에서 추락은 목표에서 멀어져서가 "
          "아니라 목표로 이동하는 도중 기체가 크게 기울어 뒤집히면서 발생하였다. 공격 없음 "
          "조건의 임무총비용 차이에는 이러한 추락 빈도의 차이도 반영되어 있다. 한편 RDDPG + "
          "균등 DR의 추락률(2.0~4.1%)이 모든 조건에서 가장 낮지는 않았으므로, 추락률 감소는 "
          "균등 DR만의 효과라기보다 적대적 학습을 적용한 모델들의 공통된 특징으로 볼 수 "
          "있다."),
    ("p", "학습 안정성에서도 차이가 나타났다. RDDPG 단독 구성은 5회 학습 중 2회가 "
          "발산하였으나, 균등 DR을 결합한 구성은 5회 모두 발산 없이 학습을 마쳤다. 다만 "
          "이는 당시 실험 설정에서 확인한 결과이며, 다른 설정에서도 항상 같은 결과가 "
          "나온다고 단정할 수는 없다."),
    ("p", '이 결과는 학습 공격자가 집중한 방향 외에도 다양한 공격을 경험시키는 방식이 유용할 수 있음을 보여준다. 균등 DR은 공격 방향의 편중을 보완하는 역할로 해석할 수 있으며, 이번 대표 평가에서는 독립 학습 공격자와 후보 중 최악 스크립트에서도 낮은 비용을 보였다. 이를 최적 혼합 전략이나 모든 가능한 공격에 대한 성능 보장으로 해석하지는 않는다.'),
    ("pagebreak",),
    ("h3", "4. 연구성과 종합"),
    ("p", "이상의 연구를 통해 확보한 주요 성과는 <표 7>과 같다."),
    ("table", "<표 7> 프로젝트를 통해 확보한 주요 성과",
     ["구분", "확보한 성과"],
     [["시스템 구현", "위치 기만 주입, 방어·공격 정책 학습, 비행 기록·평가 및 3차원 시연이 "
                    "가능한 시뮬레이션 체계"],
      ["문제 정식화", "위치 기만 대응 제어를 POMDP 기반의 2인 제로섬 게임으로 정식화"],
      ["AI 적용", "관측 기만에 맞게 수정한 적대적 강화학습(RDDPG)과 균등 공격 DR을 결합한 "
                "제어 정책 구현"],
      ["성능 개선", "다섯 가지 대표 공격 조건 모두에서 비교 모델 대비 가장 낮은 "
                  "임무총비용 확인"],
      ["비행 안정성", "적대적 학습을 적용한 모델의 추락률이 모든 조건에서 TD3 기반 모델보다 "
                    "낮음 (8.5~14.5% → 0.8~5.3%)"],
      ["학습 안정성", "균등 DR 결합 구성은 5회 학습 모두 발산 없이 완료(RDDPG 단독은 "
                    "5회 중 2회 발산)"],
      ["평가 체계", "드리프트·독립 학습 공격자·최악 스크립트 공격을 함께 쓰는 평가 "
                  "절차 마련"],
      ["후속 과제", "정지 유지·자세 안정성, 보조 센서 활용, 다수 무인기 확장 등 실제 적용을 "
                  "위한 보완 방향 제시"]],
     [3.2, 12.8], ["center", "left"], [], []),

    ("pagebreak",),
    ("h2", "제2절 군 활용 방안"),
    ("h3", "1. 지정 관측 지점으로 이동하는 정찰·감시 무인기"),
    ("p", "운용자가 지정한 관측 지점으로 무인기가 이동하는 상황에서, 위치정보가 천천히 "
          "왜곡될 때 일반 제어 정책과 기만 대응 정책의 이동 경로와 목표 이탈 정도를 비교할 "
          "수 있다. <그림 2>의 시연처럼 여러 경유점을 거쳐 관측점에 접근하는 항로에서 실제 "
          "경로와 기만된 경로를 함께 재생하면, 기만이 임무 경로에 미치는 영향을 운용자가 "
          "직관적으로 확인할 수 있다. 목표 도달뿐 아니라 정지 유지와 자세 안정성을 함께 "
          "평가하면 감시 임무에 "
          "필요한 비행 상태를 확인할 수 있다. 본 연구의 결과는 이러한 정찰·감시 임무를 "
          "위한 이동 및 위치 유지 기능의 기반 기술로 활용할 수 있다."),
    ("h3", "2. 전자전 상황을 가정한 지상 시뮬레이션 평가"),
    ("p", "기체를 실제 위험 환경에 투입하기 전에, 위치정보 기만의 방향·크기·변화율을 "
          "조절하며 비행 정책이 취약한 조건을 찾는 데 활용할 수 있다. 단순 드리프트와 학습 "
          "공격자를 함께 사용하면, 한 가지 공격만 시험할 때 놓치기 쉬운 실패 양상을 확인할 "
          "수 있다. 이는 무인기 운용 전 검토나 제어 소프트웨어 개발 단계의 평가 도구로 "
          "제안할 수 있으며, 본 프로젝트에서는 그 기본 시뮬레이션과 분석 절차를 "
          "마련하였다."),
    ("h3", "3. 항법 센서 신뢰성에 따른 대응 체계 설계"),
    ("p", "위치 기만에 대응하려면 위치 이외의 정보, 즉 기만되지 않은 초기 위치나 속도·관성 "
          "정보의 신뢰성을 함께 활용하는 것이 중요하다. 이를 바탕으로 출발 시 위치를 "
          "확인하고, 속도나 독립된 보조 센서 정보와 위치 측정값의 불일치를 비교하는 구조를 "
          "검토할 수 있다. 관성측정장치(IMU), 기압계, 영상 기반 위치정보 등의 활용 가능성은 "
          "적용할 기체의 센서 구성에 맞추어 후속 연구에서 검증해야 하며, 이번 연구에서 그 "
          "성능을 확인한 것은 아니다."),
    ("h3", "4. 실제 적용을 위한 후속 진행 순서"),
    ("item", "가.", "정상 환경에서 안정적인 이륙·이동·정지 유지 기능 확보"),
    ("item", "나.", "적용할 실기체의 센서와 제어 인터페이스 확인"),
    ("item", "다.", "해당 센서의 편향과 잡음을 시뮬레이션에 반영"),
    ("item", "라.", "다양한 기만 환경에서 위치 유지와 자세 안정성을 함께 평가"),
    ("item", "마.", "실기체 또는 실기체 연동 모의시험으로 적용 가능성 확인"),

    # ------------------------------------------------------------------ 제5장
    ("h1", "제5장 결론", True),
    ("h3", "1. 내용 핵심요약"),
    ("p", "본 연구에서는 위치 기만공격을 받는 무인기의 자율제어 문제를 부분 관측 마르코프 "
          "결정 과정(POMDP) 기반의 2인 제로섬 게임으로 정식화하고, 위치 관측 기만에 맞게 "
          "수정한 적대적 강화학습 알고리즘과 이를 학습·평가하는 시뮬레이션 체계를 "
          "구축하였다. 일반 비교 모델, RARL, RDDPG, 그리고 균등 "
          "DR을 결합한 RDDPG를 공격 환경별로 비교한 결과, RDDPG와 균등 DR을 결합한 모델이 "
          "다섯 가지 대표 공격 조건 모두에서 가장 낮은 임무총비용을 보였다. 일반 비교 모델 "
          "대비 비용은 공격이 없는 조건에서 약 40.5%, 가장 강한 스크립트 공격에서 약 23.4% "
          "감소하였다. 비행 실패 측면에서도 적대적 학습을 적용한 세 모델의 추락률은 "
          "0.8~5.3%로, 모든 조건에서 TD3 기반 모델(8.5~14.5%)보다 낮았다. "
          "또한 RDDPG 단독 구성에서 나타난 학습 발산(5회 중 2회)이 균등 DR을 "
          "결합한 구성에서는 당시 설정 기준으로 나타나지 않았다."),
    ("p", '인지 전자전의 관점에서 본 연구는 공격자와 방어자가 상대의 변화에 맞추어 학습하는 상호 적응 과정을 구현하였다. 대표 실험에서는 학습 공격자만 사용한 구성보다 다양한 공격 방향을 함께 경험한 구성이 낮은 비용을 보였다. 이는 ‘인지형 위협에는 인지형 강건성’이라는 관점에서 상호 적응 학습과 공격 다양화를 함께 고려할 필요가 있음을 보여준다.'),
    ("p", "본 프로젝트의 성과는 AI 제어 모델을 구현한 것에 그치지 않고, 문제를 게임 "
          "이론의 관점에서 정식화하고 다양한 공격 유형에 대한 성능을 비교·분석하여 실제 "
          "적용에 필요한 보완 방향을 제시한 데 있다. 이 결과는 위치정보가 불확실한 상황에서 "
          "무인기의 이동 및 위치 유지 기능을 개발하는 기초 자료이자, 인지 전자전 위협에 "
          "대응하는 무인기 방어 기술의 출발점으로 활용할 수 있다."),
    ("h3", "2. 현 연구의 제한사항과 향후 연구방향"),
    ("p", "현재 결과는 시뮬레이션을 중심으로 하며, 실기체의 센서와 비행 특성까지 확인한 "
          "것은 아니다. 기본 환경에서는 위치정보만 기만하고 속도정보는 기만하지 않았으며, "
          "성능은 주로 비행 동안의 누적 비용과 추락률로 평가하였다. 또한 학습으로 얻은 정책이 "
          "게임의 균형에 실제로 도달했는지는 보장되지 않는다. 특히 본 연구의 상호 적응은 "
          "시뮬레이션 학습 단계에서 이루어지며, 운용 중에 공격의 변화를 실시간으로 인식하고 "
          "정책을 갱신하는 인지 전자전 수준의 온라인 적응은 포함하지 않았다."),
    ("p", '향후에는 목표 정지와 자세 안정성을 개선하고 센서 편향·잡음 및 보조 센서를 반영할 계획이다. 독립 공격 평가와 실기체 연동 모의시험으로 적용 가능성을 확인한다. 다수 무인기의 팀 정찰과 운용 중 공격 변화에 대응하는 온라인 적응도 후속 과제로 검토한다.'),

    # ------------------------------------------------------------------ 참고문헌
    ("h1x", "<참고문헌>"),
    ("refs",),

    # ------------------------------------------------------------------ 붙임
    ("h1x", "<붙임#1 : AI 알고리즘 소스코드>"),
    ("codehead", "1. 전체 학습 흐름 (의사코드)"),
    ("code", PSEUDO),
    ("codehead", "2. 정책 신경망(Actor)"),
    ("code", CODE_ACTOR),
    ("p", "관측을 입력받아 256차원 은닉층 두 개를 거친 뒤 행동을 출력한다. ReLU로 비선형 "
          "관계를 표현하고, 마지막 Tanh와 출력 스케일(max_action)로 행동 범위를 제한한다. "
          "같은 기본 구조를 방어자의 제어 명령과 공격자의 기만 출력에 사용한다."),
    ("pagebreak",),
    ("codehead", "3. 위치 기만의 변화율·범위 제한"),
    ("code", CODE_SPOOF),
    ("p", "공격 정책이 요청한 기만 변화율의 크기가 최대값(pull_rate, 1 m/s)을 넘으면 방향은 "
          "유지한 채 크기만 줄인다. 이를 한 제어 주기(dt)만큼 적분한 뒤 축별 범위(box : "
          "수평 ±1 m, 수직 ±0.3 m)로 제한하므로, 공격자는 정해진 범위와 속도 안에서만 "
          "위치를 기만할 수 있다."),
    ("codehead", "4. 비행 비용과 공격 에너지 벌점"),
    ("code", CODE_COST),
    ("p", "비용은 기만이 섞이지 않은 실제 위치오차로 계산한다. 위치·속도·자세 오차의 "
          "가중합에 실패 벌점을 더한 값이 비행 비용(c_{user})이고, 여기서 공격 에너지 "
          "벌점(η^{2}‖μ‖^{2})을 뺀 값이 적대적 학습의 게임 비용이 된다. 공격자는 이 값을 "
          "키우려 하므로, 기만을 크게 쓸수록 벌점만큼 이득이 줄어든다."),
    ("pagebreak",),
    ("codehead", "5. 방어자·공격자 동시 갱신"),
    ("code", CODE_UPDATE),
    ("p", "방어자와 공격자는 같은 Critic의 평가값을 사용하지만 갱신 방향이 반대이다. "
          "방어자는 평가 비용을 줄이는 방향으로, 공격자는 기울기의 부호를 뒤집어 비용을 "
          "키우는 방향으로 학습한다."),
]
