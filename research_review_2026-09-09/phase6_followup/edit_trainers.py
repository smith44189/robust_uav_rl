"""One-time, guarded edits; original working files are saved in before/."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def replace_once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new, 1)


for name in ('train_phase2.py', 'train_phase2_td3.py'):
    path = ROOT / 'robust_uav_rl' / name
    text = path.read_text(encoding='utf-8')
    text = replace_once(text, 'from robust_uav_rl.utils.logger import Logger',
        'from robust_uav_rl.utils.logger import Logger\n'
        'from robust_uav_rl.training_dr import episode_spoofer')
    start = text.index('        dr_ep = (args.dr_corner_prob')
    end = text.index('            dr_spoofer.reset()', start) + len('            dr_spoofer.reset()')
    text = text[:start] + (
        '        dr_spoofer = episode_spoofer(\n'
        '            env, args.seed, ep, args.dr_corner_prob, args.dr_uniform)\n'
        '        dr_ep = dr_spoofer is not None') + text[end:]
    if name == 'train_phase2_td3.py':
        text = replace_once(text, '        twin_reduce=args.twin_reduce,',
                            '        twin_reduce=args.twin_reduce,\n        critic_mode=args.critic,')
        text = text.replace('_, obs, _ = env.reset()', 'state, obs, _ = env.reset()')
        text = text.replace('_, next_obs, _, term, trunc, info = env.step(',
                            'next_state, next_obs, _, term, trunc, info = env.step(')
        text = text.replace('next_obs, float(term))',
                            'next_obs, float(term),\n                    true_state=state, next_true_state=next_state)')
        text = text.replace('            obs = next_obs', '            state, obs = next_state, next_obs')
        text = replace_once(text, '    p.add_argument("--spoof",',
            '    p.add_argument("--critic", default="obs", choices=["obs", "true", "both"],\n'
            '                   help="Critic information; actor always uses observations")\n'
            '    p.add_argument("--dr_uniform", action="store_true",\n'
            '                   help="Use the same spherical-direction DR as RDDPG")\n'
            '    p.add_argument("--spoof",')
        text = replace_once(text, 'RandomSpoofer(ctrl_freq=int(env.CTRL_FREQ))',
            'RandomSpoofer(mu_max_xy=env._mu_max_xy, mu_max_z=env._mu_max_z,\n'
            '                   pull_rate=env._pull_rate, ctrl_freq=int(env.CTRL_FREQ),\n'
            '                   rng=np.random.RandomState(args.seed + 7009))')
    # Stop exactly at the requested update budget, with the last physical transition
    # stored normally. A collection boundary is not an environment termination.
    anchor = '            state, obs = next_state, next_obs'
    # Only the training loop, not the warmup branch.
    pos = text.index(anchor, text.index('        dr_ep = dr_spoofer is not None')) + len(anchor)
    text = text[:pos] + ('\n            if args.max_steps is not None and agent._total_it >= args.max_steps:\n'
                        '                break') + text[pos:]
    path.write_text(text, encoding='utf-8')
