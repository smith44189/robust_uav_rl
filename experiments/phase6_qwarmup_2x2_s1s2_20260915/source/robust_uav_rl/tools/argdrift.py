# -*- coding: utf-8 -*-
"""환경 센서·상자 인자의 두 정의가 어긋나지 않는지 확인한다.

■ 왜 필요한가
    train_phase2.py 는 상세한 help 를 갖춘 인라인 정의를 갖고 있고,
    train_phase2_td3.py / train_best_response.py 는 공유 함수
    add_env_sensor_args() 로 같은 인자를 등록한다.  두 정의의 **기본값**이
    어긋나면 팔마다 다른 환경에서 학습되는데 에러가 나지 않는다.
    이 시험이 그것을 막는다.

■ 사용
    python tools/argdrift.py     (통과하면 종료코드 0)
"""
import argparse
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from robust_uav_rl.train_phase2 import (ENV_SENSOR_ARGS,      # noqa: E402
                                        add_env_sensor_args,
                                        env_sensor_kwargs)
import robust_uav_rl.train_phase2 as tp2                       # noqa: E402


def parser_of_train_phase2():
    """train_phase2 의 인라인 파서 블록만 실행해 파서를 얻는다."""
    src = io.open(tp2.__file__, encoding="utf-8").read()
    i = src.index("    p = argparse.ArgumentParser()")
    out = []
    for line in src[i:].split("\n"):
        s = line.strip()
        if s.startswith("args") or s.startswith("main("):
            break
        out.append(line[4:] if line.startswith("    ") else line)
    ns = {"argparse": argparse}
    exec("\n".join(out), ns)     # noqa: S102 — 자기 저장소의 코드다
    return ns["p"]


def spec(p, dests):
    out = {}
    for d in dests:
        a = next((x for x in p._actions if x.dest == d), None)
        assert a is not None, "인자 %s 가 파서에 없다" % d
        out[d] = (a.default,
                  getattr(getattr(a, "type", None), "__name__", None),
                  tuple(a.choices) if a.choices else None,
                  isinstance(a, argparse._StoreTrueAction))
    return out


def main():
    a = spec(parser_of_train_phase2(), ENV_SENSOR_ARGS)
    b = spec(add_env_sensor_args(argparse.ArgumentParser()), ENV_SENSOR_ARGS)
    bad = []
    for d in ENV_SENSOR_ARGS:
        if a[d] != b[d]:
            bad.append((d, a[d], b[d]))
    print("검사 인자 %d 개" % len(ENV_SENSOR_ARGS))
    if bad:
        print("\n☠ 표류 발견 %d 건 (train_phase2 인라인  vs  add_env_sensor_args)"
              % len(bad))
        for d, x, y in bad:
            print("  %-20s %r\n  %-20s %r" % (d, x, "", y))
        return 1

    # env_sensor_kwargs 가 make_env 시그니처와 맞는지도 확인한다.
    import inspect
    sig = set(inspect.signature(tp2.make_env).parameters)
    ns = argparse.Namespace(**{d: (False if b[d][3] else b[d][0])
                               for d in ENV_SENSOR_ARGS})
    kw = env_sensor_kwargs(ns)
    unknown = sorted(set(kw) - sig)
    if unknown:
        print("\n☠ env_sensor_kwargs 가 make_env 가 모르는 키를 만든다:", unknown)
        return 1
    print("환경 키워드 %d 개, 모두 make_env 시그니처에 존재" % len(kw))
    print("\n★표류 없음★  두 정의가 일치한다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
