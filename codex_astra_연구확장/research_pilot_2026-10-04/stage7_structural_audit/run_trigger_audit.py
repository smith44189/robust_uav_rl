"""Bounded 13-case trigger audit with owned processes and explicit censoring.

Default: three owned subprocesses maximum; 90 seconds per LP and a hard
180-second parent watchdog per case, including process/import overhead.
No alternate solver or retry is chosen after observing outcomes. Every case
is included in results.json as completed, censored, or failed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter, sleep
import traceback

import numpy as np
import scipy

from trigger_mixture import GameSpec, build_game, solve_trigger_mixture, engineering_checks, TOLERANCE

ROOT = Path(__file__).resolve().parent
STAGE5 = ROOT.parent/'stage5_exact_query_game'
STAGE6 = ROOT.parent/'stage6_policy_mechanism'
PRIMARY = STAGE6/'run_01'
MAX_WORKERS = 3
LP_SECONDS = 90.
CASE_SECONDS = 180.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    # Atomic replacement prevents the coordinator reading a half-written result.
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify_sources(manifest):
    for path, digest in manifest.items():
        assert sha(Path(path)) == digest, f'Frozen source/reference changed: {path}'


def worker(out, case_id):
    started = perf_counter()
    folder = out/'cases'/case_id
    job = next(row for row in read(out/'case_manifest.json') if row['case_id'] == case_id)
    hashes = read(out/'source_manifest.json')
    try:
        verify_sources(hashes)
        save(folder/'worker_status.json', dict(status='running', phase='building', pid=__import__('os').getpid()))
        reference = read(Path(job['reference_path']))
        assert sha(Path(job['reference_path'])) == job['reference_sha256']
        game = build_game(GameSpec(**job['spec']))
        save(folder/'worker_status.json', dict(status='running', phase='solving_expanded_and_BR', pid=__import__('os').getpid()))
        solution = solve_trigger_mixture(game, lp_seconds=LP_SECONDS, method='highs')
        full = reference['references']['full_history_optimal']['value']
        fixed_mixture = reference['references']['private_fixed_mixture']['value']
        rule_references = {rule: {label: item['value'] for label, item in methods.items()}
                           for rule, methods in reference['rules'].items()}
        optimal_rules = [values['optimal_control'] for values in rule_references.values() if 'optimal_control' in values]
        assert full <= solution['value']+TOLERANCE, 'Restricted class cannot outperform the full game'
        assert solution['value'] <= fixed_mixture+TOLERANCE, 'Private fixed schedules are a subclass'
        assert solution['value'] <= min(optimal_rules)+TOLERANCE, 'Declared alarm rules are subclasses'
        arrays = {key: value for key, value in solution.items() if isinstance(value, np.ndarray)}
        np.savez_compressed(folder/'solution.npz', **arrays)
        result = {key: value for key, value in solution.items() if not isinstance(value, np.ndarray)}
        result.update(case_id=case_id, split=job['split'], task=job['task'], spec=job['spec'],
                      source_reference_path=job['reference_path'], source_reference_sha256=job['reference_sha256'],
                      references=dict(full_history_optimal=full, private_fixed_mixture=fixed_mixture,
                                      all_stage6_rule_values=rule_references),
                      excess_over_full=solution['value']-full,
                      relative_excess_over_full=(solution['value']-full)/full if full > 0 else None,
                      equal_full_within_tolerance=abs(solution['value']-full) <= TOLERANCE,
                      mixture_weights=solution['lambdas'].tolist(), policy_file='solution.npz',
                      base_game_stats=game.stats, status='completed', worker_seconds=perf_counter()-started)
        verify_sources(hashes)
        save(folder/'result.json', result)
        save(folder/'worker_status.json', dict(status='completed', worker_seconds=perf_counter()-started))
        return 0
    except Exception as error:
        message = str(error)
        timed_out = isinstance(error, RuntimeError) and ('time limit' in message.lower() or 'time_limit' in message.lower())
        status = 'censored' if timed_out else 'failed'
        result = dict(case_id=case_id, split=job['split'], task=job['task'], spec=job['spec'], status=status,
                      reason='LP_time_limit' if timed_out else 'worker_exception', exception_type=type(error).__name__,
                      message=message, traceback=traceback.format_exc(), worker_seconds=perf_counter()-started,
                      partial_solution_used_as_value=False)
        save(folder/'result.json', result)
        save(folder/'worker_status.json', dict(status=status, reason=result['reason']))
        print(traceback.format_exc(), flush=True)
        return 2 if timed_out else 3


def run(out):
    protocol = read(ROOT/'protocol.json')
    assert protocol['case_selection']['filter'].startswith('All and only the 13')
    assert protocol['optimization']['solver_seconds_per_primal_or_dual'] == LP_SECONDS
    assert protocol['optimization']['hard_seconds_per_case'] == CASE_SECONDS
    assert protocol['optimization']['maximum_parallel_cases'] == MAX_WORKERS
    assert read(PRIMARY/'status.json')['status'] == 'completed'
    selected = [item for item in read(PRIMARY/'case_manifest.json') if item['spec']['query_budget'] == 1]
    assert len(selected) == 13
    assert sum(item['split'] == 'existing' for item in selected) == 4
    assert sum(item['split'] == 'new_parameters' for item in selected) == 9
    for item in selected:
        assert item['spec']['horizon'] == 3 and item['spec']['attack_budget'] == 1
        assert item['spec']['initial_support'] is None
        reference_path = PRIMARY/'cases'/item['case_id']/'result.json'
        assert read(reference_path)['status'] == 'completed'
        item.update(reference_path=str(reference_path), reference_sha256=sha(reference_path))
    out.mkdir(parents=True, exist_ok=False)
    (out/'cases').mkdir()
    shutil.copy2(ROOT/'protocol.json', out/'protocol.json')
    save(out/'case_manifest.json', selected)
    sources = [ROOT/'trigger_mixture.py', ROOT/'run_trigger_audit.py', ROOT/'protocol.json',
               STAGE5/'game.py', PRIMARY/'protocol.json', PRIMARY/'source_manifest.json',
               PRIMARY/'case_manifest.json', PRIMARY/'results.json', PRIMARY/'status.json']
    sources.extend(Path(item['reference_path']) for item in selected)
    hashes = {str(path): sha(path) for path in sources}
    save(out/'source_manifest.json', hashes)
    save(out/'environment.json', dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                      platform=platform.platform(), solver='highs', max_workers=MAX_WORKERS,
                                      lp_seconds=LP_SECONDS, hard_case_seconds=CASE_SECONDS,
                                      worker_environment=dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'),
                                      timings='Concurrent bounded audit; not a controlled comparison against prior serial runtimes'))
    import os
    environment = os.environ.copy()
    environment.update(PYTHONUTF8='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    started = perf_counter()
    pending, active, finished = list(selected), {}, {}
    interrupted = False
    try:
        while pending or active:
            while pending and len(active) < MAX_WORKERS:
                job = pending.pop(0); case_id = job['case_id']; folder = out/'cases'/case_id
                folder.mkdir()
                log = (folder/'worker.log').open('wb')
                command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', case_id, '--output', str(out)]
                process = subprocess.Popen(command, cwd=str(ROOT), env=environment, stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                active[case_id] = dict(job=job, process=process, log=log, start=perf_counter(), command=command)
                save(folder/'process.json', dict(pid=process.pid, command=command, owned_by_this_runner=True,
                                                hard_seconds=CASE_SECONDS, started_utc=datetime.now(timezone.utc).isoformat()))
            now = perf_counter()
            for case_id, current in list(active.items()):
                process = current['process']; elapsed = now-current['start']; folder = out/'cases'/case_id
                exit_code = process.poll()
                if exit_code is None and elapsed >= CASE_SECONDS:
                    process.terminate()  # Exactly the child PID created above, no unrelated process selection.
                    try:
                        process.wait(timeout=5.)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait(timeout=5.)
                    job = current['job']
                    result = dict(case_id=case_id, split=job['split'], task=job['task'], spec=job['spec'],
                                  status='censored', reason='hard_180_second_owned_process_limit',
                                  elapsed_seconds=elapsed, owned_pid=process.pid, partial_solution_used_as_value=False)
                    save(folder/'result.json', result)
                    save(folder/'worker_status.json', dict(status='censored', reason=result['reason']))
                    exit_code = process.returncode
                if exit_code is not None:
                    current['log'].close()
                    if (folder/'result.json').exists():
                        result = read(folder/'result.json')
                    else:
                        result = dict(case_id=case_id, status='failed', reason='worker_exit_without_result',
                                      exit_code=exit_code, partial_solution_used_as_value=False)
                        save(folder/'result.json', result)
                    result['process_exit_code'] = exit_code
                    result['parent_observed_seconds'] = perf_counter()-current['start']
                    save(folder/'result.json', result)
                    finished[case_id] = result
                    del active[case_id]
                    print(json.dumps(dict(case_id=case_id, status=result['status'],
                                          value=result.get('value'), gap=result.get('excess_over_full'),
                                          seconds=result['parent_observed_seconds'])), flush=True)
            save(out/'status.json', dict(status='running', completed=len(finished), total=len(selected),
                                         active=[dict(case_id=case_id, pid=item['process'].pid,
                                                      elapsed_seconds=perf_counter()-item['start']) for case_id,item in active.items()],
                                         pending=len(pending), elapsed_seconds=perf_counter()-started))
            if active:
                sleep(.1)
    except BaseException:
        interrupted = True
        raise
    finally:
        if interrupted:
            for case_id, current in active.items():
                process = current['process']
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5.)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait(timeout=5.)
                current['log'].close()
                save(out/'cases'/case_id/'interruption.json', dict(status='interrupted', owned_pid=process.pid))
            save(out/'status.json', dict(status='interrupted', completed=len(finished), total=len(selected),
                                         elapsed_seconds=perf_counter()-started))
    ordered = [finished[item['case_id']] for item in selected]
    verify_sources(hashes)
    save(out/'results.json', ordered)
    counts = {status: sum(row['status'] == status for row in ordered) for status in ('completed', 'censored', 'failed')}
    final_status = 'completed_with_failures' if counts['failed'] else ('completed_with_censoring' if counts['censored'] else 'completed')
    save(out/'status.json', dict(status=final_status, total_cases=len(ordered), counts=counts,
                                 elapsed_seconds=perf_counter()-started, completed_utc=datetime.now(timezone.utc).isoformat(),
                                 sources_unchanged=True, all_attempted_cases_reported=True))
    save(out/'artifact_manifest.json', {str(path.relative_to(out)): sha(path)
                                       for path in sorted(out.rglob('*')) if path.is_file()})
    print(json.dumps(read(out/'status.json')), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'run_01')
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--worker', type=str)
    args = parser.parse_args()
    if args.engineering:
        print(json.dumps(engineering_checks(), indent=2))
    elif args.worker:
        raise SystemExit(worker(args.output.resolve(), args.worker))
    else:
        run(args.output.resolve())


if __name__ == '__main__':
    main()
