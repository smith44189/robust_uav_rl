"""Resume frozen stage 2/3 work with a recorded scheduling-only override.

Run as a file so the experiment's frozen package, rather than the working
package, can be imported. Original plan, source hashes and scientific budgets
remain unchanged. Invoke only after the old controller/workers have exited.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time


def probe(job):
    """Independent deterministic timing probe, outside scientific result files."""
    from robust_uav_rl.eval.mission_phase6 import evaluate_checkpoint
    import torch
    torch.set_num_threads(1)
    checkpoint, seeds = job
    result = evaluate_checkpoint(checkpoint, ['uniform'], seeds)
    return [(e['seed'], e['J_user'], e['duration_s']) for e in result['episodes']]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--benchmark', action='store_true')
    a = p.parse_args()
    if not 2 <= a.workers <= 16:
        p.error('workers must be 2..16')
    output = Path(a.output).resolve()
    plan = json.loads((output/'plan.json').read_text(encoding='utf-8'))
    source = Path(plan['source'])
    sys.path.insert(0, str(source))
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ.update(PYTHONPATH=str(source), PYTHONUTF8='1', CUDA_VISIBLE_DEVICES='-1')
    pipeline = importlib.import_module('robust_uav_rl.tools.run_phase6_stage23')
    if Path(pipeline.__file__).resolve().parents[2] != source:
        raise RuntimeError('Wrong package imported')
    if a.benchmark:
        checkpoint = plan['runs'][0]['candidates'][-1]['checkpoint']
        jobs = [(checkpoint, list(range(11_800_000,11_800_010)))]*a.workers
        records, baseline = [], None
        for workers in (2,a.workers):
            with ProcessPoolExecutor(max_workers=workers) as pool:
                # Includes process startup: use a separate first batch to warm up.
                list(pool.map(probe, [(checkpoint,[11_800_000])]*a.workers))
                start = time.perf_counter()
                rows = list(pool.map(probe, jobs))
                seconds = time.perf_counter()-start
            if baseline is None:
                baseline = rows
            if rows != baseline:
                raise RuntimeError('Parallel evaluation changed deterministic results')
            records.append(dict(workers=workers, seconds=seconds,
                                episodes=sum(len(r) for r in rows)))
        report = dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                      records=records, exact_results_match=True,
                      observed_speedup=records[0]['seconds']/records[1]['seconds'],
                      note='Small evaluation probe; does not predict BR training scaling exactly.')
        pipeline.write(output/'parallel_benchmark.json', report)
        print(json.dumps(report, indent=2))
        return
    with pipeline.execution_lock(output):
        previous = pipeline.read(output/'status.json')
        record = dict(created_utc=datetime.now(timezone.utc).isoformat(),
            prior_status=previous, original_workers=plan['workers'], workers=a.workers,
            threads_per_worker=1, pid=os.getpid(),
            plan_sha256=pipeline.sha256(output/'plan.json'),
            launcher=str(Path(__file__).resolve()),
            launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            reason='User requested faster execution; scheduling-only override; fixed evaluation seeds, candidate sets and BR budgets unchanged.')
        history = output/'runtime_history'
        history.mkdir(exist_ok=True)
        pipeline.write(history/f'parallel_{time.time_ns()}.json', record)
        pipeline.write(output/'runtime_schedule.json', record)

        def pool_factory(*args, **kwargs):
            kwargs['max_workers'] = a.workers
            return ProcessPoolExecutor(*args, **kwargs)

        original_status = getattr(pipeline, 'update_status',
            lambda folder, data: pipeline.write(folder/'status.json', data))

        def status_with_schedule(folder, data):
            data = dict(data, workers=a.workers, threads_per_worker=1)
            original_status(folder, data)

        pipeline.ProcessPoolExecutor = pool_factory
        pipeline.update_status = status_with_schedule

        def run_jobs_with_lightweight_br(folder, stage, worker, jobs):
            """Avoid a second heavy Python process around each BR subprocess."""
            started = time.time()
            results, failures = [], []
            executor_cls = ThreadPoolExecutor if stage == 'stage3_br_train' else pool_factory
            executor_name = 'threads-launching-training-subprocesses' if stage == 'stage3_br_train' else 'processes'
            status_with_schedule(folder, dict(status='running', stage=stage,
                completed=0, total=len(jobs), pid=os.getpid(), executor=executor_name,
                updated_utc=datetime.now(timezone.utc).isoformat()))
            print(f'{stage}: {len(jobs)} jobs ({executor_name}, workers={a.workers})', flush=True)
            with executor_cls(max_workers=a.workers) as pool:
                futures = {pool.submit(worker, str(folder), job): i for i,job in enumerate(jobs)}
                for future in as_completed(futures):
                    try:
                        results.append((futures[future], future.result()))
                    except Exception as exc:
                        failures.append(dict(job=futures[future], error=repr(exc)))
                    status_with_schedule(folder, dict(status='running', stage=stage,
                        completed=len(results), total=len(jobs), failures=failures,
                        pid=os.getpid(), executor=executor_name,
                        elapsed_seconds=time.time()-started,
                        updated_utc=datetime.now(timezone.utc).isoformat()))
                    print(f'{stage}: {len(results)}/{len(jobs)}, failures={len(failures)}', flush=True)
            if failures:
                raise RuntimeError(f'{stage}: {failures}')
            return [r for _,r in sorted(results)]

        pipeline.run_jobs = run_jobs_with_lightweight_br
        try:
            pipeline.execute(output)
        except BaseException as exc:
            status = pipeline.read(output/'status.json')
            status.update(status='failed', error=repr(exc),
                          updated_utc=datetime.now(timezone.utc).isoformat())
            status_with_schedule(output, status)
            raise


if __name__=='__main__':
    main()
