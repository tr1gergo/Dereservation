"""Process-parallel study runner, compatible with the original checkpoints.

A worker processes one complete paired market. Only the parent writes files.
The original hashed simulation modules are unchanged; the orchestration code
has its own hash in execution_metadata.json. Runtime observations record the
configured worker limit because concurrent timings are not serial benchmarks.
"""

from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from copy import deepcopy
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import time

import pandas as pd

from .algorithms import algorithm_suite
from .experiments import (
    StudyResults, _clean_json, _compatible_platform, _manifest,
    _paired_welfare, _write_json,
)
from .generation import generate_indian_market, generate_overlapping_market
from .metrics import evaluate_outcome, group_outcomes, institution_outcomes
from .reporting import TABLE_NAMES, load_or_run_study


def _warm_worker():
    # Exclude NetworkX's cold import from matching timings if used by a choice.
    import networkx  # noqa: F401


def _run_market(scenario, replicate, seed, algorithms, runtime_platform,
                worker_limit, save_assignments):
    """The same per-market operations, seed, and timing scope as run_study."""
    generator = (generate_indian_market if scenario.regime == "indian"
                 else generate_overlapping_market)
    market = generator(seed=seed, **scenario.parameters)
    identity = f"{scenario.name}__seed={seed}"
    context = {"instance_id": identity, "scenario": scenario.name,
               "regime": scenario.regime, "axis": scenario.axis,
               "value": scenario.value, "replicate": replicate, "seed": seed,
               "num_students": len(market.students),
               "num_institutions": len(market.institutions)}
    batch = {key: [] for key in TABLE_NAMES}
    outputs, feasibility = {}, {}
    algorithms = list(algorithms)
    random.Random(seed + 13).shuffle(algorithms)
    for algorithm in algorithms:
        isolated_market = deepcopy(market)
        start = time.perf_counter()
        outcome = algorithm.run(isolated_market)
        runtime = time.perf_counter() - start
        metrics = evaluate_outcome(market, outcome, algorithm, runtime)
        feasibility[algorithm.name] = metrics["eligibility_feasible"]
        batch["outcomes"].append({**context, "algorithm": algorithm.name,
                                  "runtime_platform": runtime_platform,
                                  "runtime_worker_limit": worker_limit, **metrics})
        batch["groups"].extend({**context, "algorithm": algorithm.name, **row}
                               for row in group_outcomes(market, outcome))
        batch["institutions"].extend({**context, "algorithm": algorithm.name, **row}
                                     for row in institution_outcomes(market, outcome))
        outputs[algorithm.name] = outcome
    batch["welfare"] = [{**context, **row}
                        for row in _paired_welfare(market, outputs, "BT", feasibility)]
    if save_assignments:
        batch["assignments"] = {name: {"matching": out.matching,
                                      "assignments": out.assignments,
                                      "released_quotas": out.released_quotas}
                                for name, out in outputs.items()}
    return batch


def load_or_run_study_parallel(scenarios, repetitions, base_seed, suites, output_dir,
                               resume=True, save_assignments=False, workers=1,
                               verbose=True):
    """Resume original serial checkpoints and compute missing markets in parallel.

    workers is a process limit; workers=1 runs sequentially in this process.
    Do not run multiple study sessions against the same output directory.
    The manifest and checkpoint keys intentionally match the original runner.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    scenarios = list(scenarios)
    if not scenarios or len({s.name for s in scenarios}) != len(scenarios):
        raise ValueError("Supply nonempty, uniquely named scenarios")
    regimes = sorted({s.regime for s in scenarios})
    if not set(regimes) <= {"indian", "overlapping"}:
        raise ValueError("Supply Indian or overlapping scenarios")
    suites = suites or {regime: algorithm_suite(regime) for regime in regimes}
    for regime in regimes:
        names = [a.name for a in suites[regime]]
        if not names or len(names) != len(set(names)):
            raise ValueError("Each regime needs uniquely named algorithms")

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    # Complete results can be loaded by the original reader with no rerun.
    if resume and manifest_path.is_file() and all(
            (directory / f"{name}.csv").is_file() for name in TABLE_NAMES):
        result = load_or_run_study(scenarios, repetitions, base_seed, suites,
                                   directory, resume=True,
                                   save_assignments=save_assignments)
        if "runtime_worker_limit" not in result.outcomes:
            result.outcomes["runtime_worker_limit"] = 1
        else:
            result.outcomes["runtime_worker_limit"] = result.outcomes["runtime_worker_limit"].fillna(1).astype(int)
        if verbose:
            _warn_timings(result.outcomes)
        return result

    manifest = _manifest(scenarios, repetitions, base_seed, suites)
    manifest["save_assignments"] = save_assignments
    runtime_platform = manifest["platform"]
    if manifest_path.exists() and resume:
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        differences = [key for key, value in _clean_json(manifest).items()
                       if key != "platform" and saved.get(key) != value]
        if not _compatible_platform(saved.get("platform"), runtime_platform):
            differences.append("platform")
        if differences:
            raise ValueError(f"Checkpoint settings differ in {', '.join(differences)}. "
                             "Use the original environment/settings or another output directory.")
        manifest["platform"] = saved["platform"]
        if "checkpoint_source_sha256" in saved:
            manifest["checkpoint_source_sha256"] = saved["checkpoint_source_sha256"]
    _write_json(manifest_path, manifest)
    checkpoint_directory = directory / "checkpoints"
    checkpoint_directory.mkdir(exist_ok=True)
    checkpoint_config = _clean_json(manifest)
    checkpoint_config["source_sha256"] = checkpoint_config.pop(
        "checkpoint_source_sha256", checkpoint_config["source_sha256"])
    checkpoint_prefix = json.dumps(checkpoint_config, sort_keys=True)

    total = len(scenarios) * repetitions
    jobs, batches = [], {}
    for scenario in scenarios:
        for replicate in range(repetitions):
            seed = base_seed + replicate
            identity = f"{scenario.name}__seed={seed}"
            key = hashlib.sha256((checkpoint_prefix + identity).encode()).hexdigest()[:24]
            checkpoint = checkpoint_directory / f"{key}.json"
            index = len(jobs) + len(batches)
            if resume and checkpoint.is_file():
                batch = json.loads(checkpoint.read_text(encoding="utf-8"))
                for row in batch["outcomes"]:
                    row.setdefault("runtime_platform", manifest["platform"])
                    row.setdefault("runtime_worker_limit", 1)
                batches[index] = batch
            else:
                jobs.append((index, identity, checkpoint, scenario, replicate, seed))

    resumed = len(batches)
    worker_limit = min(workers, max(1, len(jobs)))
    # Separate execution provenance does not alter the legacy checkpoint keys.
    execution_path = directory / "execution_metadata.json"
    execution = {"runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "requested_workers": workers, "effective_worker_limit": worker_limit,
                 "resumed_markets": resumed, "pending_at_start": len(jobs),
                 "runtime_note": "Concurrent wall-clock times are not comparable to dedicated serial timings."}
    _write_json(execution_path, execution)
    if verbose:
        print(f"Resumed {resumed}/{total} markets; {len(jobs)} pending; "
              f"worker limit={worker_limit} (logical CPUs={os.cpu_count()}).", flush=True)

    def arguments(job):
        _, _, _, scenario, replicate, seed = job
        return (scenario, replicate, seed, suites[scenario.regime], runtime_platform,
                worker_limit, save_assignments)

    def collect(job, batch):
        index, identity, checkpoint, *_ = job
        _write_json(checkpoint, batch)
        batches[index] = batch
        if verbose:
            print(f"[{len(batches)}/{total}] completed {identity}", flush=True)

    if jobs and worker_limit == 1:
        _warm_worker()
        for job in jobs:
            collect(job, _run_market(*arguments(job)))
    elif jobs:
        # Spawn is supported by macOS, Windows, and Linux. Workers use an
        # importable module-level function, also safe from Jupyter.
        pending = iter(jobs)
        with ProcessPoolExecutor(max_workers=worker_limit,
                                 mp_context=mp.get_context("spawn"),
                                 initializer=_warm_worker) as pool:
            active = {}

            def submit_next():
                job = next(pending, None)
                if job is not None:
                    active[pool.submit(_run_market, *arguments(job))] = job

            for _ in range(min(len(jobs), 2 * worker_limit)):
                submit_next()
            try:
                while active:
                    finished, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in finished:
                        job = active.pop(future)
                        collect(job, future.result())
                        submit_next()
            except BaseException:
                for future in active:
                    future.cancel()
                # Already-written market checkpoints remain available.
                raise

    if len(batches) != total:
        raise RuntimeError(f"Only {len(batches)} of {total} markets completed")
    # Reassemble in the original scenario/replicate order, regardless of
    # worker completion order. Use the original CSV column ordering.
    frames = {}
    preferred = ["instance_id", "regime", "scenario", "axis", "value",
                 "replicate", "seed", "algorithm"]
    for key in TABLE_NAMES:
        frame = pd.DataFrame([row for index in range(total) for row in batches[index][key]])
        first = [column for column in preferred if column in frame]
        frames[key] = frame.reindex(columns=first + sorted(set(frame.columns) - set(first)))
    result = StudyResults(**frames, manifest=manifest)
    result.save(directory)
    if verbose:
        _warn_timings(result.outcomes)
    return result


def _warn_timings(outcomes):
    if "runtime_worker_limit" in outcomes and (outcomes["runtime_worker_limit"] > 1).any():
        print("NOTE: Some timings were measured during concurrent market runs. "
              "Do not mix them with dedicated serial timings in a paper runtime comparison. "
              "Filter by runtime_worker_limit or run a separate serial timing benchmark.", flush=True)
