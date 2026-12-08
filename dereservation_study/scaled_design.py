"""Configurable market size without altering the original simulation-source hash.

The large design inherits every paper scenario, changes only num_students,
and leaves the number of institutions and list-length sweep unchanged.
"""
from dataclasses import replace

from .experiments import proposed_design

PROFILES = ("smoke", "quick", "paper", "large")
DEFAULT_SEED = 271828
DEFAULT_LARGE_STUDENTS = 2000


def configured_design(profile="large", *, num_students=None, repetitions=None,
                      base_seed=DEFAULT_SEED):
    """Return (scenarios, repetitions, safe default result-directory name)."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    scenarios, default_repetitions = proposed_design(
        "paper" if profile == "large" else profile
    )
    original_n = scenarios[0].parameters["num_students"]
    n = (DEFAULT_LARGE_STUDENTS if profile == "large" else original_n
         ) if num_students is None else num_students
    count = default_repetitions if repetitions is None else repetitions
    if type(n) is not int or n < 1:
        raise ValueError("num_students must be a positive integer")
    if type(count) is not int or count < 1:
        raise ValueError("repetitions must be a positive integer")
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("base_seed must be a nonnegative integer")
    scenarios = [replace(s, parameters={**s.parameters, "num_students": n})
                 for s in scenarios]
    # Preserve the legacy paths for all unchanged profiles, and prevent a
    # modified size, replicate count, or seed from using the wrong cache.
    directory = profile
    if profile == "large" or n != original_n:
        directory += f"_n{n}"
    if count != default_repetitions:
        directory += f"_r{count}"
    if base_seed != DEFAULT_SEED:
        directory += f"_seed{base_seed}"
    return scenarios, count, directory


def describe_design(scenarios, repetitions, workers, output, suites):
    """Make the requested market count and output directory explicit."""
    n = sorted({s.parameters["num_students"] for s in scenarios})
    schools = sorted({s.parameters["num_institutions"] for s in scenarios})
    markets = len(scenarios) * repetitions
    runs = sum(len(suites[s.regime]) for s in scenarios) * repetitions
    print(f"Study: students={n}, institutions={schools}; "
          f"{len(scenarios)} settings x {repetitions} replications = "
          f"{markets:,} markets, {runs:,} mechanism runs; workers={workers}." , flush=True)
    print(f"Output: {output}", flush=True)
