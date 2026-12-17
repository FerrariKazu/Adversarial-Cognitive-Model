"""Verify particle populations, budgets, invariants, and working-memory formula."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
cfg = json.loads((ROOT / "11_SOFTWARE_ENGINEERING/runtime_defaults.json").read_text())

assert cfg["particles_parent"] == 512
assert cfg["particles_candidate"] == 512
assert cfg["particles_retained"] == 512
assert cfg["max_persistent_particles"] == 1536
assert cfg["max_working_memory_mb"] == 256
assert cfg["assignment_cap"] == 256
assert cfg["search_node_cap"] == 4096
assert cfg["assignment_work_cap"] == 131072
assert cfg["search_work_cap"] == 2097152
assert cfg["tail_tolerance"] == 1e-4
assert cfg["ess_fraction"] == 0.5
assert cfg["lag_epochs"] == 30

# Derived invariants
assert cfg["particles_candidate"] == cfg["particles_parent"]
assert cfg["particles_retained"] == cfg["particles_parent"]
assert cfg["max_persistent_particles"] == cfg["particles_retained"] + 2 * cfg["particles_retained"]
assert cfg["assignment_work_cap"] == cfg["particles_parent"] * cfg["assignment_cap"]
assert cfg["search_work_cap"] == cfg["particles_parent"] * cfg["search_node_cap"]

# Working memory formula
S_particle = 8192
S_assignment = 512
L = cfg["lag_epochs"]
N = cfg["particles_parent"]
M_work = N * (S_particle + cfg["assignment_cap"] * S_assignment) + N * S_particle + L * cfg["particles_retained"] * S_particle
assert M_work == 201326592, M_work
assert M_work <= cfg["max_working_memory_mb"] * 1024 * 1024

print("PASS verify_particle_budgets")
print(f"M_work={M_work} bytes ({M_work/1024/1024:.2f} MiB)")
print(f"N_persistent_max={cfg['max_persistent_particles']}")
