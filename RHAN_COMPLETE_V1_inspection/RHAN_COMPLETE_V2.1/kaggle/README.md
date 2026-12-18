# Running RHAN COMPLETE v2 on Kaggle (2 × T4, sessions of about 5 hours)

This directory holds four small command-line wrappers. The code behind them is `rhan/kaggle/` (it is not called `kaggle/` as a package on purpose: a top-level
package of that name would shadow Kaggle's own client library, decision D-023). The twelve notebooks in `notebooks/` call the same code, so everything below can be done
from a notebook or from a shell; each notebook shows its shell equivalent.

**Read this first.** Nothing in this repository has been run on a real Kaggle machine. The pause / seal / restore / resume cycle is tested end to end across two different
directories on a CPU; two-process training is tested with the CPU backend; NCCL, fp16 and T4 memory use are not tested (blocker B-002), and the CO3D adapter has never read
real data (B-003). A first real run is therefore also a test of the machinery: start with `00_environment_preflight` and a short, cheap stage before committing hours.

## What you have to attach (nothing is downloaded for you)

| Input | Used for | If it is missing |
|---|---|---|
| this repository, as a Kaggle dataset (the `RHAN_COMPLETE_V2.1` directory) | the code | the first cell stops and says so |
| your image dataset (CO3D-style layout) | stage S0 | preflight fails on `data.data_root` |
| the frozen DINOv2 ViT-B/14 weights file, plus its `sha256sum` | stage S0, pins the encoder | without a weights file S0 uses a randomly initialised stand-in encoder (features are for mechanics only, gate G1 stays BLOCKED, B-005); without the hash the weights are recorded but not checked |
| a secret named `HF_TOKEN` (optional) | uploading an export bundle to a *private* Hugging Face repository | nothing is uploaded; the notebook output is still saved |
| the previous session's notebook output (when continuing) | restoring the run | a first session, which is correct for a first session |

## One session

1. Open a notebook (`00_environment_preflight` first), set `PROFILE = "kaggle"` and the paths in the first cell, and run it. The first cell restores an earlier session's run if
   its output is attached, then prints the stage table.
2. Run the notebook's run cell. It runs the stage and every earlier stage that is not DONE; a DONE stage is skipped, a PAUSED one continues from its last checkpoint.
3. When the session budget (default 5 h, minus a 20-minute safety margin) is used up, the stage **pauses itself cleanly at a checkpoint** and the command exits with code **75**.
   That is not a failure.
4. Run the last cell (`nb.hand_over(ws)`). It writes the hand-over state, a file listing every file the run needs with its SHA-256. Nothing is copied.
5. Save the notebook (Save Version, Save & Run All) so that `/kaggle/working` becomes its output.

## The next session

Attach the saved notebook's **output** as an input to the notebook you continue in (keep the same `RUN_NAME`), and run the first cell again. It finds the state file under
`/kaggle/input`, **verifies** every file against it, copies the run into `/kaggle/working`, and the run cell continues where the last session stopped. If anything is missing or
altered the restore stops with the file names; it never starts over silently. (I have not verified the wording of Kaggle's menus for attaching a notebook's output; the
requirement is only that the saved output appears under `/kaggle/input`.)

The twelve notebooks are the stages of one run. If you use them as separate Kaggle notebooks, attach each notebook's output to the next so that the run travels with them.

## Exit codes (the same for every command)

| code | meaning |
|---|---|
| 0 | done |
| 1 | failed: the message and the stage's `log.jsonl` say why |
| 2 | blocked by design or invalid configuration: the message says which blocker or setting |
| 75 | paused cleanly at the session limit: hand over, then resume next session |
| 130 | interrupted |

## The four scripts

```bash
python kaggle/environment_check.py --expect-gpus 2 --hours 5            # before anything: GPUs, RAM, disk, inputs, previous state, budget
python kaggle/session_manager.py run --config configs/integrated/kaggle_t4x2.yaml \
       --run-dir /kaggle/working/rhan_runs/rhan-kaggle --base /kaggle/working --hours 5   # one session: run what remains, record it, seal at the end
python kaggle/session_manager.py next --run-dir /kaggle/working/rhan_runs/rhan-kaggle     # what the next session should do (start / resume / inspect / done)
python kaggle/checkpoint_manager.py find --input-root /kaggle/input                         # sealed runs attached as inputs
python kaggle/checkpoint_manager.py restore --source /kaggle/input/<output> --dest /kaggle/working
python kaggle/checkpoint_manager.py verify --base /kaggle/working --run-name <name>
python kaggle/artifact_storage.py --bundle <export bundle> --hf-repo owner/name --dry-run # what would be uploaded under the data-rights policy
```

`session_manager run` writes `sessions.jsonl` and `sessions.md` in the run directory (one record per session start and end, with the exit code and the reason it ended).
The equivalent orchestrator commands (`train`, `resume`, `status`, ...) are in `python -m rhan.orchestration.cli --help`.

## What the hand-over guarantees, and what it does not

- **Guaranteed (and tested):** a run paused inside a stage, sealed, restored into a different directory and resumed ends with exactly the stage manifests of the same run done
  in one go; a seal that does not fit under the output cap (default 18 GiB of Kaggle's roughly 20 GiB) writes nothing and says so; regenerable files (`export/`, caches, temporary files)
  are left out of the seal and, if needed to fit, removed before it.
- **Not guaranteed:** the state file proves what the files contain, not who made them (someone who can edit the files can edit the state file); Kaggle's per-session limit and
  weekly quota cannot be read from inside a notebook, so the budget is the number *you* set; a session killed hard (out of memory, a platform kill) leaves the last
  rolling checkpoint, not a clean pause, and loses the work since it.

## Troubleshooting

| Symptom | Likely cause and what to do |
|---|---|
| first cell: "Attach the RHAN_COMPLETE_V2.1 directory" | the code dataset is not attached; attach it, or `cd` into the repository |
| preflight FAIL on `data_root` | `DATA_ROOT` is still the placeholder or not an attached input |
| S0 fails with "weights sha256 mismatch" | the weights file is not the one whose hash you gave; the stage refuses it. Check the file and the hash |
| "no sealed earlier session ... attached states are for [...]" | a state is attached but for a different run directory: use the same `RUN_NAME` |
| restore stops with "incomplete" or a hash mismatch | the attached output is damaged or partial; nothing was copied; re-save the earlier notebook |
| `StorageCapExceeded` at hand-over | the run plus the cache is over the cap even after the regenerable files were removed; no state file was written. Free space (for example by exporting a bundle and dropping files you can recompute) and seal again |
| an error that the safety margin "leaves no working time" | the session budget is not longer than the 20-minute margin: set a longer `SESSION_HOURS` (only as long as your real limit allows) or a smaller `--safety-minutes` |
