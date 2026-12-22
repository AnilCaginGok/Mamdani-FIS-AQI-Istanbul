"""Keep the public entry points running through intermittent scikit-fuzzy faults.

scikit-fuzzy 0.5.0 evaluates rules through NetworkX. On this Windows Python 3.9
install that path can raise during graph composition or stop the interpreter.
The numerical pipeline is unchanged: a failed point is recomputed, and a stopped
process is started again until it finishes.
"""
import gc
import os
import subprocess
import sys
import threading
import traceback

_WORKER = threading.local()
_WORKER_FLAG = "FUZZY_AQ_WORKER"


def supervise(script_path, attempts=8):
    """Parent process: rerun the same script until it exits cleanly."""
    if os.environ.get(_WORKER_FLAG) == "1":
        return
    env = os.environ.copy()
    env[_WORKER_FLAG] = "1"
    last_code = 1
    for attempt in range(1, attempts + 1):
        completed = subprocess.run([sys.executable, "-u", script_path], env=env)
        last_code = completed.returncode
        if last_code == 0:
            raise SystemExit(0)
        print(
            f"Run stopped with code {last_code}; retrying ({attempt}/{attempts})...",
            flush=True,
        )
    raise SystemExit(last_code if last_code else 1)


def run_stable(main_fn, attempts=4):
    gc.disable()
    last_error = None
    for attempt in range(1, attempts + 1):
        status = {"code": 0, "error": None}

        def work():
            _WORKER.active = True
            try:
                main_fn()
            except SystemExit as exc:
                status["code"] = int(exc.code or 0)
            except BaseException as exc:
                status["error"] = exc
                traceback.print_exc()
                status["code"] = 1

        threading.stack_size(200 * 1024 * 1024)
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        if status["code"] == 0:
            return
        last_error = status["error"]
        if attempt < attempts:
            print(f"Retrying after an interrupted run ({attempt}/{attempts})...", flush=True)
    if last_error is not None:
        raise last_error
    raise SystemExit(1)


def ensure_stable(main_fn):
    """Return True when this call was handed off to the worker thread."""
    if getattr(_WORKER, "active", False):
        return False
    run_stable(main_fn)
    return True


def compute_with_retry(sim_factory, compute_fn, attempts=6):
    """Recompute one fuzzy inference after a recoverable scikit-fuzzy fault."""
    last_error = None
    sim = sim_factory()
    for _ in range(attempts):
        try:
            return compute_fn(sim)
        except Exception as exc:
            last_error = exc
            sim = sim_factory()
    raise last_error
