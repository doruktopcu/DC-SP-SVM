"""Helpers of the Colab notebook (run_full_kernel_colab.ipynb): environment report, fold check, parallel jobs.

Every job is one call of fullk_worker.py in its own process (single-threaded, like the Mac run), so memory is returned after
each job. Jobs run in WORK (a copy of the bundle on the Colab disk); each finished result file is copied at once to OUT (the
results folder on Google Drive), and a job whose result is already in OUT is skipped, so a stopped run resumes where it left.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

METHODS = ("sp_main_balanced", "rbf_svm_balanced", "sp_main", "rbf_svm")  # longest first


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify(work):
    """Checksums of the bundle files against manifest.json."""
    work = Path(work)
    man = json.loads((work / "manifest.json").read_text())
    bad = [f for f, h in man["sha256"].items() if sha256(work / f) != h]
    print("bundle files:", len(man["sha256"]), "checked,", "all match" if not bad else f"MISMATCH: {bad}")
    return not bad


def ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError):
        return float("nan")


def env_report():
    import platform
    import scipy
    import sklearn
    r = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
         "cpus": os.cpu_count(), "ram_gb": round(ram_gb(), 1), "machine": platform.machine()}
    print(r)
    if sklearn.__version__ != "1.6.0":
        print("scikit-learn is not 1.6.0: the folds would differ from the Mac run. Run the install cell, then Runtime > Restart session, "
              "and run the notebook again from the top.")
    return r


def default_workers(cache_mb):
    """One job per CPU, but at most what the memory allows (about cache + 1.5 GB per job, 6 GB kept free)."""
    by_ram = int((ram_gb() - 6) // (cache_mb / 1000 + 1.5))
    return max(1, min(os.cpu_count() or 1, by_ram))


def check_folds(work):
    """Rebuild the outer folds with this scikit-learn from the gene codes and compare with the folds computed on the Mac."""
    from sklearn.model_selection import StratifiedGroupKFold
    d = np.load(Path(work) / "full_kernel_data.npz", allow_pickle=False)
    X, y, g = d["X"], d["y"], d["gene_code"]
    ok = True
    for rep in range(3):
        a = np.full(len(y), -1)
        for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, g)):
            a[te] = k
        same = bool((a == d[f"fold_r{rep}"]).all())
        ok &= same
        print(f"repeat {rep}: folds {'identical to the Mac' if same else 'DIFFERENT from the Mac'}")
    return ok


def job_list(methods=METHODS, reps=(0, 1, 2), folds=(0, 1, 2, 3, 4)):
    return [(m, r, f) for m in methods for r in reps for f in folds]


def _names(name):
    """A job's result files: one name, or a tuple whose last file marks the job as complete (it is copied last)."""
    return (name,) if isinstance(name, str) else tuple(name)


def _run_one(work, out, cmd, name, log_dir):
    t, work, names = time.time(), Path(work).resolve(), _names(name)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with open(log_dir / f"{Path(names[-1]).stem}.log", "w") as log:
        p = subprocess.run([sys.executable, str(Path(work) / "fullk_worker.py"), *map(str, cmd)], cwd=work, env=env,
                           stdout=log, stderr=subprocess.STDOUT)
    srcs = [Path(work) / "results" / n for n in names]
    rc = p.returncode if all(s.exists() for s in srcs) else (p.returncode or 1)
    if rc == 0:
        for s, n in zip(srcs, names):
            shutil.copy2(s, Path(out) / n)
    return names[-1], rc, time.time() - t


def run_jobs(work, out, cmds, n_workers):
    """cmds: list of (worker arguments, result file name or names). Skips jobs whose results are all in out already; prints one
    line per finished job."""
    out, log_dir = Path(out), Path(out) / "logs"
    out.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(exist_ok=True)
    todo = [(c, n) for c, n in cmds if not all((out / f).exists() for f in _names(n))]
    print(f"{len(cmds) - len(todo)} of {len(cmds)} jobs already done; running {len(todo)} with {n_workers} workers", flush=True)
    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(n_workers) as ex:
        futs = [ex.submit(_run_one, work, out, c, n, log_dir) for c, n in todo]
        for fu in as_completed(futs):
            name, rc, secs = fu.result()
            done += 1
            if rc != 0:
                failed.append(name)
            print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(todo)} {name}: {'ok' if rc == 0 else f'FAILED (see logs/{Path(name).stem}.log)'} "
                  f"in {secs / 60:.1f} min; {(time.time() - t0) / 3600:.2f} h so far", flush=True)
    print("finished;", "no failures" if not failed else f"failed: {failed}")
    return failed


def full_cmds(cache_mb, jobs=None):
    return [((("run", m, r, f, cache_mb)), f"fullk_{m}_r{r}_f{f}.csv") for m, r, f in (jobs or job_list())]


def check_cmds(cache_mb):
    return [(("check", m, cache_mb), f"check_{m}.csv") for m in ("sp_main_balanced", "rbf_svm_balanced")]


THR_METHODS = ("sp_main", "rbf_svm")  # Step 17: the unweighted kernel methods, longest first


def score_cmds(cache_mb, reps=(0, 1, 2), folds=(0, 1, 2, 3, 4)):
    return [(("scores", m, r, f, cache_mb), (f"scores_{m}_r{r}_f{f}.npz", f"thr_{m}_r{r}_f{f}.csv"))
            for m, r, f in job_list(THR_METHODS, reps, folds)]


def smoke_cmds(cache_mb):
    return [(("smoke", m, cache_mb), f"smoke_{m}.csv") for m in THR_METHODS]


def threshold_preview(out):
    """Balanced accuracy at the default threshold and at the two training-only thresholds (mean over the folds done so far).
    A preview only: the analysis is scripts/summarise_thresholds.py of the project."""
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score as bas
    from spsvm.thresholds import ba_max_threshold, predict_at, prior_threshold
    rows = []
    for p in sorted(Path(out).glob("scores_*_r[0-9]_f[0-9].npz")):
        d = np.load(p)
        if not (Path(out) / p.name.replace("scores_", "thr_").replace(".npz", ".csv")).exists():
            continue
        y, s = d["te_y"], d["te_score"]
        ts = {"default": 0.0, "prior": prior_threshold(d["tr_y"], d["tr_oof"]), "ba_max_train": ba_max_threshold(d["tr_y"], d["tr_oof"])}
        method = p.stem[len("scores_"):-len("_r0_f0")]
        rows.append({"method": method, **{k: bas(y, predict_at(s, t)) for k, t in ts.items()}})
    if not rows:
        print("no score files yet")
        return None
    s = pd.DataFrame(rows).groupby("method").agg(["mean", "size"])
    print(s.round(4).to_string())
    return s


def summary(out):
    import pandas as pd
    files = sorted(Path(out).glob("fullk_*_r[0-9]_f[0-9].csv"))
    if not files:
        print("no results yet")
        return None
    f = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    s = f.groupby("variant").agg(folds=("fold", "size"), balanced_accuracy=("balanced_accuracy", "mean"), sd=("balanced_accuracy", "std"),
                                  roc_auc=("roc_auc", "mean"), fit_min=("fit_s", lambda x: x.mean() / 60))
    print(s.round(4).to_string())
    return s
