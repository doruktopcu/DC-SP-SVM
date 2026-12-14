"""Build the Colab bundles for the full-data kernel runs.
  python scripts/make_colab_bundle.py              Step 16 -> colab/spsvm_full_kernel/ (described below)
  python scripts/make_colab_bundle.py thresholds   Step 17 -> colab/spsvm_thresholds/: the 30 unweighted kernel jobs again
        (sp_main, rbf_svm; same seeds, so the same fits as Step 16), now saving the score of every test variant and
        out-of-fold scores of the training variants (fullk_worker.py scores), for training-only decision thresholds
        (src/spsvm/thresholds.py, scripts/summarise_thresholds.py). Same data file and code as Step 16, plus
        spsvm/thresholds.py, expected_step16.json (the Step 16 metrics of every fold, to check the refit) and
        expected_smoke.json (the scores path on 10,000 variants, run on this Mac while building).

RBF-SVM and SP-SVM on all 199,011 clean variants are 60 jobs (4 methods x 3 repeats x 5 folds) of about 27 core-hours in all,
and the laptop ran out of free memory with six in parallel. The bundle runs the same jobs on a Colab runtime with more memory.
Writes colab/spsvm_full_kernel/ (git-ignored: it holds data):
  full_kernel_data.npz         X (199,011 x 29: the audited features after the project's transforms, NaN = missing, the exact
                               matrix of scripts/run_final.py load("v2")), y (1 = pathogenic or likely pathogenic), gene_code
                               (integer code of base__hugo in sorted order), fold_r0..fold_r2 (outer test fold of every variant:
                               gene-disjoint StratifiedGroupKFold(5, shuffle, random_state=repeat), as in run_final.py), feature names
  spsvm/                       the estimator (copy of src/spsvm: __init__, estimator, auto_groups)
  fullk_worker.py, colab_runner.py   copies of scripts/colab/
  run_full_kernel_colab.ipynb  the notebook
  expected_check.json          the 10,000-variant check on the Mac (results/fullk_timing_<method>_n10000.csv)
  manifest.json                source commit, versions, sha256 of the data and code files
  README.md                    how to run it
Before writing, it checks that the folds built from the gene codes equal the folds built from the gene symbols.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "colab"))
from colab_runner import sha256  # noqa: E402
from run_baselines_prelim import run_info  # noqa: E402
from run_final import folds, load  # noqa: E402
from run_spsvm_variants import CAP  # noqa: E402
from spsvm.feature_groups import GROUPS  # noqa: E402

OUT = ROOT / "colab" / "spsvm_full_kernel"
OUT_THR = ROOT / "colab" / "spsvm_thresholds"
METHODS = ("sp_main_balanced", "rbf_svm_balanced")
THR_METHODS = ("sp_main", "rbf_svm")


def cell(i, kind, text):
    src = text.strip("\n").splitlines(keepends=True)
    c = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


NOTEBOOK = [
    ("markdown", """
# RBF-SVM and SP-SVM on all 199,011 ClinVar variants (Colab run)

CMP730 project, Step 16. This notebook runs the 60 jobs that were too slow and too memory-hungry for the laptop:
4 methods (SP-SVM and RBF-SVM, each with balanced class weights and without) × 3 repeats × 5 gene-disjoint folds,
on all 199,011 clean variants (about 160,000 training variants per fold). The folds are the same as those of the linear models
in the report (`results/final_v2_full_r*.csv`).

**How to run**
1. Upload the whole folder `spsvm_full_kernel` to Google Drive (for example to `My Drive/spsvm_full_kernel`), open this notebook from there.
2. *Runtime → Change runtime type*: a CPU runtime with high RAM is enough (no GPU is used; more CPUs = faster).
3. Set `DRIVE_DIR` below if you put the folder elsewhere, then *Runtime → Run all*.
4. Keep the tab open. Each finished job is saved at once to `results/` in the Drive folder; if the session stops, reconnect and
   *Run all* again: finished jobs are skipped.
5. At the end, send back `fullk_results.zip` (or the `results` folder) from the Drive folder.
"""),
    ("code", """
DRIVE_DIR = "/content/drive/MyDrive/spsvm_full_kernel"  # where the uploaded folder is
CACHE_MB = 2000   # libsvm kernel cache per job, in MB (speed only: the results do not depend on it)
N_WORKERS = None  # None = one job per CPU, as far as the RAM allows
"""),
    ("markdown", """
## 1. Install the scikit-learn version of the project
The fold assignment of `StratifiedGroupKFold` changes between scikit-learn versions, so the run uses the project's 1.6.0.
If the check below says it is not 1.6.0, use *Runtime → Restart session* and run all cells again.
"""),
    ("code", """
!pip -q install scikit-learn==1.6.0
"""),
    ("markdown", "## 2. Copy the bundle to the Colab disk and check it"),
    ("code", """
import shutil, sys
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive")
SRC, WORK = Path(DRIVE_DIR), Path("/content/spsvm_work")
OUT = SRC / "results"
if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("results", "*.zip", "*.ipynb"))
(WORK / "results").mkdir(exist_ok=True)
sys.path.insert(0, str(WORK))
import colab_runner as cr

assert cr.verify(WORK), "bundle files differ from the manifest: upload the folder again"
env = cr.env_report()
assert env["sklearn"] == "1.6.0", "restart the session (Runtime > Restart session) and run all cells again"
n_workers = N_WORKERS or cr.default_workers(CACHE_MB)
print("parallel jobs:", n_workers)
"""),
    ("markdown", """
## 3. Check that this machine reproduces the Mac
(a) the outer folds rebuilt here must equal the folds computed on the Mac; (b) a small fit (10,000 training variants) is compared
with the same fit on the Mac. A tiny difference in (b) can come from a different CPU type and does not stop the run;
a difference in (a) does: then stop and report it.
"""),
    ("code", """
assert cr.check_folds(WORK), "outer folds differ from the Mac: stop here and report it"
cr.run_jobs(WORK, OUT, cr.check_cmds(CACHE_MB), n_workers=2)
import pandas as pd
chk = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("check_*.csv"))])
print(chk[["variant", "n_sv", "same_n_sv_as_mac", "balanced_accuracy", "ba_diff_to_mac", "auc_diff_to_mac", "fit_s"]].to_string(index=False))
# rough duration: fit time grows about with n^2 (16x the variants -> about 200x the time), plus prediction
t = chk.set_index("variant").fit_s
est_h = (15 * (t["sp_main_balanced"] + t["rbf_svm_balanced"]) * 2 * 230) / n_workers / 3600
print(f"estimated duration of the full run with {n_workers} parallel jobs: about {est_h:.1f} h")
"""),
    ("markdown", """
## 4. The full run (60 jobs, longest first; resumable)
One line per finished job. Results go straight to `results/` in the Drive folder, logs to `results/logs/`.
"""),
    ("code", """
failed = cr.run_jobs(WORK, OUT, cr.full_cmds(CACHE_MB), n_workers=n_workers)
"""),
    ("markdown", "## 5. Summary and the file to send back"),
    ("code", """
cr.summary(OUT)
shutil.make_archive(str(SRC / "fullk_results"), "zip", OUT)
print("send back:", SRC / "fullk_results.zip")
"""),
]


README = """# Colab bundle: RBF-SVM and SP-SVM on all 199,011 clean variants (Step 16)

1. Upload this whole folder to Google Drive (drive.google.com, New > Folder upload), e.g. to `My Drive/spsvm_full_kernel`.
2. Open `run_full_kernel_colab.ipynb` from Drive with Google Colaboratory.
3. Runtime > Change runtime type: CPU with high RAM. Then Runtime > Run all.
4. Keep the tab open. If the session stops, reconnect and Run all again; finished jobs are skipped.
5. Send back `fullk_results.zip` (made in the Drive folder at the end), or the `results/` folder.

Contents: `full_kernel_data.npz` (feature matrix, labels, gene codes, fold assignments), `spsvm/` (estimator), `fullk_worker.py`
(one job), `colab_runner.py` (checks and parallel jobs), `expected_check.json` (the Mac results of the 10,000-variant check),
`manifest.json` (checksums). Built by `scripts/make_colab_bundle.py` of the project.
"""


NOTEBOOK_THR = [
    ("markdown", """
# Decision thresholds of RBF-SVM and SP-SVM on all 199,011 ClinVar variants (Colab run)

CMP730 project, Step 17. Without class weights the RBF-SVM was 0.14 points above SP-SVM in balanced accuracy at the default
threshold, while SP-SVM ranks better (ROC-AUC). This run fits the same 30 unweighted models again (SP-SVM and RBF-SVM,
3 repeats × 5 gene-disjoint folds, the same seeds as Step 16) and this time saves the score of every test variant and
out-of-fold scores of the training variants, so that a decision threshold can be chosen from the training fold alone.
For the RBF-SVM the out-of-fold scores need 5 extra fits per fold (gene-grouped cross-validation inside the training fold).

**How to run**
1. Upload the whole folder `spsvm_thresholds` to Google Drive (for example to `My Drive/spsvm_thresholds`), open this notebook from there.
2. *Runtime → Change runtime type*: a CPU runtime with high RAM (no GPU is used; more CPUs = faster).
3. Set `DRIVE_DIR` below if you put the folder elsewhere, then *Runtime → Run all*.
4. Each finished job is saved at once to `results/` in the Drive folder; if the session stops, reconnect and *Run all*
   again: finished jobs are skipped. The runtime keeps working if the tab is closed, as long as the session is not ended.
5. At the end, send back `thr_results.zip` (or the `results` folder) from the Drive folder.
"""),
    ("code", """
DRIVE_DIR = "/content/drive/MyDrive/spsvm_thresholds"  # where the uploaded folder is
CACHE_MB = 2000      # libsvm kernel cache per job, in MB (speed only: the results do not depend on it)
N_WORKERS = None     # None = one job per CPU, as far as the RAM allows
REPEATS = (0, 1, 2)  # all 15 folds; (0,) runs repeat 0 only (5 folds, about 40% of the time)
"""),
    ("markdown", """
## 1. Install the scikit-learn version of the project
The fold assignment of `StratifiedGroupKFold` changes between scikit-learn versions, so the run uses the project's 1.6.0.
If the check below says it is not 1.6.0, use *Runtime → Restart session* and run all cells again.
"""),
    ("code", """
!pip -q install scikit-learn==1.6.0
"""),
    ("markdown", "## 2. Copy the bundle to the Colab disk and check it"),
    NOTEBOOK[5],
    ("markdown", """
## 3. Check that this machine reproduces the Mac
(a) the outer folds rebuilt here must equal the folds computed on the Mac; (b) the new scores path on 10,000 training variants
is compared with the same run on the Mac. A tiny difference in (b) can come from a different CPU type (Step 16 had one
support vector of difference for SP-SVM) and does not stop the run; a difference in (a) does: then stop and report it.
"""),
    ("code", """
assert cr.check_folds(WORK), "outer folds differ from the Mac: stop here and report it"
cr.run_jobs(WORK, OUT, cr.smoke_cmds(CACHE_MB), n_workers=2)
import math
import pandas as pd
chk = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("smoke_*.csv"))])
print(chk[["variant", "n_sv", "same_n_sv_as_mac", "balanced_accuracy", "ba_diff_to_mac", "auc_diff_to_mac", "oof_mean_diff_to_mac",
           "fit_s", "oof_fit_s"]].to_string(index=False))
# rough duration from Step 16 on this runtime type (8 jobs in parallel): SP-SVM about 2 h per fold, RBF-SVM about 0.6 h
# per fold with its 5 extra fits
n_folds = 5 * len(REPEATS)
est_h = max(n_folds * (2.0 + 0.6) / n_workers, 2.0 * math.ceil(n_folds / n_workers))
print(f"{2 * n_folds} jobs; estimated duration with {n_workers} parallel jobs: about {est_h:.1f} h")
"""),
    ("markdown", """
## 4. The full run (SP-SVM jobs first; resumable)
One line per finished job. Each job writes `scores_<method>_r<repeat>_f<fold>.npz` (the scores) and then
`thr_<method>_r<repeat>_f<fold>.csv` (metrics, and whether the fit equals the Step 16 fit) to `results/` in the Drive folder;
logs go to `results/logs/`. A job may say "DIFFERENT from Step 16" when the runtime has another CPU type than in Step 16:
the Mac run of one RBF-SVM fold had 18,522 support vectors against 18,519 on Colab, with the same balanced accuracy and ROC-AUC
1e-6 apart. That is not a problem; the summary uses the new scores throughout.
"""),
    ("code", """
failed = cr.run_jobs(WORK, OUT, cr.score_cmds(CACHE_MB, reps=REPEATS), n_workers=n_workers)
"""),
    ("markdown", "## 5. Preview and the file to send back"),
    ("code", """
thr = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("thr_*_r[0-9]_f[0-9].csv"))])
print("same fit as Step 16:", int(thr.same_n_sv_as_step16.sum()), "of", len(thr), "folds; largest BA difference",
      f"{thr.ba_diff_to_step16.abs().max():.2e}")
cr.threshold_preview(OUT)
shutil.make_archive(str(SRC / "thr_results"), "zip", OUT)
print("send back:", SRC / "thr_results.zip")
"""),
]


README_THR = """# Colab bundle: decision thresholds of RBF-SVM and SP-SVM on all 199,011 clean variants (Step 17)

1. Upload this whole folder to Google Drive (drive.google.com, New > Folder upload), e.g. to `My Drive/spsvm_thresholds`.
2. Open `run_thresholds_colab.ipynb` from Drive with Google Colaboratory.
3. Runtime > Change runtime type: CPU with high RAM. Then Runtime > Run all.
4. If the session stops, reconnect and Run all again; finished jobs are skipped.
5. Send back `thr_results.zip` (made in the Drive folder at the end), or the `results/` folder.

30 jobs (SP-SVM and RBF-SVM without class weights, 3 repeats x 5 folds), about 5 hours with 8 CPUs. Contents as in the
Step 16 bundle (`full_kernel_data.npz`, `spsvm/`, `fullk_worker.py`, `colab_runner.py`, `manifest.json`) plus
`spsvm/thresholds.py`, `expected_step16.json` (the Step 16 metrics of every fold) and `expected_smoke.json` (the 10,000-variant
check on the Mac). Built by `scripts/make_colab_bundle.py thresholds` of the project.
"""


def write_data(out):
    """The data file (shared by both bundles); returns (names of the genes, y, feature names)."""
    df, X, y, genes = load("v2")
    if pd.isna(genes).any():
        raise SystemExit("missing gene symbols")
    names, code = np.unique(genes.astype(str), return_inverse=True)
    fold = {}
    for rep in range(3):
        a = np.full(len(y), -1, dtype=np.int8)
        for k, (tr, te) in folds(X, y, genes, rep):
            a[te] = k
        b = np.full(len(y), -1, dtype=np.int8)
        for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, code)):
            b[te] = k
        if (a < 0).any() or not (a == b).all():
            raise SystemExit(f"repeat {rep}: folds from gene codes differ from folds from gene symbols")
        fold[rep] = a
        print("repeat", rep, "folds: test sizes", np.bincount(a).tolist(), "(codes = symbols)")
    feats = np.array([c for g in CAP for c in GROUPS[g]])
    assert X.shape == (199_011, 29) and len(feats) == 29

    if out.exists():
        shutil.rmtree(out)
    (out / "spsvm").mkdir(parents=True)
    np.savez_compressed(out / "full_kernel_data.npz", X=X, y=y.astype(np.int8), gene_code=code.astype(np.int32),
                        fold_r0=fold[0], fold_r1=fold[1], fold_r2=fold[2], feature_names=feats)
    for f in ("__init__.py", "estimator.py", "auto_groups.py", "thresholds.py"):
        shutil.copy2(ROOT / "src" / "spsvm" / f, out / "spsvm" / f)
    for f in ("fullk_worker.py", "colab_runner.py"):
        shutil.copy2(ROOT / "scripts" / "colab" / f, out / f)
    return names, y, feats


def write_notebook(out, cells, name):
    nb = {"cells": [cell(i, k, t) for i, (k, t) in enumerate(cells)], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
          "language_info": {"name": "python"}, "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
    (out / name).write_text(json.dumps(nb, indent=1))


def write_manifest(out, files, names, y, feats):
    info = run_info()
    man = {"source_commit": info["git_commit"], "built_with": info, "n_variants": int(len(y)), "n_pathogenic": int(y.sum()),
           "n_genes": int(len(names)), "features": feats.tolist(), "sha256": {f: sha256(out / f) for f in files}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"bundle: {out} ({size:.1f} MB), {len(y)} variants, {int(y.sum())} pathogenic, {len(names)} genes")


CODE_FILES = ["full_kernel_data.npz", "spsvm/__init__.py", "spsvm/estimator.py", "spsvm/auto_groups.py", "spsvm/thresholds.py",
              "fullk_worker.py", "colab_runner.py"]


def main_thresholds():
    names, y, feats = write_data(OUT_THR)
    exp = {}
    for m in THR_METHODS:
        for p in sorted((ROOT / "results").glob(f"fullk_{m}_r[0-9]_f[0-9].csv")):
            r = pd.read_csv(p).iloc[0]
            exp[f"{m}_r{int(r['repeat'])}_f{int(r['fold'])}"] ={"n_sv": int(r.n_sv), "balanced_accuracy": float(r.balanced_accuracy),
                                                           "roc_auc": float(r.roc_auc), "fit_s": float(r.fit_s)}
    if len(exp) != 30:
        raise SystemExit(f"expected the 30 unweighted Step 16 results, found {len(exp)}")
    (OUT_THR / "expected_step16.json").write_text(json.dumps(exp, indent=1))
    # the scores path on 10,000 variants, run here (Python 3.12 / scikit-learn 1.6.0, the project's environment); the worker
    # reads the source commit from the manifest, so a provisional one is written first
    write_manifest(OUT_THR, CODE_FILES, names, y, feats)
    smoke = {}
    for m in THR_METHODS:
        subprocess.run([sys.executable, "-I", str(OUT_THR / "fullk_worker.py"), "smoke", m, "800"], cwd=OUT_THR, check=True)
        r = pd.read_csv(OUT_THR / "results" / f"smoke_{m}.csv").iloc[0]
        smoke[m] = {"n_sv": int(r.n_sv), "balanced_accuracy": float(r.balanced_accuracy), "roc_auc": float(r.roc_auc),
                    "oof_mean": float(r.oof_mean), "oof_roc_auc": float(r.oof_roc_auc), "fit_s_mac": float(r.fit_s), "oof_fit_s_mac": float(r.oof_fit_s)}
    shutil.rmtree(OUT_THR / "results")
    shutil.rmtree(OUT_THR / "spsvm" / "__pycache__", ignore_errors=True)
    (OUT_THR / "expected_smoke.json").write_text(json.dumps(smoke, indent=1))
    write_notebook(OUT_THR, NOTEBOOK_THR, "run_thresholds_colab.ipynb")
    (OUT_THR / "README.md").write_text(README_THR)
    write_manifest(OUT_THR, CODE_FILES + ["expected_step16.json", "expected_smoke.json"], names, y, feats)


def main():
    names, y, feats = write_data(OUT)
    exp = {}
    for m in METHODS:
        r = pd.read_csv(ROOT / "results" / f"fullk_timing_{m}_n10000.csv").iloc[0]
        exp[m] = {"n_sv": int(r.n_sv), "balanced_accuracy": float(r.balanced_accuracy), "roc_auc": float(r.roc_auc), "fit_s_mac": float(r.fit_s)}
    (OUT / "expected_check.json").write_text(json.dumps(exp, indent=1))
    write_notebook(OUT, NOTEBOOK, "run_full_kernel_colab.ipynb")
    (OUT / "README.md").write_text(README)
    write_manifest(OUT, CODE_FILES + ["expected_check.json"], names, y, feats)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "thresholds":
        main_thresholds()
    else:
        main()
