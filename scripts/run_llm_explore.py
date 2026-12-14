"""OPTIONAL, EXPLORATORY, NOT PART OF THE METHOD: a local language model as a zero-shot variant classifier.

python scripts/run_llm_explore.py --dry-run
python scripts/run_llm_explore.py --api ollama --model qwen3.5:9b                          (Ollama native API, thinking off; used for the report)
python scripts/run_llm_explore.py --endpoint http://localhost:1234/v1 --model <name>       (any OpenAI-compatible server, e.g. LM Studio)
python scripts/run_llm_explore.py --api ollama --model qwen3.5:9b --smoke 3                (3 prompts per setting, printed, nothing written)

200 held-out variants (100 per class, seed 0) from the test part of repeat 0, fold 0 of the main subsample (clean_10k_seed0, the same
gene-disjoint fold as the final benchmark). Two prompt settings:
  identity  gene symbol and protein change only. Measures what the model may have memorised; ClinVar is likely in its training text,
            so this setting is circular by design and is NOT a fair test.
  evidence  the 29 annotation values only (named, rounded, "missing" where absent), no gene or variant identifier.
The answer is parsed for the first of "pathogenic" / "benign"; anything else counts as unparsed (and as wrong in the balanced
accuracy). For comparison, the main SP-SVM is fitted on the fold's training part and scored on the same 200 variants.
Only the Python standard library talks to the endpoint (OpenAI-compatible /chat/completions, or Ollama's native /api/chat with
"think": false, so that reasoning models answer directly); temperature 0. No model is trained, nothing leaves the machine. With
--api ollama the model's digest is read from /api/tags and written to the summary. Writes results/llm_explore_<model>.csv (per variant) and appends a row to results/llm_explore_summary.csv.
--dry-run writes the SP-SVM reference and two example prompts (results/llm_explore_prompts_example.txt) without calling a model.
"""
import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from spsvm.estimator import SequentialProjectionSVM  # noqa: E402
from spsvm.feature_groups import GROUPS  # noqa: E402
from run_baselines_prelim import run_info  # noqa: E402
from run_final import MAIN_G, load  # noqa: E402

RES = ROOT / "results"
COLS = GROUPS["conservation"] + GROUPS["allele_frequency"] + GROUPS["protein_predictors"]
SYSTEM = "You are a clinical genetics assistant. Answer with exactly one word: pathogenic or benign."


def prompt_identity(r):
    return (f"Human missense variant: gene {r['base__hugo']}, protein change {r['base__achange']}.\n"
            "Is this variant pathogenic or benign? Answer with one word: pathogenic or benign.")


def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "missing"
    return f"{v:.4g}"


def prompt_evidence(r):
    lines = [f"- {c}: {fmt(r[c])}" for c in COLS]
    return ("Annotation values of a human missense variant (gene and variant identity withheld). Conservation scores (GERP, PhastCons, PhyloP, "
            "SiPhy; higher = more conserved), population allele frequencies (missing = not observed in that database), and protein-level "
            "predictor scores (SIFT: lower = more damaging; PROVEAN: more negative = more damaging; AlphaMissense, ESM1b, EVE, PrimateAI, "
            "MutationAssessor, LRT as published).\n" + "\n".join(lines) +
            "\nIs this variant pathogenic or benign? Answer with one word: pathogenic or benign.")


MAX_TOKENS = 16


def post(url, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def ask(endpoint, model, prompt, api="openai", timeout=300):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    if api == "ollama":
        out = post(endpoint + "/api/chat", {"model": model, "messages": messages, "stream": False, "think": False,
                                            "options": {"temperature": 0, "num_predict": MAX_TOKENS, "seed": 0}}, timeout)
        return out["message"]["content"]
    out = post(endpoint + "/chat/completions", {"model": model, "temperature": 0, "max_tokens": MAX_TOKENS, "messages": messages}, timeout)
    return out["choices"][0]["message"]["content"]


def ollama_digest(endpoint, model):
    try:
        with urllib.request.urlopen(endpoint + "/api/tags", timeout=10) as resp:
            tags = json.loads(resp.read())["models"]
        return next((m["digest"] for m in tags if m["name"] == model or m["model"] == model), "")
    except Exception:
        return ""


def parse(ans):
    a = ans.lower()
    i, j = a.find("pathogenic"), a.find("benign")
    if i < 0 and j < 0:
        return -1
    if j < 0 or (0 <= i < j):
        return 1
    return 0


def sample():
    df, X, y, genes = load("10k_seed0")
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, genes))
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(te[y[te] == c], 100, replace=False) for c in (0, 1)])
    return df, X, y, genes, tr, pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", choices=["openai", "ollama"], default="openai")
    ap.add_argument("--endpoint", help="default: http://localhost:11434 (ollama) or http://localhost:11434/v1 (openai)")
    ap.add_argument("--model")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="ask this many prompts per setting, print the answers, write nothing")
    a = ap.parse_args()
    a.endpoint = (a.endpoint or ("http://localhost:11434" if a.api == "ollama" else "http://localhost:11434/v1")).rstrip("/")
    df, X, y, genes, tr, pick = sample()
    ref = RES / "llm_explore_spsvm_reference.csv"
    if not ref.exists():
        m = SequentialProjectionSVM(MAIN_G, final="logreg", random_state=0).fit(X[tr], y[tr], groups=genes[tr])
        pd.DataFrame({"row": pick, "y": y[pick], "spsvm_pred": m.predict(X[pick])}).to_csv(ref, index=False)
    r = pd.read_csv(ref)
    ba_sp = balanced_accuracy_score(r.y, r.spsvm_pred)
    print(f"SP-SVM main on the same 200 variants: balanced accuracy {ba_sp:.4f}")
    if a.dry_run:
        ex = df.iloc[pick[[0, -1]]]
        txt = "\n\n".join(f"== {s} (label {int(row.label)})\nSYSTEM: {SYSTEM}\nUSER: {f(row)}" for _, row in ex.iterrows()
                          for s, f in (("identity", prompt_identity), ("evidence", prompt_evidence)))
        (RES / "llm_explore_prompts_example.txt").write_text(txt + "\n")
        print("dry run: wrote results/llm_explore_prompts_example.txt")
        return
    if not a.model:
        sys.exit("--model is required unless --dry-run")
    if a.smoke:
        sel = np.concatenate([pick[:a.smoke], pick[-a.smoke:]])  # both classes
        for setting, f in (("identity", prompt_identity), ("evidence", prompt_evidence)):
            for i in sel:
                t = time.perf_counter()
                ans = ask(a.endpoint, a.model, f(df.iloc[i]), a.api)
                print(f"{setting:8s} label {int(y[i])} -> {ans.strip()[:60]!r} parsed {parse(ans)} ({time.perf_counter() - t:.1f} s)", flush=True)
        return
    rows = []
    for setting, f in (("identity", prompt_identity), ("evidence", prompt_evidence)):
        for k, i in enumerate(pick):
            t = time.perf_counter()
            try:
                ans = ask(a.endpoint, a.model, f(df.iloc[i]), a.api)
            except Exception as e:  # keep going; an error counts as unparsed
                ans = f"ERROR {e}"
            rows.append({"setting": setting, "row": int(i), "y": int(y[i]), "answer": ans.strip()[:60], "pred": parse(ans), "seconds": time.perf_counter() - t})
            if k % 25 == 0:
                print(setting, k, rows[-1]["answer"], flush=True)
    out = pd.DataFrame(rows)
    tag = a.model.replace("/", "_").replace(":", "_")
    out.to_csv(RES / f"llm_explore_{tag}.csv", index=False)
    summ = []
    digest = ollama_digest(a.endpoint, a.model) if a.api == "ollama" else ""
    for s, g in out.groupby("setting"):
        pred = np.where(g.pred < 0, 1 - g.y, g.pred)  # unparsed counts as wrong
        summ.append({"model": a.model, "model_digest": digest, "api": a.api, "endpoint": a.endpoint, "think": False if a.api == "ollama" else "",
                     "max_tokens": MAX_TOKENS, "setting": s, "n": len(g), "unparsed": int((g.pred < 0).sum()),
                     "said_pathogenic": int((g.pred == 1).sum()), "sensitivity": float((pred[g.y == 1] == 1).mean()),
                     "specificity": float((pred[g.y == 0] == 0).mean()), "balanced_accuracy": balanced_accuracy_score(g.y, pred),
                     "spsvm_same_variants": ba_sp, "seconds_per_prompt": float(g.seconds.median()),
                     "date": time.strftime("%Y-%m-%d %H:%M"), **run_info()})
    p = RES / "llm_explore_summary.csv"
    new = pd.DataFrame(summ)
    (pd.concat([pd.read_csv(p), new]) if p.exists() else new).to_csv(p, index=False)
    print(pd.DataFrame(summ)[["setting", "n", "unparsed", "balanced_accuracy", "spsvm_same_variants"]].to_string(index=False))


if __name__ == "__main__":
    main()
