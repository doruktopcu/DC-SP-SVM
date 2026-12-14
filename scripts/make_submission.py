"""Collect the course deliverables of one tagged version into a single folder (and a zip of it).

  python scripts/make_submission.py [out_dir] [--tag TAG]

Default out_dir: ../DC-SP-SVM_final_submission (next to the repository). Default tag: the newest tag of the repository.
Everything is taken from the git tag, not from the working tree, so the folder matches the tagged commit exactly:

  1_proposal/             the submitted proposal (PDF)
  2_progress/             the progress presentation of 19 Nov (6-slide deck as presented) and the submitted
                          progress report (version 5)
  3_final_report/         the final report (PDF) and its LaTeX source as a self-contained zip (figures included;
                          compiles with tectonic or pdflatex + bibtex)
  4_final_presentation/   the final deck and its speaker notes
  5_code/                 `git archive` of the tag: code, tests, results, figures, docs (no data)
  README.md, SHA256SUMS

The data files are not included (see data/README.md and results/data_manifest.csv).
"""
import argparse
import hashlib
import io
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "DC-SP-SVM"
FILES = {
    "1_proposal": [("docs/proposal_submitted/{pdf}", None)],
    "2_progress": [("docs/progress_report/SPSVM_progress_report_v5.pdf", "SPSVM_progress_report.pdf"),
                   ("docs/progress_presentation/SPSVM_progress_presentation_19Nov.pptx", None)],  # the deck presented on 19 Nov
    "3_final_report": [("docs/final_report/final_report.pdf", "SPSVM_final_report.pdf")],
    "4_final_presentation": [("docs/SPSVM_final_presentation.pptx", None),
                             ("docs/final_presentation_notes.md", "SPSVM_final_presentation_notes.md")],
}


def git(*args, binary=False):
    out = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout
    return out if binary else out.decode()


def show(tag, path):
    return git("show", f"{tag}:{path}", binary=True)


def report_source_zip(tag):
    """Final report source at the tag, with every included figure next to the .tex (graphicspath has ./)."""
    base = "docs/final_report/"
    names = [n for n in git("ls-tree", "-r", "--name-only", tag, base).split() if not n.endswith(".pdf")]
    tex = "".join(show(tag, n).decode() for n in names if n.endswith(".tex"))
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.writestr("final_report/" + n[len(base):], show(tag, n))
        for f in figs:
            src = f"figures/{f}" if Path(f).suffix else f"figures/{f}.png"
            z.writestr(f"final_report/{Path(src).name}", show(tag, src))
    return buf.getvalue(), figs


def newest_tag():
    tags = git("tag", "--sort=-creatordate").split()
    if not tags:
        raise SystemExit("the repository has no tag: tag the version to submit, or pass --tag")
    return tags[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(ROOT.parent / f"{NAME}_final_submission"))
    ap.add_argument("--tag", default=None, help="git tag (or commit) to build from; default: the newest tag")
    a = ap.parse_args()
    a.tag = a.tag or newest_tag()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    commit = git("rev-list", "-n", "1", a.tag).strip()
    pdf = [n for n in git("ls-tree", "--name-only", a.tag, "docs/proposal_submitted/").split() if n.endswith(".pdf")]
    assert len(pdf) == 1, pdf
    for folder, items in FILES.items():
        (out / folder).mkdir(parents=True)
        for src, name in items:
            src = src.format(pdf=Path(pdf[0]).name)
            (out / folder / (name or Path(src).name)).write_bytes(show(a.tag, src))
    data, figs = report_source_zip(a.tag)
    (out / "3_final_report" / "SPSVM_final_report_source.zip").write_bytes(data)
    (out / "5_code").mkdir()
    git("archive", "--format=zip", f"--prefix={NAME}-{a.tag}/", "-o", str(out / "5_code" / f"{NAME}-{a.tag}.zip"), a.tag)

    files = sorted(p for p in out.rglob("*") if p.is_file())
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}" for p in files]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    listing = "\n".join(f"| `{p.relative_to(out)}` | {p.stat().st_size / 1e6:.2f} MB |" for p in files)
    (out / "README.md").write_text(
        f"# SP-SVM for ClinVar missense variants: course deliverables\n\n"
        f"CMP730 Pattern Classification, Hacettepe University, Fall 2026. Doruk Topcu.\n\n"
        f"Built by `scripts/make_submission.py` from git tag `{a.tag}` (commit `{commit[:7]}`) of the project repository (github.com/doruktopcu/{NAME}).\n"
        f"The code archive in `5_code/` holds the code, tests, results files, figures and document sources of that commit;\n"
        f"its `README.md` explains how to reproduce every number. The data files are not included "
        f"(see `data/README.md` and `results/data_manifest.csv` inside the archive).\n\n"
        f"The final report's LaTeX source zip compiles on its own (tectonic, or pdflatex + bibtex; {len(figs)} figures included).\n\n"
        f"| File | Size |\n|---|---|\n{listing}\n\nChecksums: `SHA256SUMS` (`shasum -a 256 -c SHA256SUMS`).\n")
    zip_path = shutil.make_archive(str(out), "zip", out.parent, out.name)
    print(f"wrote {out} ({len(files)} files) and {zip_path}")


if __name__ == "__main__":
    main()
