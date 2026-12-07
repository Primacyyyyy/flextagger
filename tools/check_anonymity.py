from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# EDIT THIS BLOCK for your own author list before running.
# Keep it out of the shipped ZIP: this file is excluded by make_supplement_zip.sh.
# --------------------------------------------------------------------------
AUTHOR_TERMS: list[str] = [
    # e.g. "zhang", "wei", "your-github-handle", "your.email@example.edu"
]

AFFILIATION_TERMS: list[str] = [
    # e.g. "wuhan", "whut", "wut.edu", "university"  -- add your own
]

HOSTNAME_TERMS: list[str] = [
    # e.g. "my-lab-server", "gpu-node-01"
]
# --------------------------------------------------------------------------

# (name, severity, compiled pattern, human-readable hint)

# Third-party dependency URLs are NOT a de-anonymisation vector: they identify the
# library's author, not the paper's. AAAI's "no web pointers" rule targets links to
# YOUR code or supplementary material, not `pip install` lines for public packages.
# Add any further third-party install URLs here.
ALLOWED_URLS = (
    "github.com/salu133445/muspy",   # MusPy expressive fork -- required dependency
)

RULES: list[tuple[str, str, re.Pattern[str], str]] = [
    (
        "absolute-home-path",
        "FAIL",
        re.compile(r"(?:/home/|/Users/|C:\\Users\\|/root/)[A-Za-z0-9._-]+"),
        "Absolute home directory reveals the username. Use a relative path or a "
        "config/env var (e.g. $FLEXTAGGER_DATA).",
    ),
    (
        "code-host-url",
        "FAIL",
        re.compile(r"https?://(?:www\.)?(?:github|gitlab|gitee|bitbucket)\.com/[^\s\"'`)]+"),
        "Repository URLs identify the authors. AAAI also forbids web pointers to "
        "supplementary material.",
    ),
    (
        "email",
        "FAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(?:com|cn|edu|org|net|io|ac\.\w+)\b"),
        "Email address.",
    ),
    (
        "wandb-entity",
        "FAIL",
        re.compile(r"(?:wandb|WANDB)[._-]?(?:entity|ENTITY|project|PROJECT)\s*[=:]\s*[\"']?[\w-]+"),
        "W&B entity/project names identify the lab. Read them from an env var, or drop "
        "the tracker entirely for the release.",
    ),
    (
        "wandb-run-url",
        "FAIL",
        re.compile(r"https?://(?:api\.)?wandb\.ai/[^\s\"'`)]+"),
        "A W&B run URL exposes the entity name.",
    ),
    (
        "api-key",
        "FAIL",
        re.compile(r"(?i)(?:api[_-]?key|secret|token|password)\s*[=:]\s*[\"'][A-Za-z0-9_\-]{12,}[\"']"),
        "Hard-coded credential. Remove it regardless of anonymity.",
    ),
    (
        "private-ip",
        "WARN",
        re.compile(r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
        "Internal IP address may identify the institution's network.",
    ),
    (
        "conda-env-name",
        "WARN",
        re.compile(r"conda\s+activate\s+\S+"),
        "A named conda environment can be a fingerprint. Prefer `conda env create -f "
        "environment.yml` with a neutral name.",
    ),
    (
        "cjk-text",
        "WARN",
        re.compile(r"[\u4e00-\u9fff]"),
        "CJK characters in comments/docs. Not automatically identifying, but reviewers "
        "read them; translate to English or confirm they carry no affiliation info.",
    ),
    (
        "author-marker",
        "WARN",
        re.compile(r"(?i)^\s*#?\s*(?:@?author|copyright|written by|created by)\b"),
        "Authorship marker in a file header.",
    ),
    (
        "todo-fixme",
        "WARN",
        re.compile(r"(?i)\b(?:TODO|FIXME|XXX|HACK)\b"),
        "Leftover TODO. Harmless for anonymity, but reviewers do read these.",
    ),
]

TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".sh", ".yml", ".yaml", ".json", ".cfg", ".toml",
    ".ini", ".tex", ".bib", ".csv", ".ipynb", ".xml", ".musicxml", ".mxl",
}

SKIP_DIRS = {
    ".git", "__pycache__", ".ipynb_checkpoints", ".mypy_cache", ".pytest_cache",
    "node_modules", ".venv", "venv", "wandb", "runs", "outputs", "checkpoints",
}


SELF = Path(__file__).resolve()


def iter_files(root: Path):
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.resolve() == SELF:
            continue  # the checker's own example patterns are not findings
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES:
            yield p


def build_term_rules() -> list[tuple[str, str, re.Pattern[str], str]]:
    extra = []
    groups = [
        ("author-name", AUTHOR_TERMS, "Author name or handle."),
        ("affiliation", AFFILIATION_TERMS, "Institution name."),
        ("hostname", HOSTNAME_TERMS, "Server hostname."),
    ]
    for label, terms, hint in groups:
        terms = [t for t in terms if t.strip()]
        if not terms:
            continue
        pat = re.compile(r"(?i)\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b")
        extra.append((label, "FAIL", pat, hint))
    return extra


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=".", help="directory to scan")
    ap.add_argument("--strict", action="store_true", help="treat WARN as failure")
    args = ap.parse_args()

    root = Path(args.path).resolve()
    rules = RULES + build_term_rules()

    findings: list[tuple[str, str, Path, int, str, str]] = []

    # Structural check: a committed .git/ leaks every author name and email.
    if (root / ".git").exists():
        findings.append((
            "FAIL", "git-directory", root / ".git", 0,
            ".git/",
            "The git history contains author names and emails. Never ship .git/ in the "
            "supplement — make_supplement_zip.sh excludes it.",
        ))

    for path in iter_files(root):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for lineno, line in enumerate(lines, 1):
            for name, severity, pat, hint in rules:
                m = pat.search(line)
                if not m:
                    continue
                hit = m.group(0)
                # a third-party dependency URL identifies the library's author, not
                # the paper's; it is not a de-anonymisation vector.
                if any(a in hit for a in ALLOWED_URLS):
                    continue
                findings.append((
                    severity, name, path, lineno, hit[:80], hint,
                ))

    fails = [f for f in findings if f[0] == "FAIL"]
    warns = [f for f in findings if f[0] == "WARN"]

    if not AUTHOR_TERMS and not AFFILIATION_TERMS and not HOSTNAME_TERMS:
        print(
            "note: AUTHOR_TERMS / AFFILIATION_TERMS / HOSTNAME_TERMS are empty. "
            "Fill them in at the top of this file so the scan can catch your own "
            "names, institution, and server.\n",
            file=sys.stderr,
        )

    for severity, name, path, lineno, snippet, hint in findings:
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        loc = f"{rel}:{lineno}" if lineno else str(rel)
        print(f"[{severity}] {name:<20} {loc}")
        print(f"         match: {snippet!r}")
        print(f"         {hint}")
        print()

    print(f"--- {len(fails)} FAIL, {len(warns)} WARN across {root}")
    if fails:
        print("NOT SAFE TO SUBMIT: fix every FAIL before packaging.")
        return 1
    if warns and args.strict:
        print("NOT SAFE TO SUBMIT under --strict: resolve the warnings.")
        return 1
    if warns:
        print("Passed, but review the warnings by hand.")
        return 0
    print("Clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
