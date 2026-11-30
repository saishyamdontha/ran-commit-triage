"""Build a commit -> component dataset from OpenAirInterface (OAI) 5G git history.

Label = the one RAN component that ALL files changed by the commit belong to (commits that
touch several components, or only unmapped files, are dropped). Input = the commit subject
and the first lines of its body, as a developer wrote them.
usage: python build_dataset.py <path-to-openairinterface5g> data/commits.jsonl
"""
import json, re, subprocess, sys
from pathlib import Path

# first matching prefix wins; None = ignore file (does not decide the label)
RULES = [
    (r"^doc/|\.md$", None),
    (r"(^|/)(LTE|lte)[^/]*(/|$)|GENERIC-LTE-EPC|openair1/PHY/LTE|openair2/LAYER2/(MAC|RLC|PDCP)/|openair2/RRC/LTE|openair3/NAS/UE/", "LTE"),
    (r"^openair1/", "PHY"),
    (r"^openair2/LAYER2/NR_MAC_(gNB|UE|COMMON)/", "MAC"),
    (r"^openair2/LAYER2/nr_(rlc|pdcp)/|^openair2/SDAP/", "RLC/PDCP/SDAP"),
    (r"^openair2/RRC/NR(_UE)?/", "RRC"),
    (r"^openair3/NAS/", "NAS"),
    (r"^openair2/(F1AP|E1AP|XNAP|X2AP)/|^openair3/(NGAP|ocp-gtpu|SCTP)/|^openair2/COMMON/(f1ap|e1ap|ngap|xnap)", "Interfaces"),
    (r"^nfapi/", "FAPI"),
    (r"^radio/", "RF drivers"),
    (r"^ci-scripts/|^docker/|^\.gitlab|^cmake_targets/|CMakeLists\.txt$|^\.github/", "CI/build"),
]
RULES = [(re.compile(p), c) for p, c in RULES]

def component(path):
    for rx, c in RULES:
        if rx.search(path):
            return c
    return "OTHER"

def main(repo, out):
    fmt = "%x1e%H%x1f%cs%x1f%an%x1f%s%x1f%b%x1f"
    raw = subprocess.run(["git", "-C", repo, "log", "--no-merges", "--since=2022-01-01",
                          f"--format={fmt}", "--name-only"], capture_output=True, text=True).stdout
    rows, skipped = [], {"multi": 0, "none": 0, "lte_other": 0}
    for rec in raw.split("\x1e")[1:]:
        h, date, author, subject, body, files = rec.split("\x1f")
        comps = {component(f) for f in files.split("\n") if f.strip()} - {None}
        if len(comps) != 1:
            skipped["none" if not comps else "multi"] += 1; continue
        c = comps.pop()
        if c in ("LTE", "OTHER"):
            skipped["lte_other"] += 1; continue
        body_lines = [l for l in body.strip().splitlines() if l.strip() and not l.lower().startswith(("signed-off", "co-authored", "change-id"))]
        rows.append({"hash": h, "date": date, "subject": subject.strip(),
                     "body": " ".join(body_lines[:3])[:400], "label": c})
    rows.sort(key=lambda r: r["date"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(f"kept {len(rows)} commits, skipped {skipped}")
    for k, v in Counter(r["label"] for r in rows).most_common():
        print(f"  {k:14} {v}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
