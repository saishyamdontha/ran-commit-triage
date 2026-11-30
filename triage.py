"""Route OAI commits to the RAN component they change: keywords vs a classifier trained on
history vs a local LLM (zero-shot, and with similar past commits as examples).

Time split: train = commits before 2025-06-01, test = a balanced sample of later commits,
so every method only learns from the past, like a real triage tool would.
usage: python triage.py --methods keywords tfidf llm_zero llm_retrieval --model llama3.1:8b
       python triage.py --methods keywords tfidf          (no LLM needed)
"""
import argparse, json, random, re, time, urllib.request
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

SPLIT, PER_CLASS, SEED = "2025-06-01", 30, 0
COMPONENTS = {
    "PHY": "physical layer: channel coding (LDPC, polar), modulation, OFDM, channel estimation, PRACH, PDSCH/PUSCH/PUCCH processing, PHY simulators",
    "MAC": "MAC layer and scheduler for gNB and UE: DL/UL scheduling, HARQ, random access procedure, DCI, buffer status, timing advance",
    "RLC/PDCP/SDAP": "RLC (AM/UM, segmentation, retransmission), PDCP (ciphering, integrity, reordering), SDAP",
    "RRC": "RRC for gNB and UE: connection setup, reconfiguration, re-establishment, measurement, handover, SIB and cell configuration",
    "NAS": "5G NAS for the UE: registration, authentication, security mode, PDU session establishment, service request",
    "Interfaces": "network interfaces between nodes: F1AP (CU-DU), E1AP (CU-CP/CU-UP), NGAP (to core), XnAP, X2AP, GTP-U, SCTP",
    "FAPI": "nFAPI/FAPI interface between L1 and L2 (PNF/VNF), message packing and unpacking",
    "RF drivers": "radio front-end drivers: USRP/UHD, BladeRF, LimeSDR, O-RAN 7.2 fronthaul (FHI 7.2, M-plane), RF simulator",
    "CI/build": "continuous integration, test pipelines, Docker images, build system, CMake, deployment scripts",
}
LABELS = list(COMPONENTS)
KEYWORDS = {
    "PHY": r"\b(phy|ldpc|polar|ofdm|pdsch|pusch|pucch|prach|dmrs|csi-rs|srs|llr|channel estimat\w*|nr_dlsim|nr_ulsim|ulsim|dlsim|precod\w*|modulation)\b",
    "MAC": r"\b(mac|scheduler|sched\w*|harq|dci|bsr|ra procedure|random access|msg[1-4b]|timing advance)\b",
    "RLC/PDCP/SDAP": r"\b(rlc|pdcp|sdap)\b",
    "RRC": r"\b(rrc|sib\d*|reestablishment|re-establishment|reconfiguration|handover|measconfig|cellgroupconfig)\b",
    "NAS": r"\b(nas|registration|authentication|pdu session|5gmm|5gsm)\b",
    "Interfaces": r"\b(f1ap|f1|e1ap|e1|ngap|xnap|x2ap|gtp\w*|sctp|cu-up|cu-cp|cuup|cucp)\b",
    "FAPI": r"\b(n?fapi|pnf|vnf)\b",
    "RF drivers": r"\b(usrp|uhd|bladerf|limesdr|rfsim\w*|fhi|7\.2|m-plane|mplane|oran|o-ran|ru\b|rf)\b",
    "CI/build": r"\b(ci|docker\w*|cmake\w*|build|jenkins|gitlab|pipeline|test\w*|yaml|container\w*)\b",
}
KEYWORDS = {k: re.compile(v, re.I) for k, v in KEYWORDS.items()}

def text(r):
    return (r["subject"] + ". " + r["body"]).strip()

def load():
    rows = [json.loads(l) for l in open("data/commits.jsonl")]
    train = [r for r in rows if r["date"] < SPLIT]
    later = [r for r in rows if r["date"] >= SPLIT]
    rng = random.Random(SEED); test = []
    for c in LABELS:
        pool = [r for r in later if r["label"] == c]
        test += rng.sample(pool, min(PER_CLASS, len(pool)))
    rng.shuffle(test)
    return train, test

def keywords(r):
    hits = Counter({c: len(rx.findall(text(r))) for c, rx in KEYWORDS.items()})
    best = hits.most_common(1)[0]
    return (best[0] if best[1] > 0 else None), {}

class Tfidf:
    def __init__(self, train):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X = self.vec.fit_transform([text(r) for r in train])
        self.clf = LogisticRegression(max_iter=2000, C=5, class_weight="balanced").fit(X, [r["label"] for r in train])
        self.train, self.X = train, X
    def __call__(self, r):
        return self.clf.predict(self.vec.transform([text(r)]))[0], {}
    def similar(self, r, k=6):
        sims = cosine_similarity(self.vec.transform([text(r)]), self.X)[0]
        return [self.train[i] for i in np.argsort(-sims)[:k]]

PROMPT = """You route code changes in OpenAirInterface (an open-source 5G RAN) to the component they change.
Components:
{components}
{examples}Commit message:
\"\"\"{commit}\"\"\"
Answer with exactly one component name from the list and nothing else."""

def ollama(model, prompt, host="http://localhost:11434"):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                       "options": {"temperature": 0, "seed": 0, "num_predict": 12, "num_ctx": 4096}}).encode()
    req = urllib.request.Request(host + "/api/chat", body, {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        j = json.load(resp)
    return j["message"]["content"], j.get("prompt_eval_count", 0) + j.get("eval_count", 0), time.time() - t

def parse(answer):
    a = answer.strip().strip(".\"'`* ").lower()
    for c in sorted(LABELS, key=len, reverse=True):
        if a.startswith(c.lower()) or c.lower() in a[:40]:
            return c
    return None

def llm(model, tfidf=None):
    comps = "\n".join(f"- {c}: {d}" for c, d in COMPONENTS.items())
    def predict(r):
        ex = ""
        if tfidf is not None:
            ex = "Similar past commits and their components:\n" + "\n".join(
                f"- \"{p['subject']}\" -> {p['label']}" for p in tfidf.similar(r)) + "\n"
        ans, tok, sec = ollama(model, PROMPT.format(components=comps, examples=ex, commit=text(r)[:600]))
        return parse(ans), {"tokens": tok, "seconds": sec, "raw": ans[:60]}
    return predict

def macro_f1(gold, pred):
    f1s = []
    for c in LABELS:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)

def boot_ci(correct, B=2000):
    rng = np.random.default_rng(0); c = np.array(correct, float)
    s = [c[rng.integers(0, len(c), len(c))].mean() for _ in range(B)]
    return np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["keywords", "tfidf", "llm_zero", "llm_retrieval"])
    ap.add_argument("--model", default="llama3.1:8b")
    a = ap.parse_args()
    train, test = load()
    print(f"train {len(train)} commits (before {SPLIT}), test {len(test)} commits ({PER_CLASS} per component, after)")
    tf = Tfidf(train)
    methods = {"keywords": keywords, "tfidf": tf, "llm_zero": llm(a.model), "llm_retrieval": llm(a.model, tf)}
    gold = [r["label"] for r in test]
    no_kw = [keywords(r)[0] is None for r in test]
    Path("results").mkdir(exist_ok=True)
    summary = {}
    for name in a.methods:
        preds, metas = [], []
        for i, r in enumerate(test):
            p, m = methods[name](r); preds.append(p); metas.append(m)
            if name.startswith("llm") and (i + 1) % 30 == 0:
                print(f"  {name}: {i + 1}/{len(test)}", flush=True)
        correct = [p == g for p, g in zip(preds, gold)]
        lo, hi = boot_ci(correct)
        sub = [c for c, n in zip(correct, no_kw) if n]
        s = {"accuracy": round(100 * np.mean(correct), 1), "ci95": [round(lo, 1), round(hi, 1)],
             "macro_f1": round(100 * macro_f1(gold, preds), 1),
             "no_answer": sum(p is None for p in preds),
             "acc_no_keyword_subset": round(100 * np.mean(sub), 1) if sub else None, "n_no_keyword": len(sub),
             "per_component_recall": {c: round(100 * np.mean([p == c for p, g in zip(preds, gold) if g == c]), 1) for c in LABELS}}
        if name.startswith("llm"):
            s["tokens_per_commit"] = round(np.mean([m["tokens"] for m in metas]))
            s["seconds_per_commit"] = round(float(np.mean([m["seconds"] for m in metas])), 2)
        summary[name] = s
        Path(f"results/{name}.jsonl").write_text("\n".join(json.dumps({"hash": r["hash"], "subject": r["subject"], "gold": g, "pred": p, **{k: v for k, v in m.items()}}) for r, g, p, m in zip(test, gold, preds, metas)) + "\n")
        print(f"{name:14} acc {s['accuracy']}% (95% CI {s['ci95'][0]}-{s['ci95'][1]}), macro-F1 {s['macro_f1']}%, "
              f"no answer {s['no_answer']}, on commits with no component keyword: {s['acc_no_keyword_subset']}% (n={s['n_no_keyword']})"
              + (f", {s['tokens_per_commit']} tokens and {s['seconds_per_commit']} s per commit" if name.startswith("llm") else ""))
    Path("results/summary.json").write_text(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()
