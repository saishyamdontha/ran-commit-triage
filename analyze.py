"""Extra analysis of saved predictions (no model calls).

1. Lenient scoring of the zero-shot LLM: it sometimes answered with a sub-component name
   (e.g. "F1AP" or "RLC") instead of the component ("Interfaces", "RLC/PDCP/SDAP").
2. Agreement: automate only the commits where the history classifier and the LLM with
   similar past commits give the same answer, and send the rest to an engineer.
"""
import json
ALIASES = {"f1ap": "Interfaces", "e1ap": "Interfaces", "ngap": "Interfaces", "xnap": "Interfaces",
           "x2ap": "Interfaces", "gtp": "Interfaces", "sctp": "Interfaces", "rlc": "RLC/PDCP/SDAP",
           "pdcp": "RLC/PDCP/SDAP", "sdap": "RLC/PDCP/SDAP", "ci": "CI/build", "build": "CI/build",
           "nfapi": "FAPI", "l1": "PHY", "uhd": "RF drivers", "rfsim": "RF drivers"}
load = lambda n: [json.loads(l) for l in open(f"results/{n}.jsonl")]
z, r, t = load("llm_zero"), load("llm_retrieval"), load("tfidf")

lenient = [x["pred"] or ALIASES.get(x["raw"].strip().strip(".\"'`* ").lower()) for x in z]
strict_acc = sum(x["pred"] == x["gold"] for x in z) / len(z)
len_acc = sum(p == x["gold"] for p, x in zip(lenient, z)) / len(z)
print(f"LLM zero-shot: strict {100*strict_acc:.1f}%, accepting sub-component names {100*len_acc:.1f}% "
      f"({sum(p is None for p in lenient)} still unanswered)")

agree = [a["pred"] == b["pred"] for a, b in zip(t, r)]
right = [a["pred"] == a["gold"] for a in t]
n = sum(agree)
print(f"classifier and LLM+history agree on {n}/{len(t)} commits ({100*n/len(t):.1f}%), "
      f"accuracy there {100*sum(g and c for g, c in zip(agree, right))/n:.1f}%; "
      f"{len(t)-n} commits ({100*(len(t)-n)/len(t):.1f}%) go to an engineer")
