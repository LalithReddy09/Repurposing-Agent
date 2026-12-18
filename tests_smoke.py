"""Offline smoke test: fake PrimeKG + fake ClinicalTrials + stub LLM."""
import json, random, sys
from pathlib import Path
import pandas as pd

from src import config as C

random.seed(0)
DRUGS = [f"drug{i}" for i in range(40)]
DISEASES = [f"disease{i}" for i in range(12)]
GENES = [f"gene{i}" for i in range(25)]

# ---- fake kg.csv -----------------------------------------------------------
rows = []
for i, dis in enumerate(DISEASES):
    for d in DRUGS[i: i + 3]:                       # known indications
        rows.append(("indication", "indication", 0, "", "drug", d, "db",
                     0, "", "disease", dis, "mondo"))
    for g in GENES[i: i + 6]:                       # disease-gene edges
        rows.append(("disease_protein", "assoc", 0, "", "disease", dis, "mondo",
                     0, "", "gene/protein", g, "ncbi"))
for j, d in enumerate(DRUGS):                       # drug-gene edges
    for g in GENES[(j * 2) % 25: (j * 2) % 25 + 4]:
        rows.append(("drug_protein", "target", 0, "", "drug", d, "db",
                     0, "", "gene/protein", g, "ncbi"))
cols = ["relation", "display_relation", "x_index", "x_id", "x_type", "x_name",
        "x_source", "y_index", "y_id", "y_type", "y_name", "y_source"]
pd.DataFrame(rows, columns=cols).to_csv(C.PRIMEKG_CSV, index=False)

# ---- fake ctgov window -----------------------------------------------------
studies = []
truth = {}
for i, dis in enumerate(DISEASES):
    winners = DRUGS[(i + 10) % 40: (i + 10) % 40 + 2]   # new repurposings
    truth[dis] = set(winners)
    for w in winners:
        studies.append({"protocolSection": {
            "identificationModule": {"nctId": f"NCT{i:05d}{w[-1]}"},
            "conditionsModule": {"conditions": [dis]},
            "statusModule": {"startDateStruct": {"date": "2024-05-01"}},
            "armsInterventionsModule": {"interventions": [
                {"type": "DRUG", "name": f"{w} 50 mg tablet"}]}}})
# noise: a popular drug trialled everywhere
for i, dis in enumerate(DISEASES):
    studies.append({"protocolSection": {
        "identificationModule": {"nctId": f"NCTP{i:05d}"},
        "conditionsModule": {"conditions": [dis]},
        "statusModule": {"startDateStruct": {"date": "2024-06-01"}},
        "armsInterventionsModule": {"interventions": [
            {"type": "DRUG", "name": "drug0"}]}}})
p = C.RAW / "ctgov_window.jsonl"
p.write_text("\n".join(json.dumps(s) for s in studies) + "\n")
(C.PROC / "ctgov_pairs.csv").unlink(missing_ok=True)

# the smoke test never hits the network
from src import ctgov as _ctgov
_ctgov.download_window = lambda *a, **k: sum(1 for _ in p.open())

# ---- stub the LLM ----------------------------------------------------------
from src import llm
def fake_complete_json(prompt, system="", **kw):
    dis = next((d for d in DISEASES if d in prompt), DISEASES[0])
    i = DISEASES.index(dis)
    good = DRUGS[(i + 10) % 40: (i + 10) % 40 + 2]
    noise = random.sample(DRUGS, 4)
    if "auditing" in prompt:          # critic call
        names = []
        for line in prompt.splitlines():
            if line[:2].strip().rstrip(".").isdigit() and "|" in line:
                names.append(line.split(".", 1)[1].split("|")[0].strip())
        return [{"drug": n, "support": 1.0 if n in good else 0.2,
                 "note": "ok" if n in good else "evidence does not show this"}
                for n in names]
    if "JSON array of drug names" in prompt:   # plain baselines
        return good[:1] + noise
    return [{"drug": d, "mechanism": "shared target", "evidence": "PMID 1",
             "confidence": 0.9 if d in good else 0.6} for d in good + noise]
llm.complete_json = fake_complete_json

from src import pubmed, agent, baselines
pubmed.evidence_block = lambda *a, **k: "[PMID 1, 2020] stub abstract"
agent.read_literature = lambda dis, k=8: "[PMID 1, 2020] stub abstract"
baselines.pubmed = pubmed

import run_pipeline as RP
RP.stage_data()
RP.stage_predict(n_diseases=8,
                 methods=["agent", "agent_nocritic", "llm_only", "kg", "popularity", "random"],
                 k=6, threshold=0.5, workers=4)
RP.stage_score(k=6)
print("\nSMOKE TEST PASSED")