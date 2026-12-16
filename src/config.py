"""Central configuration for the repurposing-agent experiments."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
for _p in (RAW, PROC, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- time split
# The agent may only see knowledge published up to KNOWLEDGE_CUTOFF.
# Ground-truth repurposings are trials that STARTED after EVAL_WINDOW_START.
KNOWLEDGE_CUTOFF = "2022-12-31"
EVAL_WINDOW_START = "2023-01-01"
EVAL_WINDOW_END = "2026-12-31"

# ------------------------------------------------------------------ PrimeKG
# Harvard Dataverse: https://doi.org/10.7910/DVN/IXA7BM  (file: kg.csv)
PRIMEKG_CSV = RAW / "kg.csv"
PRIMEKG_DRUG_FEATURES = RAW / "drug_features.csv"   # optional
PRIMEKG_DISEASE_FEATURES = RAW / "disease_features.csv"  # optional

# Edge types in PrimeKG that encode a KNOWN drug-disease therapeutic link.
# These are what we must EXCLUDE from predictions (already known).
KNOWN_TREATMENT_RELATIONS = {
    "indication",
    "off-label use",
}
CONTRA_RELATIONS = {"contraindication"}

# ------------------------------------------------------------------- ctgov
CTGOV_API = "https://clinicaltrials.gov/api/v2/studies"
CTGOV_PAGE_SIZE = 100

# ------------------------------------------------------------------ pubmed
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_EMAIL = os.getenv("PUBMED_EMAIL", "")      # polite identification
PUBMED_API_KEY = os.getenv("PUBMED_API_KEY", "")  # optional, raises rate limit

# --------------------------------------------------------------------- llm
LLM_BACKEND = os.getenv("LLM_BACKEND", "gemini")  # gemini | ollama | openai
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.0-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# ------------------------------------------------------------- experiment
TOP_K = 20              # candidates the agent returns per disease
N_DISEASES = 200        # diseases evaluated
SEED = 20261216
