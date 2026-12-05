"""All tunable settings for Label Lens AI in one place.

Every value here is a design decision you should be able to defend in the viva.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# On Streamlit Community Cloud the keys live in the app's Secrets box, not a .env file.
# Copy any top-level secrets into the environment so the code below finds them either way.
try:
    import streamlit as _st
    for _k, _v in dict(_st.secrets).items():
        if isinstance(_v, (str, int, float)) and not os.getenv(_k):
            os.environ[_k] = str(_v)
except Exception:          # no secrets.toml locally, or not running under Streamlit
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data", "labels.jsonl")
INDEX_DIR = os.path.join(HERE, "index")            # Chroma DB + chunk file live here
CHUNKS_FILE = os.path.join(INDEX_DIR, "chunks.json")
COLLECTION = "drug_labels"

# ---- Chunking -------------------------------------------------------------
# Step 1: split by label section (structure-aware). Step 2: split long sections
# with a sentence-aware splitter. Sizes are in tokens.
CHUNK_SIZE = 384          # small enough to be precise, big enough to hold one clinical point
CHUNK_OVERLAP = 64        # keeps a sentence that straddles a boundary in both chunks

# ---- Embeddings (local, free, no API key) ---------------------------------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"             # 384 dimensions
# bge models retrieve better when the QUERY carries this instruction prefix
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ---- Retrieval --------------------------------------------------------------
CANDIDATES = 15           # how many each of dense and BM25 return before merging (15 keeps reranking fast)
RERANK_MODEL = "BAAI/bge-reranker-base"
USE_RERANKER = os.getenv("USE_RERANKER", "1") != "0"   # set USE_RERANKER=0 on a low-memory host
TOP_K = 5                 # chunks finally sent to the LLM
MMR_LAMBDA = 0.6          # 1.0 = pure relevance (naive RAG); lower = more diversity
RRF_K = 60                # constant in reciprocal-rank fusion (standard value)

# ---- Declining unsupported questions ----------------------------------------
# If the best reranker score is below this, we refuse BEFORE calling the LLM.
# Tuned on the test set (see evaluate.py). Reranker scores here are 0..1.
MIN_RELEVANCE = 0.20

# ---- LLM (OpenAI or OpenRouter, both use the OpenAI client) -----------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
LLM_EXTRA = {}            # provider-specific request options
if GROQ_API_KEY:          # free and by far the fastest: Groq LPU hardware
    LLM_PROVIDER = "Groq"
    LLM_BASE_URL = "https://api.groq.com/openai/v1"
    LLM_API_KEY = GROQ_API_KEY
    LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")    # a DIFFERENT model judges
elif GEMINI_API_KEY:        # free tier from Google AI Studio
    LLM_PROVIDER = "Gemini"
    LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
    LLM_API_KEY = GEMINI_API_KEY
    LLM_MODEL = os.getenv("LLM_MODEL", "gemini-flash-lite-latest")
    JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-flash-latest")   # a DIFFERENT, stronger model judges
    LLM_EXTRA = {"reasoning_effort": "minimal"}                     # least thinking = fastest answers
elif OPENROUTER_API_KEY:
    LLM_PROVIDER = "OpenRouter"
    LLM_BASE_URL = "https://openrouter.ai/api/v1"
    LLM_API_KEY = OPENROUTER_API_KEY
    LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
    JUDGE_MODEL = os.getenv("JUDGE_MODEL", "google/gemini-2.5-flash")
else:
    LLM_PROVIDER = "OpenAI"
    LLM_BASE_URL = None
    LLM_API_KEY = OPENAI_API_KEY
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
    JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4.1-mini")   # a DIFFERENT model judges
# Backup providers: if the main one is rate-limited (429) or times out, the engine
# retries the same request on the next provider that has a key in .env.
_ALL = [("Groq", GROQ_API_KEY, "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", {}),
        ("Gemini", GEMINI_API_KEY, "https://generativelanguage.googleapis.com/v1beta/openai/",
         "gemini-flash-lite-latest", {"reasoning_effort": "minimal"}),
        ("OpenRouter", OPENROUTER_API_KEY, "https://openrouter.ai/api/v1", "openai/gpt-4o-mini", {}),
        ("OpenAI", OPENAI_API_KEY, None, "gpt-4o-mini", {})]
LLM_FALLBACKS = [p for p in _ALL if p[1] and p[0] != LLM_PROVIDER]
LLM_TEMPERATURE = 0.0     # factual task: no creativity wanted
LLM_TIMEOUT = 25          # seconds before we give up on the LLM and say so
RERANK_MAX = 12           # rerank at most this many fused candidates
RERANK_MAX_LEN = 320      # tokens per (question, chunk) pair the reranker reads

# ---- India-first name mapping -----------------------------------------------
# Indian (INN / BP) names -> US names used in FDA labels. These are standard
# name equivalences, not clinical claims.
INDIAN_SYNONYMS = {
    "paracetamol": "acetaminophen",
    "salbutamol": "albuterol",
    "rifampicin": "rifampin",
    "frusemide": "furosemide",
    "amoxycillin": "amoxicillin",
    "cefalexin": "cephalexin",
    "thyroxine": "levothyroxine",
    "sodium valproate": "valproic acid",
    "valproate": "valproic acid",
    "glyceryl trinitrate": "nitroglycerin",
    "isosorbide-5-mononitrate": "isosorbide mononitrate",
    "lignocaine": "lidocaine",
}

# Molecules widely sold in India that have no US FDA label. Asked about these,
# the bot says so explicitly instead of guessing.
INDIA_ONLY = ["gliclazide", "domperidone", "aceclofenac", "nimesulide",
              "carbimazole", "vildagliptin", "teneligliptin", "serratiopeptidase"]

# Drug class of each India-only molecule, and FDA-labelled drugs in the same class
# (shown as "related labels to read", never as substitutes).
INDIA_ALT = {
    "gliclazide": ("a sulfonylurea for type 2 diabetes", ["glimepiride", "glipizide"]),
    "domperidone": ("a dopamine-blocking anti-nausea drug", ["metoclopramide"]),
    "aceclofenac": ("an NSAID painkiller", ["diclofenac", "ibuprofen"]),
    "nimesulide": ("an NSAID painkiller", ["ibuprofen", "naproxen"]),
    "carbimazole": ("an antithyroid drug that the body turns into methimazole", ["methimazole"]),
    "vildagliptin": ("a DPP-4 inhibitor for type 2 diabetes", ["sitagliptin", "linagliptin"]),
    "teneligliptin": ("a DPP-4 inhibitor for type 2 diabetes", ["sitagliptin", "linagliptin"]),
    "serratiopeptidase": ("an enzyme supplement", []),
}
