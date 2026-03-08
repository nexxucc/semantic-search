import logging as _logging
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
CLUSTER_DIR = DATA_DIR / "clusters"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

N_CLUSTERS = 15
FCM_FUZZINESS = 2.0
FCM_MAX_ITER = 150
FCM_EPSILON = 1e-5
PCA_COMPONENTS = 64

DEFAULT_SIMILARITY_THRESHOLD = 0.82

COLLECTION_NAME = "newsgroups"
TOP_K_RESULTS = 5

# Minimum character length for a cleaned document to be kept
MIN_CLEANED_TEXT_LENGTH = 50

API_HOST = os.getenv("API_HOST", "0.0.0.0")
_raw_port = os.getenv("API_PORT", "8000")
try:
    API_PORT = int(_raw_port)
except ValueError:
    _logging.warning(
        "API_PORT env var '%s' is not a valid integer — falling back to 8000", _raw_port
    )
    API_PORT = 8000
LOG_LEVEL = os.getenv("LOG_LEVEL", "info")
