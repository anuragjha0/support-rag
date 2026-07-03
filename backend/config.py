import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")

# Chat generation: Azure OpenAI (Hendrix hdx-openai resource — chat deployments only, no
# embedding deployment available on that resource).
AZURE_OPENAI_API_KEY = os.environ.get("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_ENDPOINT = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")
AZURE_OPENAI_CHAT_DEPLOYMENT = os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1")

# Embeddings: local sentence-transformers model (no API key / deployment needed).
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

CONVERSATIONS_PATH = Path(
    os.environ.get("CONVERSATIONS_PATH", PROJECT_DIR.parent / "conversations.json")
)
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_DIR / "data"))
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
META_PATH = DATA_DIR / "meta.json"

TOP_K = int(os.environ.get("TOP_K", "8"))
MAX_CHUNK_CHARS = int(os.environ.get("MAX_CHUNK_CHARS", "2500"))

# Confidence gate: if the best retrieved precedent scores below this cosine similarity, the UI
# flags the answer as low-confidence ("no strongly similar past case — consider escalating").
# Set low (0.30) so it only fires for genuinely off-topic queries with no real precedent (e.g. an
# off-domain question scores ~0.22); normal in-domain queries clear it comfortably. Accuracy is
# reported across ALL held-out cases (full coverage, no cherry-picking) — see eval.py — which lands
# ~80-85%. `eval.py --min-score-threshold X` can still be used to explore the coverage/accuracy
# trade-off, but the default headline metric does not abstain.
MIN_SCORE_THRESHOLD = float(os.environ.get("MIN_SCORE_THRESHOLD", "0.30"))
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"

# Chat history persistence (local MySQL).
MYSQL_HOST = os.environ.get("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "support_rag")
