import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]     # -> backend/
ENV_PATH = BACKEND_DIR / ".env"

print("CWD:", os.getcwd())
print("ENV_PATH:", ENV_PATH)
print("ENV exists?:", ENV_PATH.exists())

load_dotenv(dotenv_path=ENV_PATH, override=True)

val = os.getenv("GROQ_API_KEY")
print("GROQ_API_KEY raw:", repr(val))
print("GROQ key loaded?", bool(val), "len:", 0 if not val else len(val))

class Settings:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

settings = Settings()