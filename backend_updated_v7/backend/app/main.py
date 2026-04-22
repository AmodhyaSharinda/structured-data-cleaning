from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import upload, rules, processing, fixes, kafka
from app.core.config import settings

print("BOOT: GROQ key loaded?", bool(settings.GROQ_API_KEY))

app = FastAPI(
    title="Structured Data Cleaning API",
    version="1.0.0"
)

origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",  # optional, if you run React on another port
]

# -------------------
# CORS settings
# -------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins= origins,  # React dev server URL
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allow all headers
)

# -------------------
# Routers
# -------------------
app.include_router(upload.router)
app.include_router(rules.router)
app.include_router(processing.router)
app.include_router(fixes.router)
app.include_router(kafka.router)

# -------------------
# Health check
# -------------------
@app.get("/")
def health_check():
    return {"status": "API Running"}