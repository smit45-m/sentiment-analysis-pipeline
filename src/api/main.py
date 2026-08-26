import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os

from src.api.routes import router

# Create the main FastAPI application
app = FastAPI(
    title="Sentiment Analysis API",
    description="API for BiLSTM Sentiment Analysis Pipeline",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include our API routes with a prefix
app.include_router(router, prefix="/api")

# Mount the static directory to serve the frontend
static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "static")
if os.path.exists(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    # Use uvicorn to run when executed directly
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
