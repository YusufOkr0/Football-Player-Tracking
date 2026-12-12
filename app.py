"""Proje kökünden `python app.py` ile başlat."""

import os

from backend.server import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
