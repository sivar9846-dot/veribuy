# VeriBuy — Verify Before You Buy

AI-powered product verification and cross-store price comparison web app built with **FastAPI** and **Google Gemini** (`gemini-3.5-flash-lite`).

## Features
- **Live Product Extraction**: Reads product title, brand, image, price, MRP, discount, stock availability, rating, review count, and seller (Amazon, Flipkart, JSON-LD, Open Graph, and generic stores).
- **Cross-Store Price Comparison**: Searches competing retailers for matching listings (filters out accessories/mismatches), highlights the lowest verified price, and links straight to each store.
- **Honest AI Verification**: Scores authenticity and review trust strictly from extracted page data (returns `N/A` instead of guessing missing fields).
- **Clean Responsive UI**: Light/Dark theme, recent searches, live progress indicator, and collapsible technical details.

## Local Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your keys:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   SCRAPER_API_KEY=your_scraperapi_key
   ```
3. Run the server from the project root:
   ```bash
   uvicorn Backend.main:app --port 8000
   ```
4. Open `http://localhost:8000` (health check: `http://localhost:8000/health`).

## Deploy on Render

This repository includes `render.yaml`:
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `uvicorn Backend.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path**: `/health`
- Add `GEMINI_API_KEY` and `SCRAPER_API_KEY` under **Environment Variables**.
