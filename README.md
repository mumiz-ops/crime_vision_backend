# Crime Vision 2.0 — Backend API

FastAPI + MongoDB Atlas + ML (LSTM, Prophet, Isolation Forest, Autoencoder, SHAP)

## Setup

### 1. Clone & install dependencies
```bash
cd crime_vision_backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env — add your MongoDB Atlas URL and a strong SECRET_KEY
```

### 3. Run locally
```bash
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/api/auth/register` | Public | Register new user |
| POST | `/api/auth/login` | Public | Login → get JWT |
| GET  | `/api/auth/me` | JWT | Current user info |
| POST | `/api/datasets/upload` | Admin/Analyst | Upload CSV dataset |
| GET  | `/api/datasets/` | Admin/Analyst | List all datasets |
| POST | `/api/ml/forecast` | Any | Run LSTM+Prophet forecast |
| POST | `/api/ml/anomaly` | Any | Run anomaly detection |
| GET  | `/api/ml/summary?city=Lahore` | Any | NLP crime summary |
| GET  | `/api/ml/dashboard?city=Lahore` | Any | Dashboard stats |
| GET  | `/api/alerts/` | Any | Get alerts |
| PATCH| `/api/alerts/{id}/resolve` | Admin/Analyst | Resolve alert |

---

## CSV Dataset Format

Your CSV needs at least these columns (flexible naming):

```
date, crime_type, count
2024-01-01, Theft, 12
2024-01-01, Robbery, 5
```

Optional columns: `area`, `district`, `latitude`, `longitude`, `severity`

---

## Project Structure

```
crime_vision_backend/
├── app/
│   ├── main.py                  # FastAPI app entry point
│   ├── core/
│   │   ├── config.py            # Settings from .env
│   │   └── security.py          # JWT auth + role guards
│   ├── db/
│   │   └── database.py          # MongoDB Atlas connection
│   ├── schemas/
│   │   ├── auth.py              # Auth request/response schemas
│   │   └── ml.py                # ML request/response schemas
│   ├── services/
│   │   ├── dataset.py           # CSV preprocessing + DB save
│   │   └── ml/
│   │       ├── forecasting.py   # LSTM + Prophet + SHAP
│   │       ├── anomaly.py       # Isolation Forest + Autoencoder
│   │       └── nlp_summary.py   # NLP narrative generator
│   └── api/routes/
│       ├── auth.py              # /api/auth/*
│       ├── datasets.py          # /api/datasets/*
│       ├── ml.py                # /api/ml/*
│       └── alerts.py            # /api/alerts/*
├── requirements.txt
├── .env.example
└── README.md
```

---

## Deployment (Render — Free Tier)

1. Push this folder to a GitHub repo
2. Go to render.com → New Web Service
3. Connect your repo
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
6. Add environment variables from `.env`
