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

### 3. Deployment
The backend runs on the team's own server and is available at https://api.crimevision.online
(API docs: https://api.crimevision.online/docs). The frontend is served at https://crimevision.online.
Nothing has to be started on a personal computer.

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/api/auth/register` | Public | Register new user (always created as Viewer) |
| POST | `/api/auth/login` | Public | Login → get JWT |
| GET  | `/api/auth/me` | JWT | Current user info |
| POST | `/api/datasets/upload` | Admin/Analyst | Upload CSV dataset |
| GET  | `/api/datasets/` | Admin/Analyst | List all datasets |
| POST | `/api/ml/forecast` | Any | Run LSTM+Prophet forecast |
| POST | `/api/ml/anomaly` | Any | Run anomaly detection |
| GET  | `/api/ml/summary?city=Islamabad` | Any | NLP crime summary |
| GET  | `/api/ml/dashboard?city=Islamabad` | Any | Dashboard stats |
| GET  | `/api/ml/timeline?city=Islamabad&months=24` | Any | Monthly crime counts for the trend chart |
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

The `data/` folder holds ready-to-upload files for the regions Islamabad, Punjab and Sindh
(`Islamabad_crime_daily_2012_2020.csv`, `Punjab_crime_daily_2012_2020.csv`, `Sindh_crime_daily_2012_2020.csv`).
Yearly totals come from the Pakistan Bureau of Statistics tables published on Open Data Pakistan
(https://opendata.com.pk); the daily breakdown is derived from those yearly totals. When uploading,
type the region name (Islamabad, Punjab or Sindh) in the Region field.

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
├── data/                        # CSV files to upload (Islamabad, Punjab, Sindh)
├── requirements.txt
├── .env.example
└── README.md
```

---
