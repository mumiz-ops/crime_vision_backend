# Crime Vision 2.0 — Backend API

FastAPI + MongoDB Atlas + ML (LSTM, Prophet, Isolation Forest, Autoencoder, SHAP)

## Deployment

The backend is already deployed on the team's own server and is available at https://api.crimevision.online
(API docs: https://api.crimevision.online/docs). The frontend is served at https://crimevision.online.
Nothing has to be installed or started by users.

---

## Alternative method (if the server is damaged)

The project is deployed and in normal use nobody has to run anything. If the team's server is ever damaged or stops working, the backend can be run again on any computer with the steps below. The frontend stays on https://crimevision.online.

1. **Requirements:** Python 3.12 (Python 3.14 is not compatible with the ML libraries), Git, a MongoDB Atlas cluster. Use a project folder path without special characters such as an apostrophe.
2. **Get the code and create the environment:**
```bash
git clone https://github.com/mumiz-ops/crime_vision_backend
cd crime_vision_backend
python3.12 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```
3. **Install the packages:**
```bash
pip install -r requirements.txt
pip install bcrypt==4.0.1
pip install --only-binary=:all: numba
pip install shap==0.44.1 --no-deps
pip install slicer==0.0.7
pip install cmdstanpy==1.1.0
```
4. **Database:** in MongoDB Atlas allow the computer's address under Network Access and copy the connection string (`mongodb+srv`).
5. **Environment file:** `cp .env.example .env` and set `MONGODB_URL`, `SECRET_KEY` (a long random string) and `CORS_ORIGINS` (must include `https://crimevision.online`). The `.env` file is not stored on GitHub, so keep a safe copy of the server's `.env`.
6. **Start the backend:**
```bash
uvicorn app.main:app --port 8000
```
Check http://localhost:8000/docs and http://localhost:8000/health.
7. **Connect the frontend:** open https://crimevision.online in Chrome on the same computer, open *Server settings* on the login page, enter `http://localhost:8000` and save. To use it from another device, expose port 8000 through a tunnel and enter the HTTPS address of the tunnel. When the team's server is back, enter `https://api.crimevision.online` again.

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
