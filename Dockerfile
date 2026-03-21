# Base pattern for Python services
FROM python:3.10-slim AS base
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Target: Backend (FastAPI)
FROM base AS backend
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Target: Frontend (Streamlit)
FROM base AS frontend
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "frontend.py", "--server.address", "0.0.0.0"]
