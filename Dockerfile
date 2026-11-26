FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY step7_api.py .
COPY aiops_model.joblib .
COPY early_warning_model.joblib .

EXPOSE 8000

CMD ["uvicorn", "step7_api:app", "--host", "0.0.0.0", "--port", "8000"]
