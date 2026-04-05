FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY src/ ./src/
COPY models/ ./models/
COPY data/processed/selected_features.json ./data/processed/selected_features.json

# Expose port
EXPOSE 8000

# Run FastAPI
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]