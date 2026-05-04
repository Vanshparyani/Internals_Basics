FROM python:3.12-slim

WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir scikit-learn==1.4.2 pandas==2.2.2 numpy==1.26.4

# Copy project files
COPY data/ ./data/
COPY models/ ./models/
COPY src/ ./src/
COPY results/ ./results/

# Set PYTHONPATH so src scripts can resolve BASE_DIR correctly
ENV PYTHONPATH=/app

ENTRYPOINT ["python", "src/predict_cli.py"]
