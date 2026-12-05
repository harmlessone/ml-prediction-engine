FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home appuser
COPY --chown=appuser:appuser . .
USER appuser
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CMD ["python","-m","pytest","-q"]
