FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# build the index into the image so the container starts ready
RUN python -m esa_agent.ingest
EXPOSE 8000
CMD ["uvicorn", "esa_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
