FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY sandbox/requirements.txt /app/sandbox/requirements.txt
RUN pip install --no-cache-dir -r /app/sandbox/requirements.txt

COPY . /app

CMD ["python", "sandbox/run_sandbox.py"]
