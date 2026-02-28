FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY trust_rl/ trust_rl/
COPY run_server.py run_training.py run_demo.py ./

EXPOSE 8000

CMD ["python", "run_server.py"]
