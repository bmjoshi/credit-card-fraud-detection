FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY simulator.py kafka_producer.py ./

ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python"]
CMD ["simulator.py"]
