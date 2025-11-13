FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y libgomp1 libsndfile1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ./app /app
EXPOSE 5001
CMD ["python", "app.py"]