FROM python:3.12-slim

WORKDIR /app

COPY requirements-view.txt .
RUN pip install --no-cache-dir -r requirements-view.txt

COPY config.py exhibit.py view_template.html ./
COPY data/processed data/processed
COPY data/reports/detections data/reports/detections
COPY data/reports/tension_nn data/reports/tension_nn
COPY data/raw/policy_fx data/raw/policy_fx

EXPOSE 8000

CMD ["sh", "-c", "python exhibit.py && exec python -m http.server 8000 --directory data/reports/view"]
