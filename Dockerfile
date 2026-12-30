FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libreoffice-writer fonts-dejavu fonts-liberation libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Loads the OCR models now, while the package folder is writable.
RUN python -c "from rapidocr import RapidOCR; RapidOCR()"

COPY . .
RUN useradd --create-home platform && mkdir -p data .cache && chown -R platform data .cache
USER platform

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
