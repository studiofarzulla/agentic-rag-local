# Scraper Worker Container
# Python image with Playwright for JS-heavy sites

FROM mcr.microsoft.com/playwright/python:v1.49.0-noble

WORKDIR /app

# Install Python dependencies
RUN pip install --no-cache-dir \
    trafilatura \
    qdrant-client \
    requests \
    playwright

# Install Playwright browsers (chromium only to save space)
RUN playwright install chromium

# Copy worker script
COPY scraper_worker.py /app/

# Make executable
RUN chmod +x /app/scraper_worker.py

ENTRYPOINT ["python", "/app/scraper_worker.py"]
