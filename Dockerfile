FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
COPY inferbench ./inferbench
RUN pip install --no-cache-dir .
ENTRYPOINT ["inferbench"]
