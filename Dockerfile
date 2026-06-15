FROM python:3.10.11-slim

# Java required by Tika for PDF parsing
RUN apt-get update && apt-get install -y \
    default-jdk \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/default-java
ENV PATH="${JAVA_HOME}/bin:${PATH}"

WORKDIR /app

# Copy package metadata first for better layer caching
COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -e . \
    && pip install --no-cache-dir clingo pyyaml pytest matplotlib

COPY . .

ENV PYTHONPATH=/app/src

CMD ["python", "-m", "pytest", "tests/", "-v"]
