FROM python:3.13-slim-bookworm@sha256:e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1addee7
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 LANGSMITH_TRACING=false
WORKDIR /app
RUN useradd --uid 11001 --no-create-home app && mkdir /store && chown app /store
COPY backend/requirements.txt .
RUN pip install --no-cache-dir --require-hashes -r requirements.txt
COPY backend/lawgraph lawgraph
COPY data /data
USER app
