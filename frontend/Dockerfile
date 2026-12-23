# Étape 1 : documentation du backend, servie par l'interface sur /doc/.
# "repo" = racine du dépôt, passée au build (additional_contexts ou --build-context repo=.)
FROM python:3.12-slim AS docs

WORKDIR /src

COPY --from=repo backend/requirements-docs.txt .

RUN pip install --no-cache-dir -r requirements-docs.txt

COPY --from=repo pydoctor.ini .
COPY --from=repo backend/app/ backend/app/

RUN pydoctor

# Étape 2 : interface
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app/ .

COPY --from=docs /src/docs/api /docs

ENV DOCS_DIR=/docs

EXPOSE 7860

CMD ["python", "main.py"]
