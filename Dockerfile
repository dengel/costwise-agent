FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir .
ENV COSTWISE_MODELS=/app/config/models.yaml COSTWISE_MODE=live PORT=4000
EXPOSE 4000
CMD ["costwise-gateway"]
