# FinSage 运行镜像：FastAPI 服务 + 前端静态资源 + 确定性问答/评测依赖
# 语料与索引不打进镜像（体积大且属公开数据），通过卷挂载：
#   docker build -t finsage:1.0.0 .
#   docker run -p 8000:8000 -v %cd%/corpus:/app/corpus -v %cd%/index:/app/index \
#       -e INDEX_PATH=/app/index/store_5y.json finsage:1.0.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FINSAGE_LOG_JSON=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    CORPUS_DIR=/app/corpus \
    INDEX_PATH=/app/index/store.json

WORKDIR /app

# 先装依赖，利用 Docker 层缓存
COPY pyproject.toml README.md ./
COPY finsage ./finsage
RUN pip install --upgrade pip && pip install ".[api,llm]" && pip install uvicorn[standard]

COPY eval ./eval
COPY scripts ./scripts

# 非 root 用户运行
RUN useradd -m -u 10001 finsage && mkdir -p /app/index /app/corpus /app/data \
    && chown -R finsage:finsage /app
USER finsage

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status==200 else 1)"

CMD ["uvicorn", "finsage.api:app", "--host", "0.0.0.0", "--port", "8000"]
