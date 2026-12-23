"""FastAPI 服务：文件上传导入 + SSE 流式问答（可选依赖 fastapi/uvicorn）。

启动：
    uvicorn finsage.api:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import settings
from .graph import FinSageEngine

_engine: FinSageEngine | None = None


def get_engine() -> FinSageEngine:
    global _engine
    if _engine is None:
        _engine = FinSageEngine.load_index() if settings.index_path.exists() else FinSageEngine()
    return _engine


def create_app():
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    app = FastAPI(title="FinSage · 中文财报问答", version="0.1.0")

    class QueryReq(BaseModel):
        question: str
        stream: bool = False

    @app.get("/health")
    def health():
        return {"ok": True, "chunks": len(get_engine().chunks)}

    @app.post("/ingest")
    async def ingest(file: UploadFile = File(...)):
        name = Path(file.filename or "upload").name
        dest = settings.corpus_dir
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / name
        path.write_bytes(await file.read())
        chunks = get_engine().ingest_file(path)
        get_engine().save_index()
        return {"source": name, "chunks": len(chunks)}

    @app.post("/query")
    def query(req: QueryReq):
        engine = get_engine()
        ans = engine.answer(req.question)
        if req.stream:
            def gen():
                yield f"data: {json.dumps({'answer': ans.text}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'citations': [c.to_dict() for c in ans.citations], 'calculations': ans.calculations}, ensure_ascii=False)}\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream")
        return ans.to_dict()

    return app


app = None
try:
    app = create_app()
except ImportError:
    # 未安装 fastapi 时仍可导入包，调用 API 会给出明确提示
    pass
