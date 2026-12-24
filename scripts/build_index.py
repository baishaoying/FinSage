"""一键建索引：把 corpus/ 下所有 PDF/Markdown 导入并保存索引。

用法：
    python scripts/build_index.py --dir corpus --out index/store.json
    python scripts/build_index.py --cache /tmp/finsage_chunks_5y.json --out index/store_5y.json
    python scripts/build_index.py --dir sample_data --out index/demo.json

--cache 指向 validate_extraction.py 生成的切片缓存（{"chunks": [...]}），
命中后直接复用已解析切片，跳过重复的 PDF 解析。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finsage.graph import FinSageEngine
from finsage.models import Chunk


def _load_cache(path: Path) -> list[Chunk]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Chunk(**c) for c in data.get("chunks", [])]


def main() -> None:
    ap = argparse.ArgumentParser(description="构建 FinSage 检索索引")
    ap.add_argument("--dir", default="corpus", help="语料目录")
    ap.add_argument("--cache", default="", help="切片缓存 JSON（命中则跳过解析）")
    ap.add_argument("--out", default="index/store.json", help="索引输出路径")
    args = ap.parse_args()

    engine = FinSageEngine()
    if args.cache and Path(args.cache).exists():
        chunks = _load_cache(Path(args.cache))
        engine._merge_chunks(chunks)
        print(f"从缓存载入 {len(chunks)} 个切片：{args.cache}")
    else:
        d = Path(args.dir)
        files = [p for p in d.rglob("*") if p.suffix.lower() in (".pdf", ".md", ".txt")] if d.exists() else []
        if not files:
            print(f"未在 {args.dir} 找到 PDF/Markdown，试试 --dir sample_data")
            return
        for f in files:
            chunks = engine.ingest_file(f)
            print(f"导入 {f.name}: {len(chunks)} 个切片")
    out = engine.save_index(args.out)
    docs = len({c.source for c in engine.chunks})
    print(f"索引已保存：{out}（共 {docs} 份文档 / {len(engine.chunks)} 个切片）")


if __name__ == "__main__":
    main()
