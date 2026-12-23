"""一键建索引：把 corpus/ 下所有 PDF/Markdown 导入并保存索引。

用法：
    python scripts/build_index.py --dir corpus --out index/store.json
    python scripts/build_index.py --dir sample_data --out index/demo.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finsage.graph import FinSageEngine


def main() -> None:
    ap = argparse.ArgumentParser(description="构建 FinSage 检索索引")
    ap.add_argument("--dir", default="corpus", help="语料目录")
    ap.add_argument("--out", default="index/store.json", help="索引输出路径")
    args = ap.parse_args()

    d = Path(args.dir)
    files = [p for p in d.rglob("*") if p.suffix.lower() in (".pdf", ".md", ".txt")] if d.exists() else []
    if not files:
        print(f"未在 {args.dir} 找到 PDF/Markdown，试试 --dir sample_data")
        return
    engine = FinSageEngine()
    for f in files:
        chunks = engine.ingest_file(f)
        print(f"导入 {f.name}: {len(chunks)} 个切片")
    out = engine.save_index(args.out)
    print(f"索引已保存：{out}（共 {len(engine.chunks)} 个切片）")


if __name__ == "__main__":
    main()
