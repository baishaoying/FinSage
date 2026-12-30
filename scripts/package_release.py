"""把项目打包成发布 zip：排除 .git / .env / 虚拟环境 / 缓存与构建产物。

用法：
    python scripts/package_release.py                 # 完整包（含 corpus / index / eval 报告）
    python scripts/package_release.py --exclude-data  # 仅源码与文档（体积小，便于邮件发送）
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist", "logs", "node_modules", "finsage.egg-info"}
EXCLUDE_NAMES = {".env", ".env.local", ".env.bak", "credentials.json", "llm_settings.json"}
EXCLUDE_SUFFIX = (".pyc", ".pyo", ".log", ".zip")


def _version() -> str:
    text = (ROOT / "finsage" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r"__version__\s*=\s*[\"']([^\"']+)[\"']", text)
    return m.group(1) if m else "0.0.0"


def build_zip(out: Path, include_venv: bool = False, exclude_data: bool = False) -> tuple[int, int]:
    """返回 (文件数, 原始字节数)。"""
    skip_dirs = set(EXCLUDE_DIRS)
    if not include_venv:
        skip_dirs |= {".venv", "venv", "env"}
    if exclude_data:
        skip_dirs |= {"corpus", "index", "data"}
    count = 0
    raw = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for fn in filenames:
                if fn in EXCLUDE_NAMES or fn.endswith(EXCLUDE_SUFFIX):
                    continue
                p = Path(dirpath) / fn
                arc = "FinSage/" + p.relative_to(ROOT).as_posix()
                zf.write(p, arc)
                count += 1
                raw += p.stat().st_size
    return count, raw


def main() -> None:
    ap = argparse.ArgumentParser(description="打包 FinSage 发布 zip")
    ap.add_argument("--out", default="", help="输出路径（默认上级目录 FinSage_v<版本>_<日期>.zip）")
    ap.add_argument("--include-venv", action="store_true", help="包含 .venv（默认排除）")
    ap.add_argument("--exclude-data", action="store_true", help="排除 corpus / index / data（仅源码）")
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT.parent / f"FinSage_v{_version()}_{dt.date.today():%Y%m%d}.zip"
    count, raw = build_zip(out, include_venv=args.include_venv, exclude_data=args.exclude_data)
    print(f"已生成：{out}")
    print(f"文件数：{count}，原始 {raw / 1e6:.1f} MB，压缩后 {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
