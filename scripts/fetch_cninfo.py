"""巨潮资讯网（cninfo）公告获取脚本。

只下载公开公告 PDF 到本地 corpus/ 目录（已被 .gitignore 忽略，不进仓库）。
用法：
    python scripts/fetch_cninfo.py --stock 600519 --year 2025
    python scripts/fetch_cninfo.py --keyword "年度报告" --year 2025 --limit 20

说明：巨潮资讯网接口可能调整，若失效请替换为官方最新接口或使用其开放数据服务。
本脚本仅用于获取公开信息，请遵守网站 Terms 与 robots 约定。
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_PDF = "http://static.cninfo.com.cn/"


def fetch_announcements(
    stock: str = "",
    keyword: str = "年度报告",
    year: str = "2025",
    page_size: int = 30,
    out_dir: str = "corpus",
) -> list[Path]:
    """查询并下载公告 PDF。"""
    data = urllib.parse.urlencode({
        "pageNum": 1,
        "pageSize": page_size,
        "column": "sse",
        "tabName": "fulltext",
        "stock": stock,
        "searchkey": keyword,
        "seDate": f"{year}-01-01~{year}-12-31",
        "isHLtitle": "true",
    }).encode("utf-8")
    req = urllib.request.Request(
        CNINFO_QUERY_URL,
        data=data,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
            "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    anns = payload.get("announcements") or []
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for a in anns:
        title = (a.get("announcementTitle") or "公告").replace("/", "_")
        adj = a.get("adjunctUrl")
        if not adj:
            continue
        url = CNINFO_PDF + adj
        dest = out / f"{title}.pdf"
        try:
            urllib.request.urlretrieve(url, dest)
            saved.append(dest)
            print("已下载:", dest.name)
        except Exception as e:
            print("下载失败:", title, e)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="从巨潮资讯网获取公开公告 PDF")
    ap.add_argument("--stock", default="", help="证券代码，如 600519；留空按关键词全市场搜索")
    ap.add_argument("--keyword", default="年度报告")
    ap.add_argument("--year", default="2025")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--out", default="corpus")
    args = ap.parse_args()
    paths = fetch_announcements(args.stock, args.keyword, args.year, args.limit, args.out)
    print(f"共下载 {len(paths)} 份公告到 {args.out}/")


if __name__ == "__main__":
    main()
