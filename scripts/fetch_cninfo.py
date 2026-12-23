"""巨潮资讯网（cninfo）公告获取脚本。

只下载公开公告 PDF 到本地 corpus/ 目录（已被 .gitignore 忽略，不进仓库）。
用法：
    python scripts/fetch_cninfo.py --keyword "贵州茅台 2025年年度报告摘要" --year 2026 --out corpus
    python scripts/fetch_cninfo.py --stock 600519 --keyword "年度报告摘要" --year 2026 --limit 5

注意：--year 指「公告披露年份」而不是报告年度；2025 年年度报告通常在 2026 年披露，需填 2026。
说明：巨潮资讯网接口可能调整，若失效请替换为官方最新接口或使用其开放数据服务。
本脚本仅用于获取公开信息，请遵守网站 Terms 与 robots 约定。
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_SEARCH_URL = "http://www.cninfo.com.cn/new/information/topSearch/query"
CNINFO_PDF = "http://static.cninfo.com.cn/"
_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
    "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
}


def resolve_stock(stock: str) -> str:
    """把 6 位证券代码解析为公告接口要求的 'code,orgId' 形式。"""
    code = (stock or "").strip()
    if not code or "," in code:
        return code
    try:
        req = urllib.request.Request(
            CNINFO_SEARCH_URL,
            data=urllib.parse.urlencode({"keyWord": code, "maxNum": "10"}).encode("utf-8"),
            headers={"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn/"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        for it in items:
            if it.get("code") == code and it.get("orgId"):
                return f"{code},{it['orgId']}"
    except Exception as exc:  # 解析失败时退回原值，由后续查询报错
        print("证券代码解析失败，按原值查询:", code, exc)
    return code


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
        "stock": resolve_stock(stock),
        "searchkey": keyword,
        "seDate": f"{year}-01-01~{year}-12-31",
        "isHLtitle": "false",
    }).encode("utf-8")
    req = urllib.request.Request(CNINFO_QUERY_URL, data=data, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    anns = payload.get("announcements") or []
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for a in anns:
        title = _safe_filename(a.get("announcementTitle") or "公告")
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


def _safe_filename(title: str) -> str:
    """去掉接口返回的高亮标签与 Windows 文件名非法字符。"""
    title = re.sub(r"<[^>]+>", "", title)
    title = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", title).strip()
    return title or "公告"


def main() -> None:
    ap = argparse.ArgumentParser(description="从巨潮资讯网获取公开公告 PDF")
    ap.add_argument("--stock", default="", help="证券代码，如 600519（自动解析 orgId）；留空按关键词全市场搜索")
    ap.add_argument("--keyword", default="年度报告")
    ap.add_argument("--year", default="2025", help="公告披露年份（seDate 年份）：2025 年年报通常在 2026 年披露，需填 2026")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--out", default="corpus")
    args = ap.parse_args()
    paths = fetch_announcements(args.stock, args.keyword, args.year, args.limit, args.out)
    print(f"共下载 {len(paths)} 份公告到 {args.out}/")


if __name__ == "__main__":
    main()
