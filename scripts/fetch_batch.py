"""批量下载多家上市公司年度报告摘要（巨潮资讯网公开披露）。

只下载公开公告 PDF 到本地 corpus/（已被 .gitignore 忽略，不进仓库）；
文件名统一为「{公司简称}{报告年度}年年度报告摘要.pdf」，便于多文档/多年份评测按公司简称+年份解析来源。

用法：
    python scripts/fetch_batch.py --year 2026 --out corpus
    python scripts/fetch_batch.py --years 2021,2022,2023,2024 --out corpus
    python scripts/fetch_batch.py --stock 600036:招商银行 --stock 300750:宁德时代 --out corpus

注意：--year 是公告披露年份（2025 年年报在 2026 年披露）；--years 是报告年度列表（如 2021,2022,2023,2024，
脚本自动换算披露年份 = 报告年度 + 1）。脚本只取标题为「{报告年度}年年度报告摘要」的公告，
跳过半年度/季度/英文版/更正/取消等公告；已存在且大于 10KB 的文件直接跳过，可断点续跑。
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_cninfo as cn  # noqa: E402

DEFAULT_COMPANIES: list[tuple[str, str]] = [
    ("600519", "贵州茅台"), ("000333", "美的集团"), ("000858", "五粮液"),
    ("600036", "招商银行"), ("601318", "中国平安"), ("300750", "宁德时代"),
    ("002594", "比亚迪"), ("000651", "格力电器"), ("600887", "伊利股份"),
    ("600276", "恒瑞医药"), ("000002", "万科A"), ("600900", "长江电力"),
    ("601088", "中国神华"), ("603288", "海天味业"), ("601012", "隆基绿能"),
    ("300760", "迈瑞医疗"), ("600030", "中信证券"), ("002352", "顺丰控股"),
    ("600690", "海尔智家"), ("000568", "泸州老窖"), ("601166", "兴业银行"),
    ("600309", "万华化学"), ("000063", "中兴通讯"), ("002415", "海康威视"),
    ("601899", "紫金矿业"), ("600028", "中国石化"), ("601857", "中国石油"),
    ("000001", "平安银行"), ("600104", "上汽集团"), ("601668", "中国建筑"),
    # 扩展名单：银行 / 保险 / 消费 / 医药 / 新能源 / 科技 / 地产 / 资源 / 通信等
    ("601398", "工商银行"), ("601288", "农业银行"), ("601988", "中国银行"),
    ("601939", "建设银行"), ("601328", "交通银行"), ("600016", "民生银行"),
    ("002142", "宁波银行"), ("601601", "中国太保"), ("601628", "中国人寿"),
    ("601336", "新华保险"), ("000538", "云南白药"), ("600436", "片仔癀"),
    ("002304", "洋河股份"), ("000596", "古井贡酒"), ("600809", "山西汾酒"),
    ("000895", "双汇发展"), ("002714", "牧原股份"), ("600438", "通威股份"),
    ("688981", "中芯国际"), ("603501", "韦尔股份"), ("002371", "北方华创"),
    ("300124", "汇川技术"), ("300059", "东方财富"), ("601211", "国泰君安"),
    ("601688", "华泰证券"), ("000776", "广发证券"), ("600048", "保利发展"),
    ("600019", "宝钢股份"), ("603993", "洛阳钼业"), ("601225", "陕西煤业"),
    ("600941", "中国移动"), ("601728", "中国电信"), ("000725", "京东方A"),
    ("002475", "立讯精密"), ("603259", "药明康德"), ("300015", "爱尔眼科"),
    ("000661", "长春高新"), ("002027", "分众传媒"), ("601766", "中国中车"),
    ("600031", "三一重工"), ("002230", "科大讯飞"), ("688111", "金山办公"),
    ("300033", "同花顺"), ("600570", "恒生电子"), ("600585", "海螺水泥"),
]


def query_announcements(stock: str, keyword: str, year: str, page_size: int = 30) -> list[dict]:
    data = urllib.parse.urlencode({
        "pageNum": 1,
        "pageSize": page_size,
        "column": "sse",
        "tabName": "fulltext",
        "stock": cn.resolve_stock(stock),
        "searchkey": keyword,
        "seDate": f"{year}-01-01~{year}-12-31",
        "isHLtitle": "false",
    }).encode("utf-8")
    req = urllib.request.Request(cn.CNINFO_QUERY_URL, data=data, headers=cn._HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = __import__("json").loads(resp.read().decode("utf-8"))
    return payload.get("announcements") or []


def _plain_title(ann: dict) -> str:
    return re.sub(r"<[^>]+>", "", ann.get("announcementTitle") or "").strip()


_CN_DIGITS = {"零": "0", "一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}
_SUMMARY_RE = re.compile(r"年(?:度)?报(?:告)?(?:报告)?\s*[（(]?\s*摘要")


def _normalize_cn_year(text: str) -> str:
    """把标题里的中文数字年份（二零二三）规范成阿拉伯数字（2023）。"""
    return re.sub(r"二零[零一二三四五六七八九]{2}", lambda m: "".join(_CN_DIGITS.get(c, c) for c in m.group(0)), text)


def pick_summary(anns: list[dict], year: str = "2025", short: str = "") -> dict | None:
    """从公告列表中挑出目标年度的年度报告摘要。

    各公司标题格式不统一（「2025年年度报告摘要」「2025年度报告摘要」「XX股份有限公司2025年年度报告摘要」
    「2023年年度报告（摘要）」「二零二三年度业绩公告（年度报告摘要）」），
    这里按标题是否含公司简称/核心名 + 年份 + 摘要标记打分，跳过半年度/季度/英文/更正/关于披露他司公告等。
    """
    bad = ("半年度", "季度", "英文", "更正", "取消", "补充", "已取消", "关于", "摘要（更新")
    key = re.sub(r"(股份|集团|有限公司)$", "", short or "")
    pat = re.compile(rf"{year}\s*年")
    best: tuple[int, dict] | None = None
    for a in anns:
        title = _normalize_cn_year(_plain_title(a))
        if not a.get("adjunctUrl") or not pat.search(title):
            continue
        if not _SUMMARY_RE.search(title):
            continue
        if any(b in title for b in bad):
            continue
        score = 0
        if key and title.startswith(key):
            score += 4
        elif key and key in title:
            score += 2
        if re.search(r"摘要[）)]?$", title):
            score += 1
        if best is None or score > best[0] or (score == best[0] and len(title) < len(_plain_title(best[1]))):
            best = (score, a)
    return best[1] if best else None


def fetch_one(code: str, short: str, year: str, out_dir: Path, retries: int = 2) -> Path | None:
    dest = out_dir / f"{short}{year}年年度报告摘要.pdf"
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"[skip] {short}: 已存在 {dest.name}")
        return dest
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            anns = query_announcements(code, "年度报告", str(int(year) + 1), page_size=50)
            hit = pick_summary(anns, year, short)
            if hit is None:
                print(f"[miss] {short}({code}): 未找到 {year}年年度报告摘要（返回 {len(anns)} 条）")
                return None
            url = cn.CNINFO_PDF + hit["adjunctUrl"]
            urllib.request.urlretrieve(url, dest)
            if dest.stat().st_size < 10_000:
                dest.unlink(missing_ok=True)
                raise RuntimeError("下载文件过小")
            print(f"[ok]   {short}({code}): {dest.name} ({dest.stat().st_size / 1024:.0f} KB)")
            return dest
        except Exception as exc:  # 网络抖动重试
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    print(f"[fail] {short}({code}): {last_err}")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="批量下载上市公司年度报告摘要（公开披露）")
    ap.add_argument("--year", default="2025", help="报告年度（2025 年年报在 2026 年披露）")
    ap.add_argument("--years", default="", help="报告年度列表，逗号分隔（如 2021,2022,2023,2024）；指定后忽略 --year")
    ap.add_argument("--out", default="corpus")
    ap.add_argument("--stock", action="append", default=None, help="自定义 代码:简称，可重复；留空用内置 74 家名单")
    args = ap.parse_args()

    companies = DEFAULT_COMPANIES
    if args.stock:
        companies = []
        for s in args.stock:
            code, _, short = s.partition(":")
            companies.append((code.strip(), (short or code).strip()))
    years = [y.strip() for y in args.years.split(",") if y.strip()] if args.years else [str(args.year)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    missing: list[tuple[str, str]] = []
    for year in years:
        ok = 0
        for code, short in companies:
            if fetch_one(code, short, year, out):
                ok += 1
            else:
                missing.append((year, short))
            time.sleep(0.4)  # 温和请求，避免触发网站限流
        print(f"== {year} 年：{ok}/{len(companies)} 家就绪 ==")
    total = len(companies) * len(years)
    print(f"完成：{total - len(missing)}/{total} 份年报摘要已就绪（{out}/）")
    if missing:
        by_year: dict[str, list[str]] = {}
        for y, s in missing:
            by_year.setdefault(y, []).append(s)
        for y, names in by_year.items():
            print(f"缺失 {y} 年（{len(names)}）：{', '.join(names)}")


if __name__ == "__main__":
    main()
