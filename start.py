#!/usr/bin/env python3
"""FinSage 一键启动器：准备环境 -> 修复配置 -> 检查索引 -> 启动服务 -> 打开浏览器。

用法：
    python start.py                  # 自动准备并启动（默认 http://127.0.0.1:8000）
    python start.py --port 9000      # 指定端口（被占用时自动顺延）
    python start.py --no-browser     # 不自动打开浏览器
    python start.py --reindex        # 启动前重建索引
    python start.py --check          # 只做环境自检，不启动服务
    python start.py --no-install     # 缺少依赖时不自动安装，直接报错

Windows 可直接双击 start.bat，macOS / Linux 运行 ./start.sh。
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
DEFAULT_INDEX_REL = "./index/store_5y.json"
INDEX_CANDIDATES = ("store_5y.json", "store_74.json", "store.json")
CORE_MODULES = ("fastapi", "uvicorn", "pdfplumber", "pydantic")
LLM_MODULES = ("openai", "langgraph")


def _info(msg: str) -> None:
    print(f"[FinSage] {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"[FinSage] 警告：{msg}", flush=True)


def _fail(msg: str) -> None:
    print(f"[FinSage] 错误：{msg}", flush=True)


# ---------------------------------------------------------------- 参数 / 环境文件

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="FinSage 一键启动器")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    ap.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000，被占用自动顺延）")
    ap.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    ap.add_argument("--reindex", action="store_true", help="启动前重建索引")
    ap.add_argument("--check", action="store_true", help="只做环境自检，不启动服务")
    ap.add_argument("--no-install", action="store_true", help="缺少依赖时不自动安装")
    return ap.parse_args(argv)


def _read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def _set_env_value(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=.*$", re.M)
    line = f"{key}={value}"
    if pattern.search(text):
        return pattern.sub(lambda _m: line, text, count=1)
    if text and not text.endswith("\n"):
        text += "\n"
    return text + line + "\n"


def ensure_env(root: Path) -> list[str]:
    """确保 .env 存在且不会把检索配置成不可用；返回改动说明列表。"""
    env_path = root / ".env"
    messages: list[str] = []
    if not env_path.exists():
        example = root / ".env.example"
        text = example.read_text(encoding="utf-8") if example.exists() else "# FinSage 本地配置（由启动器生成）\n"
        text = _set_env_value(text, "INDEX_PATH", DEFAULT_INDEX_REL)
        text = _set_env_value(text, "EMBEDDING_BACKEND", "hash")
        env_path.write_text(text, encoding="utf-8")
        messages.append(
            f"已生成 {env_path.name}（INDEX_PATH={DEFAULT_INDEX_REL}、EMBEDDING_BACKEND=hash）；"
            "如需 LLM 问答请填写 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL"
        )
        return messages
    values = _read_env(env_path)
    # 填了 LLM Key 时 auto 会切到 API embedding，而部分平台没有 embedding 接口，固定用 hash
    if values.get("EMBEDDING_BACKEND", "auto").strip().lower() == "auto" and values.get("LLM_API_KEY", "").strip():
        shutil.copyfile(env_path, env_path.with_name(".env.bak"))
        env_path.write_text(
            _set_env_value(env_path.read_text(encoding="utf-8"), "EMBEDDING_BACKEND", "hash"), encoding="utf-8"
        )
        messages.append("已自动把 EMBEDDING_BACKEND 改为 hash（避免调用平台不可用的 embedding 接口），原文件备份为 .env.bak")
    return messages


def set_env_key(root: Path, key: str, value: str) -> bool:
    """修改 .env 中某个键；改动前备份为 .env.bak。返回是否发生改动。"""
    env_path = root / ".env"
    if not env_path.exists():
        env_path.write_text(f"{key}={value}\n", encoding="utf-8")
        return True
    if _read_env(env_path).get(key) == value:
        return False
    shutil.copyfile(env_path, env_path.with_name(".env.bak"))
    env_path.write_text(_set_env_value(env_path.read_text(encoding="utf-8"), key, value), encoding="utf-8")
    return True


# ---------------------------------------------------------------- 索引 / 依赖 / 端口

def resolve_index(root: Path, env: dict[str, str] | None = None) -> tuple[Path | None, str]:
    """返回 (存在的索引绝对路径或 None, 应写入 .env 的相对路径)。"""
    values = env if env is not None else _read_env(root / ".env")
    raw = (values.get("INDEX_PATH") or "./index/store.json").strip() or "./index/store.json"
    cand = Path(raw)
    cand = cand if cand.is_absolute() else root / cand
    if cand.is_file():
        return cand.resolve(), raw
    for name in INDEX_CANDIDATES:
        alt = root / "index" / name
        if alt.is_file():
            return alt.resolve(), f"./index/{name}"
    return None, raw


def build_index(root: Path, out_rel: str) -> bool:
    """调用 scripts/build_index.py 从 corpus/ 构建索引。"""
    script = root / "scripts" / "build_index.py"
    corpus = root / "corpus"
    if not script.is_file() or not corpus.is_dir():
        return False
    if not any(corpus.glob("*.pdf")):
        return False
    out = Path(out_rel)
    out = out if out.is_absolute() else root / out
    _info(f"未找到索引，正在从 corpus 构建（首次约 1 分钟）：{out_rel}")
    cmd = [sys.executable, str(script), "--dir", str(corpus), "--out", str(out)]
    return subprocess.call(cmd, cwd=str(root)) == 0


def missing_modules(names: tuple[str, ...]) -> list[str]:
    return [n for n in names if importlib.util.find_spec(n) is None]


def _in_venv() -> bool:
    return sys.prefix != sys.base_prefix or bool(os.environ.get("VIRTUAL_ENV"))


def _venv_python() -> Path | None:
    for rel in ("Scripts/python.exe", "bin/python"):
        p = VENV_DIR / rel
        if p.is_file():
            return p
    return None


def _create_venv() -> bool:
    _info(f"未检测到可用依赖，正在创建项目虚拟环境 {VENV_DIR} ...")
    try:
        import venv

        venv.create(VENV_DIR, with_pip=True)
    except Exception as exc:  # noqa: BLE001 - 启动器需要把失败原因完整告诉用户
        _fail(f"创建虚拟环境失败：{exc}")
        return False
    return _venv_python() is not None


def install_deps(extras: str, root: Path = ROOT, index_url: str = "") -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "-e", f".[{extras}]"]
    label = f".[{extras}]"
    if index_url:
        cmd += ["--index-url", index_url]
        label += f"（源：{index_url}）"
    _info(f"正在安装依赖：pip install -e {label}（首次可能需要几分钟）")
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    return subprocess.call(cmd, cwd=str(root), env=env) == 0


def install_with_fallback(extras: str, root: Path = ROOT) -> bool:
    """先用本机 pip 配置的源，失败后回退到官方 PyPI（部分镜像/代理会 SSL 握手失败）。"""
    if install_deps(extras, root):
        return True
    _warn("默认源安装失败，改用官方 PyPI 源重试 ...")
    if install_deps(extras, root, index_url="https://pypi.org/simple"):
        return True
    _warn("官方源安装也失败，请检查网络后手动执行：pip install -e \".[api]\"")
    return False


def find_free_port(host: str, start: int = 8000, tries: int = 50) -> int:
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((bind_host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"在 {start}-{start + tries - 1} 范围内没有可用端口")


# ---------------------------------------------------------------- 启动 / 自检

def wait_ready(url: str, proc: subprocess.Popen, timeout: float = 90.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:  # noqa: S310 - 固定本机地址
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    return False


def launch(args: argparse.Namespace) -> int:
    host = args.host
    try:
        port = find_free_port(host, args.port)
    except RuntimeError as exc:
        _fail(str(exc))
        return 1
    if port != args.port:
        _warn(f"端口 {args.port} 已被占用，改用 {port}")
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    base = f"http://{probe_host}:{port}"
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    cmd = [sys.executable, "-m", "uvicorn", "finsage.api:app", "--host", host, "--port", str(port)]
    _info(f"正在启动 FinSage 服务：{base}")
    _info("首次加载索引约需 5-10 秒，请稍候 ...")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    try:
        if wait_ready(base + "/health", proc):
            _info(f"服务已就绪：{base}")
            _info(f"  对话页   {base}/")
            _info(f"  评测看板 {base}/?view=evals")
            _info(f"  运维看板 {base}/?view=ops")
            _info("按 Ctrl+C 停止服务")
            if not args.no_browser:
                try:
                    webbrowser.open(base + "/")
                except Exception:  # noqa: BLE001 - 无桌面环境时忽略
                    pass
        elif proc.poll() is not None:
            _fail(f"服务启动失败（退出码 {proc.returncode}），请查看上方日志")
            return proc.returncode or 1
        else:
            _warn(f"等待服务就绪超时，服务可能仍在启动，请手动打开 {base}")
        return proc.wait()
    except KeyboardInterrupt:
        _info("正在停止服务 ...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


def run_check(args: argparse.Namespace) -> int:
    ok = True
    _info(f"Python {sys.version.split()[0]}（{sys.executable}）")
    if sys.version_info < (3, 10):
        _fail("需要 Python 3.10 及以上")
        ok = False
    elif sys.version_info >= (3, 14):
        _warn("当前 Python 3.14 较新，个别依赖可能缺少预编译轮子；如安装失败请改用 3.10-3.13")
    core_missing = missing_modules(CORE_MODULES)
    if core_missing:
        _warn("缺少核心依赖：" + ", ".join(core_missing) + "（首次运行 start.py 会自动安装）")
        ok = False
    else:
        _info("核心依赖：已安装")
    env_path = ROOT / ".env"
    values = _read_env(env_path)
    if not env_path.exists():
        _warn(".env 不存在（首次运行 start.py 会自动生成）")
    if values.get("LLM_API_KEY") or os.getenv("LLM_API_KEY"):
        miss = missing_modules(LLM_MODULES)
        if miss:
            _warn("已配置 LLM Key 但缺少：" + ", ".join(miss) + "（将以抽取式模式启动）")
        else:
            _info(f"LLM：已配置（{values.get('LLM_MODEL') or os.getenv('LLM_MODEL', '')}）")
    else:
        _info("LLM：未配置，使用抽取式问答（无需 Key）")
    idx_path, idx_rel = resolve_index(ROOT, values)
    if idx_path is None:
        corpus_ok = (ROOT / "corpus").is_dir() and any((ROOT / "corpus").glob("*.pdf"))
        if corpus_ok:
            _warn(f"索引不存在：{idx_rel}（首次启动会自动从 corpus 构建）")
        else:
            _warn(f"索引不存在：{idx_rel}，且 corpus/ 下没有 PDF，无法自动构建")
            ok = False
    else:
        size_mb = idx_path.stat().st_size / 1e6
        _info(f"索引：{idx_rel}（{size_mb:.1f} MB）")
        if idx_rel != (values.get("INDEX_PATH") or "./index/store.json").strip():
            _warn(f".env 中 INDEX_PATH 与实际可用索引不一致，启动时会自动修正为 {idx_rel}")
    try:
        port = find_free_port(args.host, args.port)
        suffix = f"（{args.port} 被占用，将顺延）" if port != args.port else ""
        _info(f"端口：{port} 可用{suffix}")
    except RuntimeError as exc:
        _warn(str(exc))
        ok = False
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(ROOT)
    if sys.version_info < (3, 10):
        _fail(f"需要 Python 3.10 及以上，当前 {sys.version.split()[0]}")
        return 1
    if args.check:
        return run_check(args)

    values = _read_env(ROOT / ".env")
    has_llm_key = bool(values.get("LLM_API_KEY") or os.getenv("LLM_API_KEY"))
    core_missing = missing_modules(CORE_MODULES)
    if core_missing:
        if args.no_install:
            _fail("缺少核心依赖：" + ", ".join(core_missing) + "（已指定 --no-install）")
            return 1
        if not _in_venv():
            vp = _venv_python()
            if vp is None:
                if not _create_venv():
                    return 1
                vp = _venv_python()
            if vp is None:
                _fail("虚拟环境创建后仍未找到 Python 解释器")
                return 1
            _info("使用项目虚拟环境重新启动 ...")
            return subprocess.call([str(vp), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=str(ROOT))
        extras = "api,llm" if has_llm_key else "api"
        installed = install_with_fallback(extras)
        if not installed and extras != "api":
            _warn("安装 llm 依赖失败，改为只安装核心依赖（仍可用抽取式问答）")
            installed = install_with_fallback("api")
        if not installed and missing_modules(CORE_MODULES):
            _fail("依赖安装失败，请检查网络后手动执行：pip install -e \".[api]\"")
            return 1
        still = missing_modules(CORE_MODULES)
        if still:
            _fail("仍缺少核心依赖：" + ", ".join(still))
            return 1
    elif has_llm_key and missing_modules(LLM_MODULES):
        _warn("已配置 LLM Key 但未安装 llm 依赖（openai / langgraph），将以抽取式模式启动；需要 LLM 时执行：pip install -e \".[llm]\"")

    for msg in ensure_env(ROOT):
        _info(msg)

    values = _read_env(ROOT / ".env")
    idx_path, idx_rel = resolve_index(ROOT, values)
    if args.reindex or idx_path is None:
        if build_index(ROOT, idx_rel):
            values = _read_env(ROOT / ".env")
            idx_path, idx_rel = resolve_index(ROOT, values)
        elif idx_path is None:
            _fail(f"未找到索引文件（{idx_rel}），且无法自动构建：需要 corpus/ 下有 PDF 与 scripts/build_index.py")
            return 1
        elif args.reindex:
            _warn("索引重建失败，继续使用现有索引")
    if idx_path is None:
        _fail(f"索引文件不存在：{idx_rel}")
        return 1
    if set_env_key(ROOT, "INDEX_PATH", idx_rel):
        _info(f"已把 .env 的 INDEX_PATH 修正为 {idx_rel}（原文件备份为 .env.bak）")
    return launch(args)


if __name__ == "__main__":
    sys.exit(main())
