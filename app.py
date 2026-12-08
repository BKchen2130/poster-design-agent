"""
app.py —— 海报 Agent 的界面（本地网页）

运行：
    python app.py              # 自动在浏览器打开 http://127.0.0.1:7860
    python app.py --port 8000  # 换端口
    python app.py --no-browser # 不自动打开浏览器

只在本机（127.0.0.1）提供服务，别人访问不到。关掉终端窗口即退出。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from urllib.parse import urlsplit
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

import poster_agent as pa
import poster_rag_tools as prt
import rag_core as rc

WEB_DIR = rc.PROJECT_DIR / "web"
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 45 * 1024 * 1024   # base64 后的图片上限


def ok(data: Any = None, **kw):
    payload = data if isinstance(data, dict) else {}
    payload.update(kw)
    return jsonify(payload)


def fail(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


@app.errorhandler(rc.SetupError)
def _setup_error(exc):
    return fail(str(exc))


@app.errorhandler(Exception)
def _any_error(e):  # 所有未处理的错误都变成界面能显示的中文提示
    if hasattr(e, "code") and isinstance(getattr(e, "code"), int) and e.code < 500:
        return jsonify({"error": str(e)}), e.code
    app.logger.exception(e)
    return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


def body() -> Dict[str, Any]:
    return request.get_json(silent=True) or {}


# ---------------------------------------------------------------------------
# 页面与文件
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/files/<kind>/<name>")
def files(kind: str, name: str):
    if kind not in ("uploads", "generated") or not re.fullmatch(r"[\w.-]+", name):
        abort(404)
    return send_from_directory(pa.WORK_DIR / kind, name)


@app.get("/asset/<path:rel>")
def asset(rel: str):
    """参考库里的海报图片：只允许 datasets/ 下的图片文件。"""
    p = rc.abs_from_project(rel).resolve()
    root = (rc.PROJECT_DIR / "datasets").resolve()
    if root not in p.parents or p.suffix.lower() not in rc.IMAGE_EXTS or not p.is_file():
        abort(404)
    return send_file(p)


# ---------------------------------------------------------------------------
# 状态与设置
# ---------------------------------------------------------------------------
SETTINGS = [
    # key, 默认值, 是否密钥
    ("OPENAI_API_KEY", "", True), ("OPENAI_BASE_URL", "", False),
    ("VISION_MODEL", "gpt-4o-mini", False), ("CHAT_MODEL", "gpt-4o-mini", False),
    ("TEXT_EMBED_MODEL", "text-embedding-3-small", False), ("EMBED_BATCH", "10", False),
    ("IMAGE_EMBED_MODEL", "OFA-Sys/chinese-clip-vit-base-patch16", False), ("HF_ENDPOINT", "", False),
    ("IMAGE_GEN_PROVIDER", "auto", False), ("OPENAI_IMAGE_MODEL", "gpt-image-2.5-flare", False),
    ("OPENROUTER_IMAGE_MODEL", "google/gemini-2.5-flash-image", False),
    ("DASHSCOPE_IMAGE_MODEL", "qwen-image-2.0", False), ("DASHSCOPE_IMAGE_ENDPOINT", "", False),
    ("MIN_SCORE_IMAGE_QUERY", "", False), ("MIN_SCORE_TEXT_QUERY", "", False),
    ("MIN_SCORE_CLIP_TEXT", "", False), ("MIN_SCORE_KNOWLEDGE", "", False),
]
MASK = "••••••"


def mask_key(k: str) -> str:
    return "" if not k else (k[:3] + MASK + k[-4:] if len(k) > 10 else MASK)


def library_stats() -> List[Dict[str, Any]]:
    out = []
    for name in prt.list_libraries():
        try:
            meta = json.loads((rc.INDEX_DIR / name / "meta.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
        out.append({"name": name, "count": meta.get("count", 0), "built_at": meta.get("built_at"),
                    "categories": meta.get("categories", {}), "image_model": meta.get("image_model"),
                    "text_model": meta.get("text_model"), "profiled": meta.get("profiled")})
    return out


def data_libraries() -> List[str]:
    if not rc.POSTER_DATA_DIR.exists():
        return []
    return sorted(p.name for p in rc.POSTER_DATA_DIR.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


@app.get("/api/status")
def status():
    kcount = 0
    if pa.knowledge_ready():
        try:
            kcount = json.loads((rc.KNOWLEDGE_INDEX_DIR / "meta.json").read_text(encoding="utf-8")).get("count", 0)
        except Exception:  # noqa: BLE001
            pass
    return ok(has_key=pa.has_key(), base_url=pa.cfg("OPENAI_BASE_URL", ""), chat_model=pa.chat_model(),
              missing_packages=rc.missing_packages(), install_command=rc.install_command(),
              vision_model=rc.VISION_MODEL, image_provider=pa.resolve_provider(None),
              libraries=library_stats(), data_libraries=data_libraries(), knowledge=kcount,
              aspects=list(pa.CANVAS), temperatures=rc.TEMPERATURE_LABELS,
              brief_fields=[{"key": k, "label": v} for k, v in pa.BRIEF_FIELDS])


@app.get("/api/settings")
def get_settings():
    vals = {}
    for key, default, secret in SETTINGS:
        v = rc.env(key, "") or ""
        vals[key] = mask_key(v) if secret else (v or default)
    return ok(values=vals, has_key=pa.has_key())


def write_env(values: Dict[str, str]) -> None:
    path = rc.PROJECT_DIR / ".env"
    managed = {k for k, _, _ in SETTINGS}
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    kept, skipping = [], False
    for line in lines:
        if line.strip() == "# ===== 以下由界面「设置」保存 =====":
            skipping = True
            continue
        if skipping:
            continue
        m = re.match(r"\s*([A-Z_]+)\s*=", line)
        if m and m.group(1) in managed:
            continue
        kept.append(line)
    while kept and not kept[-1].strip():
        kept.pop()
    block = ["", "# ===== 以下由界面「设置」保存 ====="] + [f"{k}={v}" for k, v in values.items() if v]
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write("\n".join(kept + block) + "\n")


def apply_env(values: Dict[str, str]) -> None:
    """把新设置写进环境变量，并刷新各模块里缓存的值 —— 不用重启。"""
    old_img_model = rc.IMAGE_EMBED_MODEL
    for k, v in values.items():
        if v:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)
    rc.VISION_MODEL = rc.env("VISION_MODEL", "gpt-4o-mini")
    rc.TEXT_EMBED_MODEL = rc.env("TEXT_EMBED_MODEL", "text-embedding-3-small")
    rc.EMBED_BATCH = int(rc.env("EMBED_BATCH", "10") or 10)
    rc.IMAGE_EMBED_MODEL = rc.env("IMAGE_EMBED_MODEL", "OFA-Sys/chinese-clip-vit-base-patch16")
    rc._LLM_CLIENT = None
    rc._TEXT_EMBEDDER = None
    if rc.IMAGE_EMBED_MODEL != old_img_model:
        rc._IMAGE_EMBEDDER = None
    for name in ("MIN_SCORE_IMAGE_QUERY", "MIN_SCORE_TEXT_QUERY", "MIN_SCORE_CLIP_TEXT", "MIN_SCORE_KNOWLEDGE"):
        try:
            setattr(prt, name, prt._env_float(name))
        except ValueError:
            setattr(prt, name, None)


@app.post("/api/settings")
def save_settings():
    incoming = body().get("values", {})
    if not isinstance(incoming, dict):
        return fail("设置格式错误")
    values: Dict[str, str] = {}
    for key, default, secret in SETTINGS:
        v = str(incoming.get(key, "") or "").strip()
        if any(c in v for c in ("\r", "\n", "\x00")):
            return fail(f"{key} 只能填一行")
        if secret and (MASK in v):
            v = rc.env(key, "") or ""          # 没改密钥就保留原值
        if key.startswith("MIN_SCORE_") and v:
            try:
                float(v)
            except ValueError:
                return fail(f"{key} 必须是数字")
        if key == "EMBED_BATCH" and v and not re.fullmatch(r"[1-9][0-9]{0,4}", v):
            return fail("每批条数必须是正整数")
        values[key] = v
    rc.normalize_router(values)
    def origin(base):
        url = urlsplit(base or "https://api.openai.com/v1")
        return (url.scheme.lower(), url.netloc.lower())
    if MASK in str(incoming.get("OPENAI_API_KEY", "")) and (
            origin(values["OPENAI_BASE_URL"]) != origin(rc.env("OPENAI_BASE_URL")) or
            values["DASHSCOPE_IMAGE_ENDPOINT"] != rc.env("DASHSCOPE_IMAGE_ENDPOINT", "")):
        return fail("接口服务已变化，请填写新服务对应的 API Key。")
    write_env(values)
    apply_env(values)
    return ok(saved=True, has_key=pa.has_key())


# ---------------------------------------------------------------------------
# 参考图：上传 / 解构
# ---------------------------------------------------------------------------
@app.post("/api/upload")
def upload():
    d = body()
    kind = "generated" if d.get("kind") == "background" else "uploads"
    try:
        return ok(pa.save_upload(str(d.get("name", "")), str(d.get("data", "")), kind))
    except ValueError as e:
        return fail(str(e))


@app.post("/api/deconstruct")
def deconstruct():
    try:
        return ok(pa.deconstruct(str(body().get("id", ""))))
    except ValueError as e:
        return fail(str(e))


# ---------------------------------------------------------------------------
# 参考库：浏览 / 检索 / 知识
# ---------------------------------------------------------------------------
@app.get("/api/library")
def library():
    name = request.args.get("library") or (prt.list_libraries() or [""])[0]
    if not name:
        return ok(records=[], meta={}, library="")
    try:
        lib = prt.load_library(name)
    except FileNotFoundError as e:
        return fail(str(e), 404)
    recs = [{"id": r["id"], "file": r["file"], "url": "/asset/" + r["asset_path"], "category": r["category"],
             "aspect": r["aspect"], "temperature": r["temperature"], "title": r.get("title", ""),
             "出处": prt._source_line(r), "palette": [c["hex"] for c in r.get("palette", [])[:5]],
             "profile": r.get("profile", {})} for r in lib["records"]]
    return ok(records=recs, meta=lib["meta"], library=name)


@app.post("/api/search")
def search():
    d = body()
    ref = pa.upload_path(str(d.get("ref_id", ""))) if d.get("ref_id") else None
    if not d.get("query_text") and not ref:
        return fail("请输入文字，或选择一张参考图")
    try:
        res = prt.search_poster_library(query_text=d.get("query_text") or None,
                                        query_image_path=str(ref) if ref else None,
                                        library=d.get("library") or None, category=d.get("category") or None,
                                        aspect=d.get("aspect") or None, temperature=d.get("temperature") or None,
                                        top_k=int(d.get("top_k") or 6))
    except (FileNotFoundError, ValueError) as e:
        return fail(str(e))
    for r in res.get("results", []):
        r["url"] = "/asset/" + r["asset_path"]
    return ok(res)


@app.post("/api/knowledge")
def knowledge():
    d = body()
    try:
        return ok(prt.search_design_knowledge(str(d.get("query", "")), top_k=int(d.get("top_k") or 3)))
    except (FileNotFoundError, ValueError) as e:
        return fail(str(e))


# ---------------------------------------------------------------------------
# 生成 / 改稿 / 对话
# ---------------------------------------------------------------------------
@app.post("/api/generate")
def generate():
    d = body()
    state = d.get("state") or {}
    try:
        poster = pa.generate_poster(state, d.get("provider") or None, str(d.get("notes", "")))
    except pa.GateError as e:
        return fail(str(e))
    return ok(poster=poster)


@app.post("/api/background")
def background():
    d = body()
    if not (d.get("poster") or {}).get("elements"):
        return fail("还没有海报")
    return ok(poster=pa.regenerate_background(d["poster"], d.get("state") or {}, d.get("provider") or None,
                                              str(d.get("notes", ""))))


@app.post("/api/edit")
def edit():
    d = body()
    if not pa.has_key():
        return fail("一句话改稿需要大模型，请先在「设置」里填写 API Key。也可以直接在画布上拖动、在右侧属性面板修改。")
    try:
        return ok(poster=pa.edit_poster(d.get("poster") or {}, str(d.get("instruction", ""))))
    except ValueError as e:
        return fail(str(e))


@app.post("/api/chat")
def chat():
    d = body()
    text = str(d.get("text", "")).strip()
    if not text:
        return fail("请输入内容")
    if not pa.has_key():
        return fail("对话需要大模型，请先在「设置」里填写 API Key。")
    state = d.get("state") or {}
    res = pa.run_agent_turn(text, d.get("history") or [], state)
    return ok(reply=res["reply"], steps=res["steps"], history=res["history"], state=res["state"])


# ---------------------------------------------------------------------------
# 建库 / 测评任务（在后台跑命令行脚本，界面轮询日志）
# ---------------------------------------------------------------------------
JOBS: Dict[str, Dict[str, Any]] = {}
JOB_LOCK = threading.Lock()
JOB_KINDS = {
    "environment": ("检查建库环境", ["build_poster_index.py", "--check-env"], False),
    "check": ("检查文件夹和 CSV", ["build_poster_index.py", "--dry-run"], True),
    "trial": ("试跑 5 张", ["build_poster_index.py", "--limit", "5"], True),
    "build": ("正式建库", ["build_poster_index.py"], True),
    "build_local": ("仅本地建库（不用 Key）", ["build_poster_index.py", "--no-llm", "--no-text-vec"], True),
    "knowledge": ("建设计知识库", ["build_knowledge_index.py"], False),
    "evaluate": ("测评示例 Hit@1", ["poster_rag_tools.py", "evaluate", "test_queries.csv", "--top-k", "1"], False),
}


def _run_job(job: Dict[str, Any], cmd: List[str]) -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    try:
        proc = subprocess.Popen(cmd, cwd=rc.PROJECT_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        job["pid"] = proc.pid
        for raw in iter(proc.stdout.readline, b""):
            job["log"].append(raw.decode("utf-8", "replace").rstrip("\n"))
        proc.wait()
        job["returncode"] = proc.returncode
        job["status"] = "done" if proc.returncode == 0 else "failed"
    except Exception as e:  # noqa: BLE001
        job["log"].append(f"✗ 启动失败：{e}")
        job["status"] = "failed"
    finally:
        job["ended"] = time.time()
        prt.reload_indexes()            # 建完库让正在运行的界面读到新索引


@app.post("/api/jobs")
def start_job():
    d = body()
    kind = d.get("kind")
    if kind not in JOB_KINDS:
        return fail("未知任务")
    with JOB_LOCK:
        if any(j["status"] == "running" for j in JOBS.values()):
            return fail("已有任务在运行，请等它结束", 409)
        label, args, needs_lib = JOB_KINDS[kind]
        cmd = [sys.executable, *args]
        if needs_lib:
            lib = str(d.get("library") or "mine")
            if not re.fullmatch(r"[\w一-鿿-]{1,40}", lib):
                return fail("库名只能包含字母、数字、中文、下划线或短横线")
            cmd += ["--library", lib]
            if kind == "build" and str(d.get("workers", "")).isdigit():
                cmd += ["--workers", str(max(1, min(8, int(d["workers"]))))]
        job = {"id": uuid.uuid4().hex[:8], "kind": kind, "label": label, "status": "running",
               "log": [f"$ python {' '.join(cmd[1:])}"], "started": time.time(), "ended": None}
        JOBS[job["id"]] = job
    threading.Thread(target=_run_job, args=(job, cmd), daemon=True).start()
    return ok(job={k: v for k, v in job.items() if k != "log"})


@app.get("/api/jobs/<jid>")
def job_status(jid: str):
    job = JOBS.get(jid)
    if not job:
        return fail("任务不存在", 404)
    since = int(request.args.get("since", 0) or 0)
    return ok(id=jid, status=job["status"], label=job["label"], lines=job["log"][since:], total=len(job["log"]))


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------
def free_port(start: int) -> int:
    for port in range(start, start + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("找不到可用端口")


def main() -> None:
    ap = argparse.ArgumentParser(description="海报 Agent 界面")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    for d in (pa.UPLOAD_DIR, pa.GEN_DIR):
        d.mkdir(parents=True, exist_ok=True)
    port = free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    print(f"\n  海报 Agent 已启动：{url}\n  （浏览器没有自动打开的话，手动复制这个地址打开；关闭这个窗口即可退出）\n")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
