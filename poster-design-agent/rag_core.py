"""
rag_core.py —— 海报 RAG 库的公共模块

建库脚本（build_poster_index.py / build_knowledge_index.py）和检索工具
（poster_rag_tools.py）都从这里取：
  1. 配置：从环境变量或项目根目录的 .env 读取模型名、API 地址等
  2. 客观特征：用代码算主色（k-means）、画幅、冷暖、明度
  3. 风格档案：调用能看图的大模型，把每张海报解构成固定字段（带缓存）
  4. Embedding：图像向量用 Chinese-CLIP，文本向量用 OpenAI 兼容接口
  5. 索引读写：records.json + *.npy，和课件 Demo 2 一样存在本地

torch / transformers / openai 都是“用到才导入”，
所以只做 --dry-run 检查时不需要装它们。
"""
from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# 0. 配置
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent


def load_dotenv(path: Path = PROJECT_DIR / ".env") -> None:
    """读取项目根目录下的 .env（KEY=VALUE 每行一个）。已存在的环境变量优先。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(" #", 1)[0]          # 允许行尾注释：KEY=value  # 说明
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv()


def env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


ROUTER_BASE = "https://openrouter.ai/api/v1"


def clean_base_url(value: str) -> str:
    """只修正常见的 OpenRouter 根地址/重复路径，保留其他兼容服务的路径。"""
    v = (value or "").strip().strip("`").rstrip("/")
    if re.fullmatch(r"https://openrouter\.ai(?::443)?(?:/api(?:/v1)?|/v1)?(?:/chat/completions|/embeddings|/images|/models)*", v, re.I):
        return ROUTER_BASE
    return v


def normalize_router(values):
    """网页保存与命令行启动共用，避免每张参考图都请求到重复的地址。"""
    base = clean_base_url(values.get("OPENAI_BASE_URL", ""))
    if base != ROUTER_BASE:
        return
    values["OPENAI_BASE_URL"] = base
    for name, default in (("VISION_MODEL", "gpt-4o-mini"), ("CHAT_MODEL", "gpt-4o-mini"),
                          ("TEXT_EMBED_MODEL", "text-embedding-3-small")):
        model = values.get(name) or default
        if "/" not in model and model.startswith(("gpt-", "text-embedding-", "o1-", "o3-", "o4-")):
            values[name] = "openai/" + model


normalize_router(os.environ)


# 目录
POSTER_DATA_DIR = PROJECT_DIR / "datasets" / "posters"          # datasets/posters/<库名>/<类别>/*.jpg
KNOWLEDGE_DATA_DIR = PROJECT_DIR / "datasets" / "design_knowledge"
INDEX_DIR = PROJECT_DIR / "poster_index"                         # poster_index/<库名>/
KNOWLEDGE_INDEX_DIR = INDEX_DIR / "_knowledge"
CACHE_DIR = INDEX_DIR / "_cache"

# 模型（都可以在 .env 里改）
VISION_MODEL = env("VISION_MODEL", "gpt-4o-mini")                       # 看图解构用
TEXT_EMBED_MODEL = env("TEXT_EMBED_MODEL", "text-embedding-3-small")    # 文本向量
TEXT_EMBED_DIM = int(env("TEXT_EMBED_DIM", "0") or 0) or None           # 留空=模型默认维度
EMBED_BATCH = int(env("EMBED_BATCH", "10") or 10)                       # 百炼 text-embedding-v4 每批最多 10 条
IMAGE_EMBED_MODEL = env("IMAGE_EMBED_MODEL", "OFA-Sys/chinese-clip-vit-base-patch16")


class SetupError(RuntimeError):
    """本机缺少依赖或尚未配置密钥。提示可以直接显示给使用者。"""


def install_command() -> str:
    # sys.executable 必须保留虚拟环境的路径，不能对它做 resolve()。
    args = [sys.executable, "-m", "pip", "install", "-r", str(PROJECT_DIR / "requirements.txt")]
    return subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)


def missing_packages(*, api: bool = True, clip: bool = True) -> List[str]:
    names = (["openai"] if api else []) + (["torch", "transformers"] if clip else [])
    return [name for name in names if importlib.util.find_spec(name) is None]


def setup_help(reason: str) -> str:
    return (reason + "\n请在终端运行下面这条命令，安装完成后重新启动程序。\n"
            + install_command() + "\n只想检查样图时，可点「检查文件夹和 CSV」，或在建库命令末尾加 --dry-run。")


def check_runtime(*, api: bool = True, clip: bool = True, key: bool = True) -> None:
    """检查选定路径的 Python 依赖。不会请求 API 或下载模型。"""
    missing = missing_packages(api=api, clip=clip)
    if missing:
        raise SetupError(setup_help("当前 Python 环境缺少 " + "、".join(missing) + "。"))
    try:
        if api:
            from openai import OpenAI  # noqa: F401
        if clip:
            import torch  # noqa: F401
            if "chinese-clip" in IMAGE_EMBED_MODEL.lower():
                from transformers import ChineseCLIPModel, ChineseCLIPProcessor  # noqa: F401
            else:
                from transformers import CLIPModel, CLIPProcessor  # noqa: F401
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        raise SetupError(setup_help(f"无法加载建库依赖（{type(exc).__name__}，{exc}）。")) from exc
    if api and key and not env("OPENAI_API_KEY"):
        raise SetupError("未配置 API Key。请在「设置」中选择服务商，填入密钥并保存。"
                         "使用 OpenRouter 时也通过 OPENAI_API_KEY 读取本机密钥。")


PROFILE_SCHEMA_VERSION = "v1"   # 改了档案字段就把版本号 +1，缓存会自动失效
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
Image.MAX_IMAGE_PIXELS = 400_000_000  # 高清海报常常很大，放宽 Pillow 的“炸弹图”警告上限


# ---------------------------------------------------------------------------
# 1. 文件与路径小工具
# ---------------------------------------------------------------------------
def rel_to_project(path: Union[str, Path]) -> str:
    """存进索引的路径统一用“相对项目根目录”的写法，整个文件夹拷到别的电脑也能用。"""
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return p.as_posix()


def abs_from_project(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (PROJECT_DIR / p)


def file_sha1(path: Union[str, Path]) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_any(path: Path) -> List[Dict[str, str]]:
    """Excel 存的 CSV 可能是 UTF-8（带 BOM）也可能是 GBK，两种都试。"""
    for enc in ("utf-8-sig", "gbk", "utf-8"):
        try:
            with open(path, newline="", encoding=enc) as f:
                return [{(k or "").strip(): (v or "").strip() for k, v in row.items()}
                        for row in csv.DictReader(f)]
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, f"无法识别 {path} 的编码，请另存为 UTF-8")


def load_image(path: Union[str, Path]) -> Image.Image:
    """读图：按 EXIF 摆正方向，透明背景垫白，统一转 RGB。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            return bg
        return im.convert("RGB")


# ---------------------------------------------------------------------------
# 2. 客观特征：主色 / 冷暖 / 明度 / 画幅（用代码算，不让大模型“目测”）
# ---------------------------------------------------------------------------
def _kmeans(X: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """不依赖 sklearn 的小型 k-means（k-means++ 初始化，固定随机种子保证结果可复现）。"""
    rng = np.random.default_rng(seed)
    n = len(X)
    k = max(1, min(k, n))
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d = np.min(((X[:, None, :] - np.asarray(centers)[None]) ** 2).sum(-1), axis=1)
        if d.sum() <= 0:
            break
        centers.append(X[rng.choice(n, p=d / d.sum())])
    C = np.asarray(centers, dtype=np.float64)
    for _ in range(iters):
        labels = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        newC = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(len(C))])
        moved = np.abs(newC - C).max()
        C = newC
        if moved < 0.5:
            break
    labels = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    return C, labels


def _hex(rgb: Sequence[float]) -> str:
    r, g, b = (int(round(max(0, min(255, c)))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def extract_palette(img: Image.Image, k: int = 5, merge_dist: float = 18.0) -> Dict[str, Any]:
    """返回主色（带占比）+ 冷暖倾向 + 平均明度/饱和度。"""
    small = img.copy()
    small.thumbnail((96, 96))
    X = np.asarray(small, dtype=np.float64).reshape(-1, 3)

    C, labels = _kmeans(X, k)
    counts = np.bincount(labels, minlength=len(C)).astype(float)
    order = np.argsort(-counts)
    clusters: List[List[Any]] = [[C[i], counts[i]] for i in order if counts[i] > 0]
    # 合并几乎同色的簇，避免出现两个“差不多的白色”
    merged: List[List[Any]] = []
    for color, cnt in clusters:
        for m in merged:
            if np.linalg.norm(m[0] - color) < merge_dist:
                m[0] = (m[0] * m[1] + color * cnt) / (m[1] + cnt)
                m[1] += cnt
                break
        else:
            merged.append([color, cnt])
    total = sum(c for _, c in merged)
    palette = [{"hex": _hex(c), "ratio": round(float(n / total), 3)}
               for c, n in sorted(merged, key=lambda m: -m[1])]

    hsv = np.asarray(small.convert("HSV"), dtype=np.float64).reshape(-1, 3)
    hue_deg, sat, val = hsv[:, 0] * 360.0 / 255.0, hsv[:, 1], hsv[:, 2]
    chromatic = (sat > 60) & (val > 50)
    warm = chromatic & ((hue_deg < 70) | (hue_deg >= 330))
    cool = chromatic & (hue_deg >= 160) & (hue_deg < 280)
    warm_r, cool_r, chroma_r = warm.mean(), cool.mean(), chromatic.mean()
    if chroma_r < 0.15:
        temperature = "无彩/中性色调"
    elif warm_r > cool_r * 1.5:
        temperature = "暖色调"
    elif cool_r > warm_r * 1.5:
        temperature = "冷色调"
    else:
        temperature = "冷暖对比"

    return {
        "palette": palette,
        "temperature": temperature,
        "warm_ratio": round(float(warm_r), 3),
        "cool_ratio": round(float(cool_r), 3),
        "brightness": round(float(val.mean() / 255.0), 3),
        "saturation": round(float(sat.mean() / 255.0), 3),
    }


ASPECT_PRESETS = [
    ("1:1", 1.0), ("4:5", 0.8), ("3:4", 0.75), ("1:1.414(A系竖版)", 1 / 2 ** 0.5),
    ("2:3", 2 / 3), ("9:16", 9 / 16), ("4:3", 4 / 3), ("3:2", 1.5), ("16:9", 16 / 9),
    ("1.414:1(A系横版)", 2 ** 0.5),
]
ASPECT_LABELS = [label for label, _ in ASPECT_PRESETS]
TEMPERATURE_LABELS = ["暖色调", "冷色调", "冷暖对比", "无彩/中性色调"]


def aspect_label(width: int, height: int) -> str:
    r = width / max(1, height)
    return min(ASPECT_PRESETS, key=lambda p: abs(np.log(r) - np.log(p[1])))[0]


def describe_palette(info: Dict[str, Any]) -> str:
    colors = "、".join(f"{c['hex']}({c['ratio']:.0%})" for c in info.get("palette", []))
    return f"主色 {colors}；{info.get('temperature', '')}；明度 {info.get('brightness', 0):.2f}，饱和度 {info.get('saturation', 0):.2f}"


# ---------------------------------------------------------------------------
# 3. 风格档案：让看图模型按固定字段解构（字段与 Agent 动作 1 完全一致）
# ---------------------------------------------------------------------------
PROFILE_FIELDS_DOC = """{
  "summary": "一句话概括这张海报的视觉特征（30 字以内）",
  "poster_type": "展览 / 音乐演出 / 电影 / 讲座活动 / 商业促销 / 公益 / 品牌 / 其他",
  "layout": "版式结构，如：中轴对称 / 左对齐网格 / 满版图片压字 / 对角线构图 / 上图下文",
  "grid_alignment": "网格与对齐方式的具体描述",
  "hierarchy": "视觉层级：主标题、副信息、正文之间的大小、位置、主次关系",
  "typography": "字体气质：衬线/无衬线/书法/手写/实验字体，字重和字号对比",
  "imagery": "图形语言：摄影 / 插画 / 几何图形 / 纯文字 / 拼贴 / 3D 等",
  "color_usage": "配色用法：结合程序测得的主色，说明主色、辅色、点缀色如何分布（不要另报色值）",
  "whitespace": "少 / 中 / 多 三选一",
  "mood": ["3-5 个情绪关键词"],
  "style_tags": ["风格流派标签，如 瑞士国际主义、包豪斯、构成主义、日式极简、孟菲斯；只在把握较大时填写，否则留空列表"],
  "keywords": ["5-10 个便于检索的中文关键词"],
  "layout_boxes": [
    {"role": "title|subtitle|info|body|image|logo|decoration", "box": [x, y, w, h]}
  ]
}"""

PROFILE_SYSTEM_PROMPT = (
    "你是一名资深平面设计分析师。你的任务是把一张海报解构成结构化的“风格档案”，"
    "供检索系统和后续的海报生成使用。只描述你在图上能看到的视觉特征，不要臆测设计师或出处。"
    "只输出一个 JSON 对象，不要输出任何解释文字。"
)

PROFILE_USER_TEMPLATE = """请解构这张海报，严格按下面的字段输出 JSON：
{fields}

补充说明：
1. 程序已经精确测出这张图的客观色彩数据：{palette}。color_usage 请基于这些数据描述，不要自己估计色值。
2. layout_boxes 用 0-1 的比例坐标，[x, y] 是元素框左上角，[w, h] 是宽高，以整张海报为 1。只标主要元素（不超过 8 个）。
3. 画幅：{aspect}（宽 {w}px × 高 {h}px）。"""


def image_to_data_url(img: Image.Image, max_side: int = 1024, quality: int = 85) -> str:
    """缩到长边 1024 再转 base64：看清版式足够，又能少花 token。"""
    im = img.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse_json_loose(text: str) -> Dict[str, Any]:
    """模型偶尔会包上 ```json ``` 或多说一句话，这里尽量把 JSON 抠出来。"""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start != -1 and end > start:
            return json.loads(t[start:end + 1])
        raise


def _as_list(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [s.strip() for s in re.split(r"[,，、;；/]", v) if s.strip()]
    if isinstance(v, (list, tuple)):
        return [str(s).strip() for s in v if str(s).strip()]
    return [str(v)]


def normalize_profile(raw: Dict[str, Any]) -> Dict[str, Any]:
    """补齐缺失字段、清洗类型，保证每条记录的档案结构一致。"""
    text_fields = ["summary", "poster_type", "layout", "grid_alignment", "hierarchy",
                   "typography", "imagery", "color_usage"]
    prof: Dict[str, Any] = {f: str(raw.get(f, "") or "").strip() for f in text_fields}
    ws = str(raw.get("whitespace", "") or "")
    prof["whitespace"] = next((x for x in ("多", "中", "少") if x in ws), ws.strip())
    for f in ("mood", "style_tags", "keywords"):
        prof[f] = _as_list(raw.get(f))
    boxes = []
    for b in raw.get("layout_boxes") or []:
        try:
            role = str(b.get("role", "")).strip() or "other"
            x, y, w, h = (float(v) for v in b.get("box", [])[:4])
        except (AttributeError, TypeError, ValueError):
            continue
        if max(x, y, w, h) > 1.5:      # 模型偶尔给成百分数
            x, y, w, h = x / 100, y / 100, w / 100, h / 100
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        w, h = min(max(w, 0.0), 1.0 - x), min(max(h, 0.0), 1.0 - y)
        if w > 0 and h > 0:
            boxes.append({"role": role, "box": [round(x, 3), round(y, 3), round(w, 3), round(h, 3)]})
    prof["layout_boxes"] = boxes[:8]
    return prof


_JSON_MODE_SUPPORTED = True


def profile_poster(client: Any, img: Image.Image, palette_info: Dict[str, Any],
                   model: Optional[str] = None, max_retries: int = 2) -> Dict[str, Any]:
    """调用看图模型生成风格档案。client 是 OpenAI 兼容客户端（OpenAI / 百炼兼容模式等）。"""
    global _JSON_MODE_SUPPORTED
    model = model or VISION_MODEL
    w, h = img.size
    user_text = PROFILE_USER_TEMPLATE.format(
        fields=PROFILE_FIELDS_DOC, palette=describe_palette(palette_info),
        aspect=aspect_label(w, h), w=w, h=h)
    messages = [
        {"role": "system", "content": PROFILE_SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": image_to_data_url(img)}},
        ]},
    ]
    last_err: Optional[Exception] = None
    use_json = _JSON_MODE_SUPPORTED
    json_failed = False
    for attempt in range(max_retries + 1):
        kwargs: Dict[str, Any] = dict(model=model, messages=messages, temperature=0.2)
        if use_json:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
            prof = normalize_profile(parse_json_loose(resp.choices[0].message.content))
            if json_failed:
                _JSON_MODE_SUPPORTED = False   # 带 JSON 模式失败、不带反而成功：这个接口不支持，以后都不带
            return prof
        except Exception as e:  # noqa: BLE001  网络错误 / 不支持 JSON 模式 / JSON 解析失败都重试
            last_err = e
            if use_json:            # 各平台报错写法不一，统一做法：失败一次就改用普通输出再试
                json_failed, use_json = True, False
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"档案生成失败：{last_err}")


def profile_cache_path(sha1: str, model: Optional[str] = None) -> Path:
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model or VISION_MODEL)
    return CACHE_DIR / "profiles" / f"{sha1}_{PROFILE_SCHEMA_VERSION}_{safe_model}.json"


def cached_profile(client: Any, img: Image.Image, sha1: str, palette_info: Dict[str, Any],
                   model: Optional[str] = None) -> Tuple[Dict[str, Any], bool]:
    """同一张图 + 同一模型 + 同一字段版本，只解构一次；中途断了重跑也不会重复花钱。"""
    model = model or VISION_MODEL
    path = profile_cache_path(sha1, model)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), True
    prof = profile_poster(client, img, palette_info, model=model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
    return prof, False


def build_searchable_text(profile: Dict[str, Any], palette_info: Dict[str, Any],
                          category: str, csv_row: Optional[Dict[str, str]] = None) -> str:
    """拼出交给文本 Embedding 的描述。没有档案（--no-llm）时也能用类别和 CSV 备注兜底。"""
    p = profile or {}
    parts = []
    if p.get("summary"):
        parts.append(p["summary"])
    for label, key in [("类型", "poster_type"), ("版式", "layout"), ("网格对齐", "grid_alignment"),
                       ("视觉层级", "hierarchy"), ("字体", "typography"), ("图形语言", "imagery"),
                       ("配色", "color_usage"), ("留白", "whitespace")]:
        if p.get(key):
            parts.append(f"{label}：{p[key]}")
    for label, key in [("情绪", "mood"), ("风格", "style_tags"), ("关键词", "keywords")]:
        if p.get(key):
            parts.append(f"{label}：{'、'.join(p[key])}")
    parts.append(f"色彩：{palette_info.get('temperature', '')}，" +
                 "、".join(c["hex"] for c in palette_info.get("palette", [])[:3]))
    parts.append(f"分类：{category}")
    if csv_row:
        for label, key in [("标题", "title"), ("备注", "notes")]:
            if csv_row.get(key):
                parts.append(f"{label}：{csv_row[key]}")
    return "。".join(parts)


# ---------------------------------------------------------------------------
# 4. Embedding 后端
# ---------------------------------------------------------------------------
def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 1:
        m = m[None]
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class ClipEmbedder:
    """图文统一向量（以图搜图 / 以文搜图）。默认 Chinese-CLIP，也兼容英文 CLIP 系列。"""

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        import torch
        self.torch = torch
        self.model_name = model_name or IMAGE_EMBED_MODEL
        self.is_chinese = "chinese-clip" in self.model_name.lower()
        if self.is_chinese:
            from transformers import ChineseCLIPModel as ModelCls, ChineseCLIPProcessor as ProcCls
            self.max_len = 52      # Chinese-CLIP 的文本最大长度
        else:
            from transformers import CLIPModel as ModelCls, CLIPProcessor as ProcCls
            self.max_len = 77
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.model = ModelCls.from_pretrained(self.model_name).eval().to(device)
        self.processor = ProcCls.from_pretrained(self.model_name)

    def _image_features(self, pixel_values):
        torch = self.torch
        out = self.model.get_image_features(pixel_values=pixel_values)
        if not torch.is_tensor(out):   # 不同 transformers 版本返回类型不同，统一手动走一遍
            vis = self.model.vision_model(pixel_values=pixel_values)
            pooled = getattr(vis, "pooler_output", None)
            pooled = vis[1] if pooled is None else pooled
            out = self.model.visual_projection(pooled)
        return out

    def _text_features(self, inputs):
        torch = self.torch
        out = self.model.get_text_features(**inputs)
        if not torch.is_tensor(out):
            to = self.model.text_model(**inputs)
            if self.is_chinese:
                pooled = to[0][:, 0, :]          # Chinese-CLIP 取 [CLS]
            else:
                pooled = getattr(to, "pooler_output", None)
                pooled = to[1] if pooled is None else pooled
            out = self.model.text_projection(pooled)
        return out

    def embed_images(self, images: Sequence[Union[str, Path, Image.Image]], batch_size: int = 16) -> np.ndarray:
        torch = self.torch
        vecs = []
        for i in range(0, len(images), batch_size):
            batch = [im if isinstance(im, Image.Image) else load_image(im) for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            with torch.no_grad():
                feats = self._image_features(inputs["pixel_values"].to(self.device))
            vecs.append(feats.float().cpu().numpy())
        return l2_normalize(np.concatenate(vecs)) if vecs else np.zeros((0, 0), np.float32)

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        torch = self.torch
        vecs = []
        for i in range(0, len(texts), batch_size):
            inputs = self.processor(text=list(texts[i:i + batch_size]), padding=True, truncation=True,
                                    max_length=self.max_len, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = self._text_features(inputs)
            vecs.append(feats.float().cpu().numpy())
        return l2_normalize(np.concatenate(vecs)) if vecs else np.zeros((0, 0), np.float32)


class OpenAITextEmbedder:
    """文本向量：OpenAI 兼容接口（课件用的 text-embedding-3-small，或百炼 text-embedding-v4）。"""

    def __init__(self, model: Optional[str] = None, dim: Optional[int] = None,
                 batch: Optional[int] = None, client: Any = None):
        self.model_name = model or TEXT_EMBED_MODEL
        self.dim = dim if dim is not None else TEXT_EMBED_DIM
        self.batch = batch or EMBED_BATCH
        self.client = client or get_llm_client()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out: List[List[float]] = []
        clean = [(t or "").strip()[:6000] or "（空）" for t in texts]   # 接口不接受空字符串
        for i in range(0, len(clean), self.batch):
            batch = clean[i:i + self.batch]
            kwargs: Dict[str, Any] = dict(model=self.model_name, input=batch)
            if self.dim:
                kwargs["dimensions"] = self.dim
            for attempt in range(4):
                try:
                    resp = self.client.embeddings.create(**kwargs)
                    out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
        return l2_normalize(np.asarray(out, dtype=np.float32)) if out else np.zeros((0, 0), np.float32)


_LLM_CLIENT = None
_IMAGE_EMBEDDER = None
_TEXT_EMBEDDER = None


def get_llm_client():
    global _LLM_CLIENT
    if _LLM_CLIENT is None:
        check_runtime(clip=False)
        from openai import OpenAI
        key = env("OPENAI_API_KEY")
        base = env("OPENAI_BASE_URL")
        _LLM_CLIENT = OpenAI(api_key=key, base_url=base) if base else OpenAI(api_key=key)
    return _LLM_CLIENT


def get_image_embedder() -> ClipEmbedder:
    global _IMAGE_EMBEDDER
    if _IMAGE_EMBEDDER is None:
        check_runtime(api=False)
        _IMAGE_EMBEDDER = ClipEmbedder()
    return _IMAGE_EMBEDDER


def get_text_embedder() -> OpenAITextEmbedder:
    global _TEXT_EMBEDDER
    if _TEXT_EMBEDDER is None:
        _TEXT_EMBEDDER = OpenAITextEmbedder()
    return _TEXT_EMBEDDER


# ---------------------------------------------------------------------------
# 5. 索引读写（records.json + 向量 .npy + meta.json）
# ---------------------------------------------------------------------------
def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_index(index_dir: Path, records: List[Dict[str, Any]],
               vectors: Dict[str, Optional[np.ndarray]], meta: Dict[str, Any]) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in vectors.items():
        path = index_dir / f"{name}.npy"
        if arr is None:
            if path.exists():
                path.unlink()      # 这次没算这类向量，删掉旧的，避免新旧不对应
            continue
        buf = io.BytesIO()
        np.save(buf, np.asarray(arr, dtype=np.float32))
        _atomic_write(path, buf.getvalue())
    _atomic_write(index_dir / "records.json", json.dumps(records, ensure_ascii=False, indent=1).encode("utf-8"))
    _atomic_write(index_dir / "meta.json", json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))


def load_index(index_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], Dict[str, Any]]:
    if not (index_dir / "records.json").exists():
        raise FileNotFoundError(f"找不到索引 {index_dir}，请先运行建库脚本。")
    records = json.loads((index_dir / "records.json").read_text(encoding="utf-8"))
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    vectors = {p.stem: np.load(p) for p in index_dir.glob("*.npy")}
    return records, vectors, meta
