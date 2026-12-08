"""
poster_agent.py —— 海报 Agent 的“大脑”（界面 app.py 调用这里）

  1. 需求档案（brief）+ 门禁：主标题、画幅、风格来源（参考图或文字描述）齐了才允许生成
  2. 解构参考图：复用 rag_core 的取色 + 看图模型风格档案（有缓存）
  3. 生成海报 = 版式 JSON（大模型排版，失败时规则兜底）+ 背景图（OpenAI / OpenRouter / 百炼 / 本地占位）
     两件事并行做；版式里的文字是可编辑的元素，不画进背景图
  4. 改稿：一句话修改版式 JSON（“标题再大一点”）
  5. 对话 Agent：工具调用 —— 更新需求、检索参考库、查流派、生成、改稿
"""
from __future__ import annotations

import base64
import io
import json
import math
import re
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter

import poster_rag_tools as prt
import rag_core as rc

WORK_DIR = rc.PROJECT_DIR / "workspace"
UPLOAD_DIR = WORK_DIR / "uploads"
GEN_DIR = WORK_DIR / "generated"


def cfg(name: str, default: Optional[str] = None) -> Optional[str]:
    """每次调用时读取环境变量，界面里改了设置立即生效。"""
    return rc.env(name, default)


def has_key() -> bool:
    return bool(cfg("OPENAI_API_KEY"))


def chat_model() -> str:
    return cfg("CHAT_MODEL", "gpt-4o-mini")


def knowledge_ready() -> bool:
    return (rc.KNOWLEDGE_INDEX_DIR / "records.json").exists()


# ---------------------------------------------------------------------------
# 画幅与画布
# ---------------------------------------------------------------------------
CANVAS = {
    "1:1": (1400, 1400), "4:5": (1280, 1600), "3:4": (1200, 1600), "1:1.414(A系竖版)": (1132, 1600),
    "2:3": (1068, 1600), "9:16": (900, 1600), "4:3": (1600, 1200), "3:2": (1600, 1068),
    "16:9": (1600, 900), "1.414:1(A系横版)": (1600, 1132),
}


def canvas_for(aspect: str) -> Tuple[int, int]:
    return CANVAS.get(aspect, (1200, 1600))


def normalize_aspect(value: Any) -> str:
    """把“A4”“小红书”“竖版 3:4”“16x9”这类说法统一成画幅标签。"""
    if not value:
        return ""
    s = str(value).strip().replace("：", ":").replace("×", ":").replace("x", ":").replace("X", ":")
    if s in CANVAS:
        return s
    if re.search(r"A\d|A系|A 系", s, re.I):
        return "1.414:1(A系横版)" if "横" in s else "1:1.414(A系竖版)"
    aliases = [("正方", "1:1"), ("方形", "1:1"), ("朋友圈", "1:1"), ("小红书", "3:4"), ("竖屏", "9:16"),
               ("手机", "9:16"), ("横屏", "16:9"), ("宽屏", "16:9"), ("横幅", "16:9")]
    for word, label in aliases:
        if word in s:
            return label
    m = re.search(r"(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", s)
    if m:
        w, h = float(m.group(1)), float(m.group(2))
        if w > 0 and h > 0:
            return rc.aspect_label(int(w * 1000), int(h * 1000))
    return ""


# ---------------------------------------------------------------------------
# 需求档案 + 门禁
# ---------------------------------------------------------------------------
BRIEF_FIELDS = [
    ("title", "主标题"), ("subtitle", "副标题"), ("date_time", "时间"), ("location", "地点"),
    ("organizer", "主办/署名"), ("extra", "其他信息"), ("aspect", "画幅"), ("theme", "主题与画面想法"),
]
BRIEF_LABELS = dict(BRIEF_FIELDS)


def clean_brief(brief: Optional[Dict[str, Any]]) -> Dict[str, str]:
    b = {k: str((brief or {}).get(k, "") or "").strip()[:800] for k, _ in BRIEF_FIELDS}
    b["aspect"] = normalize_aspect(b["aspect"]) or b["aspect"]
    if b["aspect"] and b["aspect"] not in CANVAS:
        b["aspect"] = ""
    return b


def valid_references(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [r for r in (state.get("references") or []) if isinstance(r, dict) and r.get("palette_info")]


def missing_for_generation(state: Dict[str, Any]) -> List[str]:
    """门禁：缺什么就返回什么（课件里的“信息没收齐不开放生成”）。"""
    b = clean_brief(state.get("brief"))
    miss = []
    if not b["title"]:
        miss.append("主标题")
    if not b["aspect"]:
        miss.append("画幅")
    if not valid_references(state) and not b["theme"]:
        miss.append("参考图或主题描述（至少一个）")
    return miss


# ---------------------------------------------------------------------------
# 上传与解构
# ---------------------------------------------------------------------------
def save_upload(name: str, data_url: str, kind: str = "uploads") -> Dict[str, Any]:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    if len(raw) > 30 * 1024 * 1024:
        raise ValueError("图片太大（超过 30 MB），请压缩后再上传。")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            fmt = (im.format or "PNG").upper()
            im.verify()
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"无法识别的图片：{e}")
    ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "GIF": ".gif"}.get(fmt, ".png")
    uid = uuid.uuid4().hex[:12]
    folder = WORK_DIR / kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{uid}{ext}").write_bytes(raw)
    return {"id": uid, "name": name, "url": f"/files/{kind}/{uid}{ext}"}


def upload_path(uid: str) -> Optional[Path]:
    if not re.fullmatch(r"[a-f0-9]{12}", uid or ""):
        return None
    hits = list(UPLOAD_DIR.glob(f"{uid}.*"))
    return hits[0] if hits else None


def deconstruct(uid: str) -> Dict[str, Any]:
    path = upload_path(uid)
    if not path:
        raise ValueError("找不到这张参考图，请重新上传。")
    img = rc.load_image(path)
    w, h = img.size
    pal = rc.extract_palette(img)
    out: Dict[str, Any] = {"id": uid, "url": f"/files/uploads/{path.name}", "width": w, "height": h,
                           "aspect": rc.aspect_label(w, h), "palette_info": pal, "profile": {}, "warning": None}
    if not has_key():
        out["warning"] = "还没有配置 API Key：只做了取色和画幅识别。风格档案需要看图模型，去「设置」填 Key 后再点“重新解构”。"
        return out
    prof, cached = rc.cached_profile(rc.get_llm_client(), img, rc.file_sha1(path), pal)
    out["profile"], out["cached"] = prof, cached
    return out


# ---------------------------------------------------------------------------
# 颜色小工具
# ---------------------------------------------------------------------------
def _hex_ok(c: Any) -> bool:
    return isinstance(c, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", c) is not None


def _rgb(hexstr: str) -> Tuple[int, int, int]:
    return tuple(int(hexstr[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


def _luminance(hexstr: str) -> float:
    def ch(c):
        c = c / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = _rgb(hexstr)
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast(a: str, b: str) -> float:
    la, lb = _luminance(a), _luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def best_text_color(bg: str, palette: List[str]) -> str:
    cands = [c for c in palette if _hex_ok(c)] + ["#111111", "#FFFFFF"]
    return max(cands, key=lambda c: contrast(c, bg))


def _saturation(hexstr: str) -> float:
    r, g, b = (x / 255 for x in _rgb(hexstr))
    mx, mn = max(r, g, b), min(r, g, b)
    return 0 if mx == 0 else (mx - mn) / mx


# ---------------------------------------------------------------------------
# 合并参考风格 + 从参考库取版式样例（RAG）
# ---------------------------------------------------------------------------
DEFAULT_PALETTE = ["#F2F0EB", "#1A1A1A", "#D94A2B", "#8A8A85"]


def merge_style(refs: List[Dict[str, Any]], theme: str = "") -> Dict[str, Any]:
    if not refs:
        return {"summary": theme, "palette": DEFAULT_PALETTE[:], "style_tags": [], "mood": [], "examples": [],
                "background": DEFAULT_PALETTE[0]}
    p0 = refs[0]
    prof0 = p0.get("profile") or {}
    palette = [c["hex"] for c in p0["palette_info"].get("palette", [])][:5]
    for r in refs[1:]:
        for c in r["palette_info"].get("palette", [])[:2]:
            if c["hex"] not in palette:
                palette.append(c["hex"])
    tags, mood = [], []
    for r in refs:
        prof = r.get("profile") or {}
        tags += [t for t in prof.get("style_tags", []) if t not in tags]
        mood += [m for m in prof.get("mood", []) if m not in mood]
    examples = []
    for i, r in enumerate(refs):
        boxes = (r.get("profile") or {}).get("layout_boxes") or []
        if boxes:
            examples.append({"来源": f"参考图{i + 1}", "画幅": r.get("aspect", ""), "layout_boxes": boxes})
    style = {k: prof0.get(k, "") for k in ("summary", "layout", "grid_alignment", "hierarchy", "typography",
                                           "imagery", "color_usage", "whitespace")}
    style.update({"style_tags": tags[:6], "mood": mood[:6], "palette": palette or DEFAULT_PALETTE[:],
                  "temperature": p0["palette_info"].get("temperature", ""), "examples": examples,
                  "background": (palette or DEFAULT_PALETTE)[0]})
    return style


def library_examples(refs: List[Dict[str, Any]], style: Dict[str, Any], k: int = 2) -> Tuple[List[Dict], List[Dict]]:
    """用第一张参考图去参考库以图搜图，取最像的几张的版式框当样例（RAG 用在生成上）。"""
    if not prt.list_libraries() or not refs:
        return [], []
    path = upload_path(refs[0].get("id", ""))
    if not path:
        return [], []
    try:
        res = prt.search_poster_library(query_image_path=str(path), query_text=style.get("summary") or None, top_k=k)
    except Exception:  # noqa: BLE001  参考库出问题不影响生成
        return [], []
    examples, used = [], []
    for r in res.get("results", []):
        if r.get("layout_boxes"):
            examples.append({"来源": f"参考库 {r['file']}（{r['出处']}）", "画幅": r["aspect"], "layout_boxes": r["layout_boxes"]})
        used.append({"file": r["file"], "出处": r["出处"], "score": r["score"], "url": "/asset/" + r["asset_path"]})
    return examples, used


# ---------------------------------------------------------------------------
# 版式：大模型排版 + 规则兜底
# ---------------------------------------------------------------------------
FONT_FAMILIES = ("sans", "serif", "display", "mono")
ELEMENT_DOC = """{
  "background_color": "#RRGGBB",
  "elements": [
    {"id": "title", "type": "text", "role": "title|subtitle|info|body|organizer|decoration",
     "text": "文字（只能来自海报内容，可用 \\n 换行）",
     "x": 0.08, "y": 0.06, "w": 0.84, "h": 0.16,
     "font_size": 120, "font_family": "sans|serif|display|mono", "font_weight": 700,
     "color": "#RRGGBB", "align": "left|center|right", "line_height": 1.15, "letter_spacing": 0},
    {"id": "bar1", "type": "rect", "role": "decoration", "x": 0.08, "y": 0.3, "w": 0.2, "h": 0.01,
     "color": "#RRGGBB", "opacity": 1}
  ]
}"""

LAYOUT_SYSTEM = ("你是一名资深平面设计师，负责把海报文字排进版式。你只决定文字和色块的位置、字号、字体、颜色，"
                 "不画背景。只输出一个 JSON 对象。")


def chat_json(client: Any, system: str, user: str, model: Optional[str] = None, temperature: float = 0.4) -> Dict[str, Any]:
    model = model or chat_model()
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last: Optional[Exception] = None
    for attempt in range(3):
        kwargs: Dict[str, Any] = dict(model=model, messages=msgs, temperature=temperature)
        if attempt == 0:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
            return rc.parse_json_loose(resp.choices[0].message.content)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.8)
    raise RuntimeError(f"大模型没有返回可用的 JSON：{last}")


def _clamp(v: Any, lo: float, hi: float, default: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if math.isnan(f):
        return default
    return max(lo, min(hi, f))


def _estimate_lines(text: str, width_px: float, fs: float, letter_spacing: float) -> int:
    lines = 0
    for para in text.split("\n"):
        units = sum(1.0 if ord(ch) > 0x2E80 else 0.56 for ch in para) or 0.5
        per_line = max(1.0, width_px / (fs * (1 + max(letter_spacing, 0))))
        lines += max(1, math.ceil(units / per_line))
    return lines


def normalize_elements(raw: Any, W: int, H: int, palette: List[str], bg: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    default_color = best_text_color(bg, palette)
    for i, e in enumerate((raw or [])[:40]):
        if not isinstance(e, dict):
            continue
        typ = e.get("type", "text") if e.get("type") in ("text", "rect") else "text"
        x = _clamp(e.get("x"), 0, 0.98, 0.08)
        y = _clamp(e.get("y"), 0, 0.98, 0.08)
        w = _clamp(e.get("w"), 0.01, 1 - x, min(0.84, 1 - x))
        h = _clamp(e.get("h"), 0.003, 1 - y, min(0.1, 1 - y))
        base_id = re.sub(r"[^\w-]", "", str(e.get("id") or f"{typ}{i}"))[:24] or f"{typ}{i}"
        eid, n = base_id, 2
        while eid in seen:
            eid, n = f"{base_id}_{n}", n + 1
        seen.add(eid)
        el: Dict[str, Any] = {"id": eid, "type": typ, "role": str(e.get("role", "") or ("decoration" if typ == "rect" else "body"))[:20],
                              "x": round(x, 4), "y": round(y, 4), "w": round(w, 4), "h": round(h, 4)}
        color = e.get("color")
        if typ == "rect":
            el["color"] = color.upper() if _hex_ok(color) else (palette[2] if len(palette) > 2 else default_color)
            el["opacity"] = round(_clamp(e.get("opacity"), 0, 1, 1), 2)
        else:
            text = str(e.get("text", "") or "").replace("\\n", "\n").strip()[:600]
            if not text:
                continue
            fs = _clamp(e.get("font_size"), 0, H * 0.4, H * 0.03)
            if 0 < fs < 1:            # 模型偶尔给成“占画布高度的比例”
                fs *= H
            fs = int(max(12, min(H * 0.35, fs)))
            ls = round(_clamp(e.get("letter_spacing"), -0.1, 1, 0), 3)
            lh = round(_clamp(e.get("line_height"), 0.8, 2.5, 1.25), 2)
            fam = e.get("font_family") if e.get("font_family") in FONT_FAMILIES else "sans"
            weight = int(round(_clamp(e.get("font_weight"), 100, 900, 400) / 100) * 100)
            align = e.get("align") if e.get("align") in ("left", "center", "right") else "left"
            el.update({"text": text, "font_size": fs, "font_family": fam, "font_weight": weight,
                       "color": color.upper() if _hex_ok(color) else default_color, "align": align,
                       "line_height": lh, "letter_spacing": ls})
            need = _estimate_lines(text, w * W, fs, ls) * fs * lh / H
            if el["h"] < need:      # 框装不下文字就自动加高，避免文字溢出
                el["h"] = round(min(1 - y, need * 1.05), 4)
        out.append(el)
    return out


def _brief_texts(b: Dict[str, str]) -> Dict[str, str]:
    return {BRIEF_LABELS[k]: b[k] for k in ("title", "subtitle", "date_time", "location", "organizer", "extra") if b.get(k)}


def fallback_layout(b: Dict[str, str], style: Dict[str, Any], W: int, H: int) -> List[Dict[str, Any]]:
    """没有 Key 或大模型失败时的规则排版：优先套用参考图的版式框。"""
    palette = style.get("palette") or DEFAULT_PALETTE
    bg = style.get("background") or palette[0]
    ink = best_text_color(bg, palette)
    visible = [c for c in palette if _hex_ok(c) and contrast(c, bg) >= 1.6]   # 和背景太接近的颜色当强调色会看不见
    accent = max(visible, key=lambda c: _saturation(c) * contrast(c, bg)) if visible else ink
    boxes: Dict[str, List[float]] = {}
    for ex in style.get("examples", []):
        for bx in ex.get("layout_boxes", []):
            role = bx.get("role")
            if role in ("title", "subtitle", "info", "body") and role not in boxes:
                boxes[role] = bx["box"]
        if boxes:
            break
    title_box = boxes.get("title", [0.08, 0.08, 0.84, 0.2])
    sub_box = boxes.get("subtitle", [title_box[0], min(0.9, title_box[1] + title_box[3] + 0.02), title_box[2], 0.06])
    info_box = boxes.get("info", [0.08, 0.80, 0.84, 0.1])
    body_box = boxes.get("body", [0.08, max(0.5, info_box[1] - 0.16), 0.6, 0.12])
    align = "center" if abs(title_box[0] + title_box[2] / 2 - 0.5) < 0.05 and title_box[0] > 0.12 else "left"
    serif = "衬线" in (style.get("typography") or "") or "宋" in (style.get("typography") or "")
    fam = "serif" if serif else "sans"
    els: List[Dict[str, Any]] = []
    els.append({"id": "accent", "type": "rect", "role": "decoration", "x": title_box[0], "y": max(0, title_box[1] - 0.025),
                "w": 0.12, "h": 0.008, "color": accent, "opacity": 1})
    els.append({"id": "title", "type": "text", "role": "title", "text": b["title"], "x": title_box[0], "y": title_box[1],
                "w": title_box[2], "h": title_box[3], "font_size": int(H * 0.075), "font_family": fam, "font_weight": 800,
                "color": ink, "align": align, "line_height": 1.1, "letter_spacing": 0})
    if b.get("subtitle"):
        els.append({"id": "subtitle", "type": "text", "role": "subtitle", "text": b["subtitle"], "x": sub_box[0],
                    "y": sub_box[1], "w": sub_box[2], "h": sub_box[3], "font_size": int(H * 0.03), "font_family": fam,
                    "font_weight": 500, "color": ink, "align": align, "line_height": 1.25, "letter_spacing": 0.02})
    info = "\n".join(x for x in (b.get("date_time"), b.get("location"), b.get("organizer")) if x)
    if info:
        els.append({"id": "info", "type": "text", "role": "info", "text": info, "x": info_box[0], "y": info_box[1],
                    "w": info_box[2], "h": info_box[3], "font_size": int(H * 0.022), "font_family": "sans",
                    "font_weight": 500, "color": ink, "align": align, "line_height": 1.4, "letter_spacing": 0.02})
    if b.get("extra"):
        els.append({"id": "body", "type": "text", "role": "body", "text": b["extra"], "x": body_box[0], "y": body_box[1],
                    "w": body_box[2], "h": body_box[3], "font_size": int(H * 0.018), "font_family": "sans",
                    "font_weight": 400, "color": ink, "align": align, "line_height": 1.5, "letter_spacing": 0})
    return normalize_elements(els, W, H, palette, bg)


def compose_layout(b: Dict[str, str], style: Dict[str, Any], W: int, H: int, notes: str = "",
                   client: Any = None) -> Tuple[List[Dict[str, Any]], str, str]:
    palette = style.get("palette") or DEFAULT_PALETTE
    bg = style.get("background") or palette[0]
    if client is not None:
        style_view = {k: style.get(k) for k in ("summary", "layout", "grid_alignment", "hierarchy", "typography",
                                                 "color_usage", "whitespace", "style_tags", "mood", "temperature")}
        user = (f"画布：宽 {W}px × 高 {H}px（画幅 {b['aspect']}）。\n"
                f"海报内容（只能使用这些文字，不要编造或改写事实）：{json.dumps(_brief_texts(b), ensure_ascii=False)}\n"
                f"主题与画面想法：{b.get('theme') or '（无）'}\n"
                f"目标风格（参考图解构结果）：{json.dumps(style_view, ensure_ascii=False)}\n"
                f"可用颜色：{palette}，背景主色约为 {bg}\n"
                f"版式参考样例（layout_boxes 为 0-1 比例坐标，[x, y, w, h]）：{json.dumps(style.get('examples', [])[:4], ensure_ascii=False)}\n"
                f"用户额外要求：{notes or '（无）'}\n\n"
                f"请输出 JSON，格式：\n{ELEMENT_DOC}\n\n"
                "排版规则：\n"
                "1. 主标题字号最大，约为画布高度的 5%–12%；副标题、信息、正文依次变小，最小不低于画布高度的 1.6%。\n"
                "2. 借鉴参考样例的版式结构、对齐方式和留白程度，按文字长短调整框的大小；所有框都在画布内（x+w≤1，y+h≤1）。\n"
                "3. 文字颜色从可用颜色里选，和所在位置的背景有足够对比；可以加 0–3 个 rect 色块做强调或衬底，"
                "数组顺序就是图层顺序，色块放在它衬托的文字前面。\n"
                "4. 每个非空的海报内容字段都要出现且只出现一次，信息较多时可以用 \\n 分行。\n"
                "5. 框的高度要装得下文字：行数 × 字号 × 行高 ≤ h × 画布高度。文字之间不要重叠。")
        try:
            res = chat_json(client, LAYOUT_SYSTEM, user)
            bgc = res.get("background_color") if _hex_ok(res.get("background_color")) else bg
            els = normalize_elements(res.get("elements"), W, H, palette, bgc)
            if any(e.get("role") == "title" or (e["type"] == "text" and b["title"] in e.get("text", "")) for e in els):
                return els, bgc.upper(), ""
        except Exception as e:  # noqa: BLE001
            return fallback_layout(b, style, W, H), bg, f"大模型排版失败，已用规则排版（{e}）"
    return fallback_layout(b, style, W, H), bg, "规则排版（未配置 Key 或模型未给出可用版式）"


# ---------------------------------------------------------------------------
# 背景图：提示词 + 不同服务的生图接口
# ---------------------------------------------------------------------------
def zones_text(style: Dict[str, Any]) -> str:
    parts = []
    for ex in style.get("examples", [])[:1]:
        for bx in ex.get("layout_boxes", []):
            if bx.get("role") not in ("title", "subtitle", "info", "body"):
                continue
            x, y, w, h = bx["box"]
            v = "上部" if y + h / 2 < 0.36 else ("下部" if y + h / 2 > 0.64 else "中部")
            cx = x + w / 2
            hpos = "左侧" if cx < 0.4 else ("右侧" if cx > 0.6 else "居中")
            parts.append(f"画面{v}{hpos}（距顶部约 {int(y * 100)}%–{int((y + h) * 100)}%）")
    return "；".join(dict.fromkeys(parts)) or "画面上部约 5%–25% 和下部约 78%–95%"


def write_visual_prompt(b: Dict[str, str], style: Dict[str, Any], notes: str, client: Any = None) -> Tuple[str, str]:
    negative = "文字, 字母, 数字, 汉字, logo, 水印, 签名, 二维码, 低分辨率, 模糊, 畸变"
    zones = zones_text(style)
    palette = ", ".join(style.get("palette", [])[:5])
    if client is not None:
        user = (f"为一张海报写背景主视觉的生图提示词。\n海报主题：{b.get('theme') or b['title']}（标题：{b['title']}）\n"
                f"目标风格：{json.dumps({k: style.get(k) for k in ('summary', 'imagery', 'color_usage', 'mood', 'style_tags', 'whitespace', 'temperature')}, ensure_ascii=False)}\n"
                f"主色：{palette}\n文字将放在这些区域，需要保持背景干净、低对比、没有复杂细节：{zones}\n"
                f"用户额外要求：{notes or '（无）'}\n"
                "要求：1）画面中绝对不能出现任何文字、字母、数字、logo、水印；2）描述构图、媒介（摄影/插画/几何/纹理等）、"
                "色彩、光线和质感；3）中文，120–220 字。\n只输出 JSON：{\"prompt\": \"...\", \"negative\": \"...\"}")
        try:
            res = chat_json(client, "你是海报主视觉的提示词作者，只输出 JSON。", user, temperature=0.7)
            if res.get("prompt"):
                neg = str(res.get("negative") or "")
                return str(res["prompt"])[:1200], (negative + ("，" + neg if neg else ""))[:480]
        except Exception:  # noqa: BLE001
            pass
    prompt = (f"海报背景主视觉，主题：{b.get('theme') or b['title']}。风格：{style.get('summary') or ''}，"
              f"{style.get('imagery') or '简洁的几何图形与纹理'}，情绪：{'、'.join(style.get('mood', [])) or '克制'}。"
              f"主色 {palette}。{zones} 保持干净的大面积留白以放置文字。画面中不要出现任何文字、字母、数字或 logo。"
              f"{notes}")
    return prompt[:1200], negative


def _download(url: str, timeout: int = 120) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310  生图平台返回的图片地址
        return r.read()


def resolve_provider(p: Optional[str]) -> str:
    p = (p or "auto").lower()
    if p == "auto":
        p = (cfg("IMAGE_GEN_PROVIDER", "auto") or "auto").lower()
    if p == "auto":
        if not has_key():
            return "local"
        if cfg("OPENAI_BASE_URL") == rc.ROUTER_BASE:
            return "openrouter"
        return "dashscope" if "dashscope" in (cfg("OPENAI_BASE_URL", "") or "") else "openai"
    return p if p in ("openai", "openrouter", "dashscope", "local") else "local"


def dashscope_size(W: int, H: int) -> str:
    r = W / H
    presets = {16 / 9: "2688*1536", 9 / 16: "1536*2688", 1.0: "2048*2048", 4 / 3: "2368*1728", 3 / 4: "1728*2368"}
    for ratio, size in presets.items():
        if abs(math.log(r) - math.log(ratio)) < 0.03:
            return size
    area = 3_800_000
    w = int(math.sqrt(area * r) // 16 * 16)
    h = int(w / r // 16 * 16)
    return f"{w}*{h}"


def _gen_openai(prompt: str, W: int, H: int) -> bytes:
    client = rc.get_llm_client()
    model = cfg("OPENAI_IMAGE_MODEL", "gpt-image-2.5-flare")
    size = "1024x1536" if H > W * 1.1 else ("1536x1024" if W > H * 1.1 else "1024x1024")
    resp = client.images.generate(model=model, prompt=prompt, size=size, n=1)
    d = resp.data[0]
    if getattr(d, "b64_json", None):
        return base64.b64decode(d.b64_json)
    if getattr(d, "url", None):
        return _download(d.url)
    raise RuntimeError("生图接口没有返回图片")


def _gen_openrouter(prompt: str, W: int, H: int) -> bytes:
    """OpenRouter 的 Images 路径与 OpenAI 兼容的 images/generations 不同。"""
    if cfg("OPENAI_BASE_URL") != rc.ROUTER_BASE or not has_key():
        raise ValueError("请先选 OpenRouter 预设并填写对应密钥")
    model = cfg("OPENROUTER_IMAGE_MODEL", "google/gemini-2.5-flash-image")
    ratios = ("1:1", "3:4", "4:3", "2:3", "3:2", "4:5", "9:16", "16:9")
    def deviation(ratio):
        w, h = map(int, ratio.split(":"))
        return abs(math.log((w / h) / (W / H)))
    payload = {"model": model, "prompt": prompt, "aspect_ratio": min(ratios, key=deviation),
               "response_format": "b64_json"}
    req = urllib.request.Request(rc.ROUTER_BASE + "/images", method="POST",
                                 headers={"Authorization": "Bearer " + cfg("OPENAI_API_KEY"),
                                          "Content-Type": "application/json"},
                                 data=json.dumps(payload).encode("utf-8"))
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"OpenRouter 返回 HTTP {exc.code}，请检查生图模型、访问权限和额度") from exc
    item = (result.get("data") or [{}])[0]
    if not item.get("b64_json"):
        raise RuntimeError("没有收到嵌入的图片数据，请选择支持 Images 接口的生图模型")
    data = base64.b64decode(item["b64_json"])
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    return data


def _gen_dashscope(prompt: str, negative: str, W: int, H: int) -> bytes:
    if not cfg("DASHSCOPE_API_KEY") and "dashscope" not in (cfg("OPENAI_BASE_URL") or ""):
        raise ValueError("请先使用百炼预设，或单独配置 DASHSCOPE_API_KEY")
    key = cfg("DASHSCOPE_API_KEY") or cfg("OPENAI_API_KEY")
    base = cfg("OPENAI_BASE_URL", "") or ""
    default_ep = ("https://dashscope-intl.aliyuncs.com" if "intl" in base else "https://dashscope.aliyuncs.com") + \
        "/api/v1/services/aigc/multimodal-generation/generation"
    endpoint = cfg("DASHSCOPE_IMAGE_ENDPOINT", default_ep)
    body = {"model": cfg("DASHSCOPE_IMAGE_MODEL", "qwen-image-2.0"),
            "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
            "parameters": {"size": dashscope_size(W, H), "negative_prompt": negative[:480], "prompt_extend": False,
                           "watermark": False, "n": 1}}
    req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=240) as r:  # noqa: S310
            res = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"百炼生图失败（HTTP {e.code}）：{detail}")
    if res.get("code"):
        raise RuntimeError(f"百炼生图失败：{res.get('code')} {res.get('message')}")
    url = res["output"]["choices"][0]["message"]["content"][0]["image"]
    return _download(url)          # 百炼的图片链接 24 小时后失效，所以立刻下载到本地


def _gen_local(W: int, H: int, palette: List[str]) -> bytes:
    """不花钱的本地占位背景：主色渐变 + 一个柔和的强调色圆形。"""
    pal = [c for c in palette if _hex_ok(c)] or DEFAULT_PALETTE
    c0 = _rgb(pal[0])
    c1 = _rgb(pal[1]) if len(pal) > 1 else c0
    accent = _rgb(max(pal, key=_saturation))
    w, h = W // 2, H // 2
    top = tuple(int(c0[i] * 0.92 + c1[i] * 0.08) for i in range(3))
    bottom = tuple(int(c0[i] * 0.72 + c1[i] * 0.28) for i in range(3))
    grad = Image.linear_gradient("L").resize((w, h))
    img = Image.composite(Image.new("RGB", (w, h), bottom), Image.new("RGB", (w, h), top), grad)
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    r = int(min(w, h) * 0.42)
    ImageDraw.Draw(glow).ellipse([w - r * 1.4, h - r * 1.6, w + r * 0.6, h + r * 0.4], fill=accent + (70,))
    glow = glow.filter(ImageFilter.GaussianBlur(r * 0.25))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def make_background(b: Dict[str, str], style: Dict[str, Any], W: int, H: int, provider: Optional[str],
                    notes: str = "", client: Any = None) -> Dict[str, Any]:
    used = resolve_provider(provider)
    prompt, negative = write_visual_prompt(b, style, notes, client if used != "local" else None)
    note = ""
    try:
        if used == "openai":
            data = _gen_openai(prompt, W, H)
        elif used == "openrouter":
            data = _gen_openrouter(prompt, W, H)
        elif used == "dashscope":
            data = _gen_dashscope(prompt, negative, W, H)
        else:
            data = _gen_local(W, H, style.get("palette", []))
    except Exception as e:  # noqa: BLE001  生图失败不影响排版，退回本地占位背景
        note = f"{used} 生图失败，已改用本地占位背景：{e}"
        used = "local"
        data = _gen_local(W, H, style.get("palette", []))
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    name = f"bg_{uuid.uuid4().hex[:12]}.png"
    with Image.open(io.BytesIO(data)) as im:   # 统一转成 PNG 存本地
        im.convert("RGB").save(GEN_DIR / name, "PNG")
    return {"image": f"/files/generated/{name}", "provider": used, "prompt": prompt, "note": note}


# ---------------------------------------------------------------------------
# 生成 & 改稿
# ---------------------------------------------------------------------------
class GateError(ValueError):
    pass


def generate_poster(state: Dict[str, Any], provider: Optional[str] = None, notes: str = "") -> Dict[str, Any]:
    miss = missing_for_generation(state)
    if miss:
        raise GateError("还不能生成，缺少：" + "、".join(miss))
    b = clean_brief(state.get("brief"))
    refs = valid_references(state)
    style = merge_style(refs, b.get("theme", ""))
    lib_ex, used = library_examples(refs, style)
    style["examples"] = style.get("examples", []) + lib_ex
    W, H = canvas_for(b["aspect"])
    client = rc.get_llm_client() if has_key() else None
    notes = notes or ""
    with ThreadPoolExecutor(max_workers=2) as pool:      # 排版和生图同时做，省时间
        f_layout = pool.submit(compose_layout, b, style, W, H, notes, client)
        f_bg = pool.submit(make_background, b, style, W, H, provider, notes, client)
        elements, bg_color, layout_note = f_layout.result()
        bg = f_bg.result()
    return {
        "version": 1, "aspect": b["aspect"], "width": W, "height": H,
        "background": {"color": bg_color, "image": bg["image"], "provider": bg["provider"], "prompt": bg["prompt"]},
        "palette": style.get("palette", []), "elements": elements,
        "sources": {"references": [r.get("id") for r in refs], "library": used,
                    "style_tags": style.get("style_tags", [])},
        "notes": [n for n in (layout_note, bg.get("note")) if n],
        "created_at": int(time.time()),
    }


def regenerate_background(poster: Dict[str, Any], state: Dict[str, Any], provider: Optional[str] = None,
                          notes: str = "") -> Dict[str, Any]:
    b = clean_brief(state.get("brief"))
    if not b["title"]:
        b["title"] = next((e["text"] for e in poster.get("elements", []) if e.get("role") == "title"), "海报")
    style = merge_style(valid_references(state), b.get("theme", ""))
    if poster.get("palette"):
        style["palette"] = poster["palette"]
    W, H = int(poster.get("width", 1200)), int(poster.get("height", 1600))
    bg = make_background(b, style, W, H, provider, notes, rc.get_llm_client() if has_key() else None)
    new = json.loads(json.dumps(poster))
    new["background"].update({"image": bg["image"], "provider": bg["provider"], "prompt": bg["prompt"]})
    new["notes"] = [bg["note"]] if bg.get("note") else []
    return new


EDIT_SYSTEM = "你是海报排版助手，根据用户的一句话修改海报版式 JSON。只输出 JSON 对象。"


def edit_poster(poster: Dict[str, Any], instruction: str, client: Any = None) -> Dict[str, Any]:
    if not poster or not poster.get("elements"):
        raise ValueError("还没有海报，先生成一版再改。")
    client = client or rc.get_llm_client()
    W, H = int(poster["width"]), int(poster["height"])
    user = (f"画布：宽 {W}px × 高 {H}px。\n可用颜色：{poster.get('palette', [])}\n"
            f"当前背景色：{poster.get('background', {}).get('color')}\n"
            f"当前元素（数组顺序 = 图层顺序）：{json.dumps(poster['elements'], ensure_ascii=False)}\n\n"
            f"修改要求：{instruction}\n\n"
            "规则：只改和要求相关的元素与属性，其余元素的所有字段（包括 id 和文字）保持完全不变；"
            "除非用户要求，不要改文字内容；坐标仍是 0-1 比例，font_size 是像素。\n"
            "输出完整结果：{\"background_color\": \"#RRGGBB\", \"elements\": [...], \"summary\": \"一句话说明改了什么\"}")
    res = chat_json(client, EDIT_SYSTEM, user, temperature=0.2)
    bg = res.get("background_color") if _hex_ok(res.get("background_color")) else poster["background"].get("color", "#FFFFFF")
    els = normalize_elements(res.get("elements"), W, H, poster.get("palette", []), bg)
    if not els:
        raise RuntimeError("模型返回的版式是空的，没有应用。")
    new = json.loads(json.dumps(poster))
    new["elements"] = els
    new["background"]["color"] = bg.upper()
    new["last_edit"] = str(res.get("summary") or instruction)[:200]
    return new


# ---------------------------------------------------------------------------
# 对话 Agent（chat.completions 工具调用，OpenAI 与百炼兼容模式都支持）
# ---------------------------------------------------------------------------
def agent_tools() -> List[Dict[str, Any]]:
    props = {k: {"type": "string", "description": label} for k, label in BRIEF_FIELDS if k != "aspect"}
    props["aspect"] = {"type": "string", "enum": list(CANVAS), "description": "画幅。A4/A3 等用 1:1.414(A系竖版)；小红书用 3:4"}
    tools = [
        {"type": "function", "function": {
            "name": "update_poster_brief",
            "description": "记录用户明确给出的海报内容和画幅。只填用户说过的字段，不要编造时间、地点等事实；要清空某项就传空字符串。",
            "parameters": {"type": "object", "properties": props, "required": []}}},
        {"type": "function", "function": {
            "name": "generate_poster",
            "description": "按需求档案和参考图风格生成一版可编辑海报（背景图 + 文字版式）。必填项齐全且用户同意后才调用。",
            "parameters": {"type": "object", "properties": {
                "style_notes": {"type": "string", "description": "用户对画面、配色、排版的额外要求，可留空"}}, "required": []}}},
        {"type": "function", "function": {
            "name": "edit_poster",
            "description": "按用户的一句话修改当前海报的版式（字号、位置、颜色、对齐、色块等）。",
            "parameters": {"type": "object", "properties": {
                "instruction": {"type": "string", "description": "修改要求，如“标题再大一点，放到画面中间”"}},
                "required": ["instruction"]}}},
    ]
    rag = [t for t in prt.get_tool_defs(include_knowledge=knowledge_ready())
           if (t["name"] == "search_poster_library" and prt.list_libraries())
           or (t["name"] == "search_design_knowledge" and knowledge_ready())]
    return tools + prt.as_chat_completions_tools(rag)


def _ref_digest(refs: List[Dict[str, Any]]) -> str:
    lines = []
    for i, r in enumerate(refs, 1):
        p = r.get("profile") or {}
        colors = " ".join(c["hex"] for c in r["palette_info"].get("palette", [])[:4])
        lines.append(f"参考图{i}：{p.get('summary') or '（未生成档案）'}；版式 {p.get('layout', '')}；字体 {p.get('typography', '')}；"
                     f"风格 {'、'.join(p.get('style_tags', [])) or '未判断'}；主色 {colors}；画幅 {r.get('aspect', '')}")
    return "\n".join(lines) or "（还没有上传参考图）"


def system_prompt(state: Dict[str, Any]) -> str:
    b = clean_brief(state.get("brief"))
    miss = missing_for_generation(state)
    poster = state.get("poster") or {}
    if poster.get("elements"):
        els = "；".join(f"{e['id']}({e['type']}{'：' + e['text'][:16] if e.get('text') else ''})" for e in poster["elements"][:12])
        poster_line = f"已生成，画幅 {poster.get('aspect')}，元素：{els}"
    else:
        poster_line = "还没有生成"
    return (
        "你是「海报设计 Agent」，帮用户把参考海报的风格解构出来，并快速生成可以在界面上直接编辑的新海报。\n"
        "工作流程（必须遵守）：\n"
        "1. 参考：用户在左侧上传参考图后，系统会自动解构，档案见下方。用户想找相似参考或问是什么流派时，"
        "调用 search_poster_library / search_design_knowledge，回答时注明出处，不要编造参考或流派。\n"
        "2. 需求：用户说出海报内容时，用 update_poster_brief 记录。只记录用户明确说过的内容。\n"
        f"3. 门禁：目前{'还缺：' + '、'.join(miss) if miss else '必填项已齐全'}。缺项时一次只问 1–2 个最关键的问题；"
        "齐全后先用两三句话复述方案（风格、配色、版式），用户同意再调用 generate_poster。\n"
        "4. 改稿：海报生成后，用户提出修改时调用 edit_poster；要换背景图就再调用 generate_poster 并在 style_notes 写明要求。\n"
        "回答用中文，简短具体，不要输出 JSON。\n\n"
        f"当前需求档案：{json.dumps({BRIEF_LABELS[k]: v for k, v in b.items() if v}, ensure_ascii=False) or '（空）'}\n"
        f"参考图风格档案：\n{_ref_digest(valid_references(state))}\n"
        f"当前海报：{poster_line}"
    )


def _short_results(res: Dict[str, Any]) -> Dict[str, Any]:
    keep = ("rank", "file", "出处", "category", "aspect", "summary", "style_tags", "score", "image_sim", "text_sim")
    out = {k: v for k, v in res.items() if k not in ("results",)}
    out["results"] = [{k: r.get(k) for k in keep} for r in res.get("results", [])]
    return out


def execute_tool(name: str, arguments: str, state: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        args = {}
    step = {"tool": name, "ok": True, "label": name}
    try:
        if name == "update_poster_brief":
            b = clean_brief(state.get("brief"))
            changed = []
            for k, _ in BRIEF_FIELDS:
                if k in args and isinstance(args[k], str):
                    v = normalize_aspect(args[k]) if k == "aspect" else args[k].strip()
                    if k == "aspect" and args[k].strip() and not v:
                        continue
                    if v != b.get(k):
                        b[k] = v
                        changed.append(BRIEF_LABELS[k])
            state["brief"] = b
            miss = missing_for_generation(state)
            step["label"] = "更新需求：" + ("、".join(changed) if changed else "无变化")
            return {"brief": b, "missing": miss}, step
        if name == "search_poster_library":
            refs = valid_references(state)
            ctx = {"reference_image_path": str(upload_path(refs[0]["id"])) if refs and upload_path(refs[0].get("id", "")) else None}
            res = prt.run_tool(name, args, context=ctx)
            if res.get("error"):
                raise RuntimeError(res["error"])
            for r in res.get("results", []):
                r["url"] = "/asset/" + r["asset_path"]
            state["retrieved"] = res.get("results", [])
            best = res.get("results", [{}])[0].get("score") if res.get("results") else None
            step["label"] = f"检索参考库：找到 {len(res.get('results', []))} 张" + (f"（{res.get('mode')}）" if res.get("mode") else "")
            if not res.get("results") and res.get("message"):
                step["label"] += "，" + res["message"][:40]
            return _short_results(res), step
        if name == "search_design_knowledge":
            res = prt.run_tool(name, args)
            if res.get("error"):
                raise RuntimeError(res["error"])
            state["lineage"] = res.get("results", [])
            step["label"] = "查流派：" + ("、".join(r["heading"] for r in res.get("results", [])) or "没有相关词条")
            return res, step
        if name == "generate_poster":
            poster = generate_poster(state, state.get("image_provider"), args.get("style_notes", ""))
            state["poster"] = poster
            state["poster_changed"] = True
            src = {"openai": "OpenAI 生图", "openrouter": "OpenRouter 生图", "dashscope": "百炼生图", "local": "本地占位"}[poster["background"]["provider"]]
            step["label"] = f"生成海报：{len(poster['elements'])} 个可编辑元素，背景来自{src}"
            return {"ok": True, "elements": [{"id": e["id"], "type": e["type"], "text": e.get("text", "")[:30]} for e in poster["elements"]],
                    "background": poster["background"]["provider"], "notes": poster.get("notes", [])}, step
        if name == "edit_poster":
            poster = edit_poster(state.get("poster") or {}, args.get("instruction", ""))
            state["poster"] = poster
            state["poster_changed"] = True
            step["label"] = "修改版式：" + poster.get("last_edit", "")[:40]
            return {"ok": True, "summary": poster.get("last_edit", "")}, step
        raise RuntimeError(f"未知工具 {name}")
    except Exception as e:  # noqa: BLE001
        step.update(ok=False, label=f"{name} 失败：{str(e)[:80]}")
        return {"error": str(e)}, step


def sanitize_history(history: Any) -> List[Dict[str, Any]]:
    out = []
    for m in history or []:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "tool"):
            continue
        if m["role"] == "tool":
            if m.get("tool_call_id"):
                out.append({"role": "tool", "tool_call_id": str(m["tool_call_id"]), "content": str(m.get("content", ""))[:6000]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": m["tool_calls"]})
        else:
            out.append({"role": m["role"], "content": str(m.get("content", ""))[:4000]})
    return out


def trim_history(history: List[Dict[str, Any]], keep: int = 40) -> List[Dict[str, Any]]:
    if len(history) <= keep:
        return history
    cut = len(history) - keep
    while cut < len(history) and history[cut]["role"] != "user":
        cut += 1           # 从一条用户消息开始截，保证工具调用和结果成对
    return history[cut:]


def run_agent_turn(text: str, history: Any, state: Dict[str, Any], client: Any = None) -> Dict[str, Any]:
    client = client or rc.get_llm_client()
    history = sanitize_history(history)
    history.append({"role": "user", "content": text[:4000]})
    state["poster_changed"] = False
    steps: List[Dict[str, Any]] = []
    tools = agent_tools()
    reply = ""
    for _ in range(6):
        msgs = [{"role": "system", "content": system_prompt(state)}] + history
        resp = client.chat.completions.create(model=chat_model(), messages=msgs, tools=tools, temperature=0.4)
        msg = resp.choices[0].message
        calls = getattr(msg, "tool_calls", None) or []
        if not calls:
            reply = msg.content or ""
            history.append({"role": "assistant", "content": reply})
            break
        history.append({"role": "assistant", "content": msg.content or "",
                        "tool_calls": [{"id": c.id, "type": "function",
                                        "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                                       for c in calls]})
        for c in calls:
            result, step = execute_tool(c.function.name, c.function.arguments, state)
            steps.append(step)
            history.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result, ensure_ascii=False)[:6000]})
    else:
        reply = "（这一轮调用的步骤太多，先停在这里。你可以继续告诉我下一步。）"
        history.append({"role": "assistant", "content": reply})
    return {"reply": reply, "steps": steps, "history": trim_history(history), "state": state}
