"""
poster_rag_tools.py —— 检索函数 + Agent 工具定义 + 命令行测试 / 评测

给 Agent 用（和课件 music_composer_agent.py 的写法一致）：
    from poster_rag_tools import get_tool_defs, run_tool
    tools = [UPDATE_BRIEF_TOOL] + get_tool_defs()               # 交给 client.responses.create(tools=...)
    result = run_tool(call.name, call.arguments,
                      context={"reference_image_path": "uploads/ref.jpg"})   # 参考图路径由程序传，不让模型编

命令行自测：
    python poster_rag_tools.py search --text "大面积留白、左对齐的展览海报"
    python poster_rag_tools.py search --image my_ref.jpg --top-k 5
    python poster_rag_tools.py knowledge "瑞士国际主义风格有什么特点"
    python poster_rag_tools.py evaluate test_queries.csv        # 课件清单第⑤条：用真实问题测准确率
    python poster_rag_tools.py tools                            # 打印工具定义
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

import rag_core as rc

# ---------------------------------------------------------------------------
# 检索参数
# ---------------------------------------------------------------------------
# 两个通道的默认权重（图像, 文本），按查询方式区分：
#   以文搜图：查询本身是文字，“文字对档案文字”最直接；CLIP 图文通道擅长颜色、物体等直观概念，
#            对“左对齐网格”“层级清晰”这类抽象说法较弱，所以文本为主。
#   以图搜图：参考图本身是最主要的信号，图像通道为主；query_text（参考图的解构摘要）做补充。
DEFAULT_WEIGHTS = {
    "text_query": (0.4, 0.6),
    "image_query": (0.7, 0.3),
}


def _env_float(name: str) -> Optional[float]:
    v = rc.env(name)
    return float(v) if v is not None else None


# 拒答阈值：默认不设（None = 不拒答）。先用 evaluate 看分数分布，再写进 .env。
# 三种查询方式的分数量级不同，所以分开设。
MIN_SCORE_IMAGE_QUERY = _env_float("MIN_SCORE_IMAGE_QUERY")   # 以图搜图：参考图 vs 库内图（CLIP）
MIN_SCORE_TEXT_QUERY = _env_float("MIN_SCORE_TEXT_QUERY")     # 以文搜图：查询文字 vs 档案文字（文本向量）
MIN_SCORE_CLIP_TEXT = _env_float("MIN_SCORE_CLIP_TEXT")       # 以文搜图但库里没有文本向量时（CLIP 图文）
MIN_SCORE_KNOWLEDGE = _env_float("MIN_SCORE_KNOWLEDGE")       # 知识库

# ---------------------------------------------------------------------------
# 索引加载（加载一次后缓存在内存里）
# ---------------------------------------------------------------------------
_LIBS: Dict[str, Dict[str, Any]] = {}
_KNOWLEDGE: Optional[Dict[str, Any]] = None


def list_libraries() -> List[str]:
    if not rc.INDEX_DIR.exists():
        return []
    libs = sorted(p.name for p in rc.INDEX_DIR.iterdir()
                  if p.is_dir() and not p.name.startswith(("_", ".")) and (p / "records.json").exists())
    return (["mine"] if "mine" in libs else []) + [x for x in libs if x != "mine"]


def load_library(name: str) -> Dict[str, Any]:
    if name not in _LIBS:
        records, vecs, meta = rc.load_index(rc.INDEX_DIR / name)
        _LIBS[name] = {"records": records, "image": vecs.get("image_vecs"),
                       "text": vecs.get("text_vecs"), "meta": meta}
    return _LIBS[name]


def load_knowledge() -> Dict[str, Any]:
    global _KNOWLEDGE
    if _KNOWLEDGE is None:
        records, vecs, meta = rc.load_index(rc.KNOWLEDGE_INDEX_DIR)
        _KNOWLEDGE = {"records": records, "text": vecs.get("text_vecs"), "meta": meta}
    return _KNOWLEDGE


def reload_indexes() -> None:
    """重建索引后调用（或重启程序）。"""
    global _KNOWLEDGE
    _LIBS.clear()
    _KNOWLEDGE = None


def _check_same_model(kind: str, built_with: Optional[str], using: str, built_dim: Optional[int],
                      vec_dim: Optional[int]) -> None:
    """课件第 29 页：建索引和提问检索必须用同一个 Embedding 模型。这里直接拦住。"""
    if built_with and built_with != using:
        raise ValueError(f"{kind}向量建库时用的是「{built_with}」，现在配置的是「{using}」。"
                         f"建库和检索必须用同一个 Embedding 模型：请改回 .env 里的设置，或重新建库。")
    if built_dim and vec_dim and built_dim != vec_dim:
        raise ValueError(f"{kind}向量维度不一致（库里 {built_dim} 维，查询 {vec_dim} 维），请重新建库。")


def _zscore(s: np.ndarray) -> np.ndarray:
    if len(s) < 2:
        return np.zeros_like(s)
    sd = float(s.std())
    return (s - s.mean()) / sd if sd > 1e-6 else np.zeros_like(s)


def _match(value: Any, cond: Union[None, str, Sequence[str]]) -> bool:
    if cond in (None, "", []):
        return True
    if isinstance(cond, str):
        return value == cond
    return value in cond


def _source_line(r: Dict[str, Any]) -> str:
    parts = [x for x in (r.get("designer"), r.get("year"), r.get("source")) if x]
    return " · ".join(parts) if parts else "未登记出处"


def _result_card(r: Dict[str, Any], rank: int, score: float,
                 image_sim: Optional[float], text_sim: Optional[float]) -> Dict[str, Any]:
    p = r.get("profile") or {}
    return {
        "rank": rank,
        "id": r["id"],
        "file": r["file"],
        "asset_path": r["asset_path"],
        "title": r.get("title", ""),
        "出处": _source_line(r),
        "category": r["category"],
        "aspect": r["aspect"],
        "temperature": r["temperature"],
        "palette": [c["hex"] for c in r.get("palette", [])[:5]],
        "score": round(float(score), 4),
        "image_sim": None if image_sim is None else round(float(image_sim), 4),
        "text_sim": None if text_sim is None else round(float(text_sim), 4),
        "summary": p.get("summary", ""),
        "style_tags": p.get("style_tags", []),
        "layout": p.get("layout", ""),
        "hierarchy": p.get("hierarchy", ""),
        "typography": p.get("typography", ""),
        "imagery": p.get("imagery", ""),
        "whitespace": p.get("whitespace", ""),
        "mood": p.get("mood", []),
        "layout_boxes": p.get("layout_boxes", []),
        "notes": r.get("notes", ""),
    }


def asset_abspath(result: Dict[str, Any]) -> str:
    """界面显示图片用：st.image(asset_abspath(r))"""
    return str(rc.abs_from_project(result["asset_path"]))


# ---------------------------------------------------------------------------
# 检索 1：海报图库
# ---------------------------------------------------------------------------
def search_poster_library(query_text: Optional[str] = None,
                          query_image_path: Optional[Union[str, Path]] = None,
                          library: Optional[str] = None,
                          category: Union[None, str, Sequence[str]] = None,
                          aspect: Union[None, str, Sequence[str]] = None,
                          temperature: Union[None, str, Sequence[str]] = None,
                          top_k: int = 3,
                          w_image: Optional[float] = None,
                          w_text: Optional[float] = None,
                          min_score: Optional[float] = None,
                          exclude_self: bool = True) -> Dict[str, Any]:
    """
    三种用法：
      - 只给 query_text           → 以文搜图（CLIP 图文通道 + 档案文本通道）
      - 只给 query_image_path     → 以图搜图（CLIP 图像通道）
      - 两个都给                   → 以图搜图 + 文本通道（query_text 可填参考图的解构摘要）
    先按 category / aspect / temperature 筛选，再算相似度；两个通道的分数先各自标准化再加权。
    """
    if not query_text and not query_image_path:
        return {"error": "query_text 和 query_image_path 至少给一个"}
    libs = list_libraries()
    library = library or (libs[0] if libs else "mine")
    lib = load_library(library)
    records, meta = lib["records"], lib["meta"]
    top_k = max(1, min(int(top_k or 3), 20))

    # ---- 元数据筛选 ----
    mask = np.array([_match(r["category"], category) and _match(r["aspect"], aspect)
                     and _match(r["temperature"], temperature) for r in records], dtype=bool)
    note = ""
    if query_image_path and exclude_self:
        try:
            q_sha = rc.file_sha1(query_image_path)
            same = np.array([r.get("sha1") == q_sha for r in records], dtype=bool)
            if same.any():
                mask &= ~same
                note = "参考图本身就在库里，已从结果中排除。"
        except OSError:
            pass
    idx = np.where(mask)[0]
    base = {"library": library, "query": {"text": query_text, "image": str(query_image_path) if query_image_path else None,
                                          "category": category, "aspect": aspect, "temperature": temperature}}
    if len(idx) == 0:
        return {**base, "results": [], "message": "按这些筛选条件，库里没有海报。可以放宽类别/画幅/冷暖条件再试。"}

    # ---- 计算各通道相似度 ----
    channels: Dict[str, np.ndarray] = {}
    if lib["image"] is not None:
        img_emb = rc.get_image_embedder()
        if query_image_path:
            q = img_emb.embed_images([query_image_path])[0]
        else:
            q = img_emb.embed_texts([query_text])[0]
        _check_same_model("图像", meta.get("image_model"), img_emb.model_name, meta.get("image_dim"), len(q))
        channels["image"] = lib["image"][idx] @ q
    if lib["text"] is not None and query_text:
        txt_emb = rc.get_text_embedder()
        q = txt_emb.embed([query_text])[0]
        _check_same_model("文本", meta.get("text_model"), txt_emb.model_name, meta.get("text_dim"), len(q))
        channels["text"] = lib["text"][idx] @ q
    if not channels:
        return {**base, "error": "这个库既没有图像向量也没有文本向量，请重新建库。"}

    # ---- 融合：两个通道量级不同（CLIP 图文分数通常远低于文本-文本分数），先 z-score 再加权 ----
    weights_used = None
    if len(channels) == 2:
        dwi, dwt = DEFAULT_WEIGHTS["image_query" if query_image_path else "text_query"]
        wi = dwi if w_image is None else w_image
        wt = dwt if w_text is None else w_text
        weights_used = {"image": wi, "text": wt}
        fused = wi * _zscore(channels["image"]) + wt * _zscore(channels["text"])
    else:
        fused = next(iter(channels.values()))

    # ---- 拒答判断用“主通道”的原始分数 ----
    if query_image_path:
        mode, main, default_thr = "以图搜图", channels.get("image"), MIN_SCORE_IMAGE_QUERY
    elif "text" in channels:
        mode, main, default_thr = "以文搜图", channels["text"], MIN_SCORE_TEXT_QUERY
    else:
        mode, main, default_thr = "以文搜图(仅CLIP)", channels["image"], MIN_SCORE_CLIP_TEXT
    threshold = default_thr if min_score is None else min_score
    best_raw = float(main.max()) if main is not None else None

    order = np.argsort(-fused)[:top_k]
    results = [_result_card(records[idx[o]], rank + 1, fused[o],
                            channels["image"][o] if "image" in channels else None,
                            channels["text"][o] if "text" in channels else None)
               for rank, o in enumerate(order)]
    out = {**base, "mode": mode, "channels": list(channels), "weights": weights_used,
           "best_raw_score": None if best_raw is None else round(best_raw, 4),
           "threshold": threshold, "results": results}
    if threshold is not None and best_raw is not None and best_raw < threshold:
        out["results"] = []
        out["message"] = f"库里没有足够相近的参考（最高相似度 {best_raw:.3f} 低于阈值 {threshold}）。请如实告诉用户，不要编造参考。"
    if note:
        out["note"] = note
    return out


# ---------------------------------------------------------------------------
# 检索 2：设计知识库（风格溯源）
# ---------------------------------------------------------------------------
def search_design_knowledge(query: str, top_k: int = 3, min_score: Optional[float] = None) -> Dict[str, Any]:
    if not query:
        return {"error": "query 不能为空"}
    kb = load_knowledge()
    emb = rc.get_text_embedder()
    q = emb.embed([query])[0]
    _check_same_model("文本", kb["meta"].get("text_model"), emb.model_name, kb["meta"].get("text_dim"), len(q))
    sims = kb["text"] @ q
    order = np.argsort(-sims)[:max(1, min(int(top_k or 3), 10))]
    threshold = MIN_SCORE_KNOWLEDGE if min_score is None else min_score
    best = float(sims.max())
    results = [{"rank": i + 1, "heading": kb["records"][o]["heading"], "text": kb["records"][o]["text"],
                "source": kb["records"][o]["source"], "score": round(float(sims[o]), 4)}
               for i, o in enumerate(order)]
    out = {"query": query, "best_raw_score": round(best, 4), "threshold": threshold, "results": results}
    if threshold is not None and best < threshold:
        out["results"] = []
        out["message"] = f"知识库里没有相关词条（最高相似度 {best:.3f} 低于阈值 {threshold}）。请说明知识库未覆盖，不要凭印象断言流派。"
    return out


# ---------------------------------------------------------------------------
# Agent 工具定义（课件用的 Responses API 格式）+ 分发函数
# ---------------------------------------------------------------------------
def get_tool_defs(include_knowledge: bool = True) -> List[Dict[str, Any]]:
    """根据已建好的索引生成工具说明：库名、类别都写进 enum，模型就不会瞎填筛选值。"""
    libs = list_libraries() or ["mine"]
    categories: List[str] = []
    for name in libs:
        try:
            categories += [c for c in load_library(name)["meta"].get("categories", {}) if c not in categories]
        except FileNotFoundError:
            pass
    props: Dict[str, Any] = {
        "query_text": {"type": "string",
                       "description": "中文风格描述，例如“大面积留白、左对齐网格的展览海报”。以图搜图时可以填参考图的解构摘要，让文字特征也参与排序。"},
        "use_reference_image": {"type": "boolean",
                                "description": "是否用用户本轮上传的参考图做以图搜图（图片路径由系统提供，不需要你填写）。"},
        "library": {"type": "string", "enum": libs,
                    "description": "检索哪个库。mine 是用户自己收藏的海报；其他是公开数据集子库。默认 mine。"},
        "aspect": {"type": "string", "enum": rc.ASPECT_LABELS, "description": "只看某种画幅（可选）"},
        "temperature": {"type": "string", "enum": rc.TEMPERATURE_LABELS, "description": "只看某种冷暖倾向（可选）"},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 8, "description": "返回几张，默认 3"},
    }
    if categories:
        props["category"] = {"type": "string", "enum": categories, "description": "只看某个类别（可选）"}
    tools = [{
        "type": "function",
        "name": "search_poster_library",
        "description": ("在本地海报参考库里检索风格相近的海报（多模态 RAG）。"
                        "用户上传参考图时用 use_reference_image=true 以图搜图；用户用文字描述风格时用 query_text 以文搜图。"
                        "返回每张海报的出处、主色、风格档案和版式框 layout_boxes（0-1 比例坐标），可作为生成新版式的参考样例。"
                        "向用户展示时必须注明出处；results 为空时如实说明库里没有相近参考，不要编造。"),
        "parameters": {"type": "object", "properties": props, "required": []},
    }]
    if include_knowledge:
        tools.append({
            "type": "function",
            "name": "search_design_knowledge",
            "description": ("检索本地设计知识库（风格流派、排版原理），用于解释一张海报属于什么风格、依据是什么。"
                            "查询词用检索到的风格档案里的特征，例如“严格网格 左对齐 无衬线 客观摄影”。回答时注明依据的词条标题。"),
            "parameters": {"type": "object",
                           "properties": {"query": {"type": "string", "description": "要查的风格特征或流派名"},
                                          "top_k": {"type": "integer", "minimum": 1, "maximum": 5}},
                           "required": ["query"]},
        })
    return tools


def as_chat_completions_tools(tool_defs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """如果你的 Agent 用的是 chat.completions 接口，用这个转换一下格式。"""
    return [{"type": "function", "function": {k: v for k, v in t.items() if k != "type"}} for t in tool_defs]


def run_tool(name: str, arguments: Union[str, Dict[str, Any], None],
             context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """统一分发。出错时返回 {"error": ...}，不让 Agent 的对话循环崩掉。"""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        if name == "search_poster_library":
            ref = None
            if args.get("use_reference_image"):
                ref = (context or {}).get("reference_image_path")
                if not ref:
                    return {"error": "用户还没有上传参考图，请先请用户上传，或改用 query_text 文字检索。"}
            return search_poster_library(query_text=args.get("query_text"), query_image_path=ref,
                                         library=args.get("library"), category=args.get("category"),
                                         aspect=args.get("aspect"), temperature=args.get("temperature"),
                                         top_k=args.get("top_k", 3))
        if name == "search_design_knowledge":
            return search_design_knowledge(args.get("query", ""), top_k=args.get("top_k", 3))
        return {"error": f"未知工具：{name}"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# 命令行：search / knowledge / evaluate / tools
# ---------------------------------------------------------------------------
def _print_poster_results(res: Dict[str, Any]) -> None:
    if res.get("error"):
        print("✗", res["error"])
        return
    print(f"库「{res['library']}」 | {res.get('mode', '')} | 通道 {res.get('channels')} 权重 {res.get('weights')} | "
          f"主通道最高分 {res.get('best_raw_score')} | 阈值 {res.get('threshold')}")
    if res.get("note"):
        print("ℹ", res["note"])
    if not res["results"]:
        print("（无结果）", res.get("message", ""))
    for r in res["results"]:
        print(f"\n#{r['rank']}  {r['file']}  [{r['category']} · {r['aspect']} · {r['temperature']}]")
        print(f"    综合 {r['score']}  图像 {r['image_sim']}  文本 {r['text_sim']}")
        print(f"    出处：{r['出处']}   主色：{' '.join(r['palette'][:3])}")
        if r["summary"]:
            print(f"    档案：{r['summary']}  风格：{'、'.join(r['style_tags']) or '—'}")


def _evaluate(csv_path: Path, top_k: int) -> None:
    """
    test_queries.csv 列：type, query, expected, library(可选), note(可选)
      type     = text / image / knowledge
      query    = 文字；image 类型填图片路径（相对项目根目录）
      expected = 期望命中的文件名或词条标题，多个用 ; 分隔；留空 = 这是“库里不该有结果”的反例，用来定阈值
    """
    rows = rc.read_csv_any(csv_path)
    stats: Dict[str, Dict[str, List[float]]] = {}
    hits = totals = 0
    for row in rows:
        qtype, query = row.get("type", "text").strip().lower(), row.get("query", "")
        expected = [e.strip() for e in row.get("expected", "").replace("；", ";").split(";") if e.strip()]
        if not query:
            continue
        if qtype == "knowledge":
            res = search_design_knowledge(query, top_k=top_k)
            got = [r["heading"] for r in res.get("results", [])]
            is_hit = lambda e, g: e == g  # noqa: E731
        else:
            kwargs = {"query_image_path": str(rc.abs_from_project(query))} if qtype == "image" else {"query_text": query}
            res = search_poster_library(library=row.get("library") or None, top_k=top_k, **kwargs)
            got = [r["file"] for r in res.get("results", [])]
            is_hit = lambda e, g: e == g or Path(g).name == e  # noqa: E731
        if res.get("error"):
            print(f"✗ [{qtype}] {query} → {res['error']}")
            continue
        best = res.get("best_raw_score")
        s = stats.setdefault(qtype, {"pos": [], "neg": []})
        if expected:
            rank = next((i + 1 for i, g in enumerate(got) if any(is_hit(e, g) for e in expected)), None)
            totals += 1
            hits += rank is not None
            if rank == 1 and best is not None:
                s["pos"].append(best)
            print(f"{'✓' if rank else '✗'} [{qtype}] {query[:30]}  命中名次 {rank or '—'}  最高分 {best}  前{top_k}: {got}")
        else:
            if best is not None:
                s["neg"].append(best)
            rejected = not got
            print(f"{'✓' if rejected else '·'} [{qtype}·反例] {query[:30]}  最高分 {best}  "
                  f"{'已拒答' if rejected else '未拒答（阈值未设或偏低）'}")
    if totals:
        print(f"\nHit@{top_k}：{hits}/{totals} = {hits / totals:.0%}")
    env_name = {"image": "MIN_SCORE_IMAGE_QUERY", "text": "MIN_SCORE_TEXT_QUERY", "knowledge": "MIN_SCORE_KNOWLEDGE"}
    for qtype, s in stats.items():
        if s["pos"] and s["neg"]:
            lo_pos, hi_neg = min(s["pos"]), max(s["neg"])
            if hi_neg < lo_pos:
                print(f"阈值建议（{qtype}）：正例最低 {lo_pos:.3f}，反例最高 {hi_neg:.3f} → "
                      f"{env_name.get(qtype, '')}={(lo_pos + hi_neg) / 2:.3f}")
            else:
                print(f"阈值建议（{qtype}）：正例最低 {lo_pos:.3f} ≤ 反例最高 {hi_neg:.3f}，分数有重叠，"
                      f"单靠阈值分不开，先改进档案描述或增加样本。")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="海报 RAG 检索测试")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="检索海报图库")
    s.add_argument("--text")
    s.add_argument("--image")
    s.add_argument("--library")
    s.add_argument("--category")
    s.add_argument("--aspect")
    s.add_argument("--temperature")
    s.add_argument("--top-k", type=int, default=3)
    s.add_argument("--json", action="store_true", help="输出原始 JSON（就是 Agent 拿到的内容）")
    k = sub.add_parser("knowledge", help="检索设计知识库")
    k.add_argument("query")
    k.add_argument("--top-k", type=int, default=3)
    e = sub.add_parser("evaluate", help="用测试问题评估检索准确率并给出阈值建议")
    e.add_argument("csv", type=Path)
    e.add_argument("--top-k", type=int, default=3)
    sub.add_parser("tools", help="打印 Agent 工具定义")
    args = ap.parse_args(argv)
    try:
        return _run_cli(args)
    except (FileNotFoundError, ValueError, rc.SetupError) as e:
        print("✗", e)
        return 1


def _run_cli(args: argparse.Namespace) -> int:
    if args.cmd == "search":
        res = search_poster_library(query_text=args.text, query_image_path=args.image, library=args.library,
                                    category=args.category, aspect=args.aspect, temperature=args.temperature,
                                    top_k=args.top_k)
        print(json.dumps(res, ensure_ascii=False, indent=1)) if args.json else _print_poster_results(res)
    elif args.cmd == "knowledge":
        res = search_design_knowledge(args.query, top_k=args.top_k)
        print(f"最高分 {res['best_raw_score']} | 阈值 {res['threshold']}")
        if not res["results"]:
            print("（无结果）", res.get("message", ""))
        for r in res["results"]:
            print(f"\n#{r['rank']} 【{r['heading']}】 {r['score']}  ({r['source']})\n{r['text'][:200]}")
    elif args.cmd == "evaluate":
        _evaluate(args.csv, args.top_k)
    elif args.cmd == "tools":
        print(json.dumps(get_tool_defs(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
