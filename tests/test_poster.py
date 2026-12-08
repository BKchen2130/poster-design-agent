"""不连外网的课程演示测试。检索排序使用固定向量，不能作为模型准确率。"""
import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import app
import build_poster_index as builder
import poster_agent as agent
import poster_rag_tools as search
import rag_core as core


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "datasets/posters/demo"


class PosterTests(unittest.TestCase):
    def setUp(self):
        # 隔离用户的 Key、索引、上传图片、设置与规则排版生成的文件。
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for ctx in (
            patch.dict(os.environ, OPENAI_API_KEY="", OPENAI_BASE_URL="", IMAGE_GEN_PROVIDER="auto"),
            patch.multiple(agent, WORK_DIR=self.root, UPLOAD_DIR=self.root / "uploads", GEN_DIR=self.root / "generated"),
            patch.multiple(core, INDEX_DIR=self.root / "poster_index", CACHE_DIR=self.root / "cache",
                           KNOWLEDGE_INDEX_DIR=self.root / "kb", _LLM_CLIENT=None, _TEXT_EMBEDDER=None),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)
        search.reload_indexes()
        self.addCleanup(search.reload_indexes)
        self.web = app.app.test_client()

    def test_demo_project_and_background(self):
        with self.web.get("/") as home:
            self.assertEqual(home.status_code, 200)
            self.assertIn("OpenRouter", home.get_data(as_text=True))
        project = json.loads((ROOT / "examples/campus.json").read_text(encoding="utf-8"))
        self.assertEqual(project["app"], "poster-agent")
        poster = project["poster"]
        self.assertTrue(any(e.get("text") == project["brief"]["title"] for e in poster["elements"]))
        with self.web.get(poster["background"]["image"]) as bg:
            self.assertEqual(bg.status_code, 200)
        with self.web.get("/asset/requirements.txt") as invalid:
            self.assertEqual(invalid.status_code, 404)

    def test_missing_input_is_blocked(self):
        r = self.web.post("/api/generate", json={"state": {"brief": {"title": "校史展"}}})
        self.assertEqual(r.status_code, 400)
        self.assertIn("画幅", r.json["error"])
        self.assertIn("参考图", r.json["error"])
        self.assertEqual(agent.missing_for_generation({"brief": {"title": "展", "aspect": "3:4", "theme": "树影"}}), [])

    def test_real_upload_palette_and_local_generation(self):
        img = (DEMO / "展览/ref-a.jpg").read_bytes()
        up = self.web.post("/api/upload", json={"name": "ref-a.jpg", "data": base64.b64encode(img).decode()})
        self.assertEqual(up.status_code, 200)
        ref = self.web.post("/api/deconstruct", json={"id": up.json["id"]}).json
        self.assertEqual(ref["aspect"], "3:4")
        self.assertTrue(ref["palette_info"]["palette"])
        self.assertEqual(ref["profile"], {})
        brief = {"title": "校园印记", "aspect": "3:4", "location": "校史馆"}
        r = self.web.post("/api/generate", json={"state": {"brief": brief, "references": [ref]}})
        self.assertEqual(r.status_code, 200)
        p = r.json["poster"]
        self.assertEqual(p["background"]["provider"], "local")
        self.assertEqual((p["width"], p["height"]), (1200, 1600))
        self.assertTrue(any(el.get("text") == "校园印记" for el in p["elements"]))
        with self.web.get(p["background"]["image"]) as bg:
            with Image.open(io.BytesIO(bg.data)) as result:
                # 占位渐变以半分辨率保存，最终导出以画布尺寸为准。
                self.assertEqual(result.size, (600, 800))

    def test_router_address_and_ui_save(self):
        submitted = dict(OPENAI_API_KEY="dummy-value-for-tests", OPENAI_BASE_URL=core.ROUTER_BASE + "/chat/completions",
                         VISION_MODEL="gpt-4o-mini", CHAT_MODEL="gpt-4o-mini", TEXT_EMBED_MODEL="text-embedding-3-small")
        with patch.object(app, "write_env") as write, patch.object(app, "apply_env"):
            self.assertEqual(self.web.post("/api/settings", json={"values": submitted}).status_code, 200)
        saved = write.call_args.args[0]
        self.assertEqual(saved["OPENAI_BASE_URL"], core.ROUTER_BASE)
        self.assertEqual(saved["VISION_MODEL"], "openai/gpt-4o-mini")
        self.assertEqual(saved["TEXT_EMBED_MODEL"], "openai/text-embedding-3-small")
        self.assertEqual(core.clean_base_url("https://example.org/v1/"), "https://example.org/v1")
        self.assertEqual(self.web.post("/api/settings", json={"values": {"EMBED_BATCH": "0"}}).status_code, 400)

    def test_router_image_request_mock(self):
        data = (ROOT / "datasets/examples/campus.jpg").read_bytes()
        fake = io.BytesIO(json.dumps({"data": [{"b64_json": base64.b64encode(data).decode()}]}).encode())
        with patch.dict(os.environ, OPENAI_BASE_URL=core.ROUTER_BASE, OPENAI_API_KEY="dummy-value-for-tests"):
            self.assertEqual(agent.resolve_provider("auto"), "openrouter")
            with patch("urllib.request.urlopen", return_value=fake) as send:
                self.assertEqual(agent._gen_openrouter("建筑", 1200, 1600), data)
                req = send.call_args.args[0]
                self.assertEqual(req.full_url, core.ROUTER_BASE + "/images")
                self.assertEqual(json.loads(req.data)["aspect_ratio"], "3:4")
            with patch.dict(os.environ, IMAGE_GEN_PROVIDER="local"):
                self.assertEqual(agent.resolve_provider("auto"), "local")

    def test_agent_records_brief_then_requests_missing_info(self):
        client = Mock()
        call = SimpleNamespace(id="demo-call", function=SimpleNamespace(
            name="update_poster_brief", arguments=json.dumps({"title": "校园印记", "aspect": "3:4"})))
        def reply(calls, text):
            message = SimpleNamespace(tool_calls=calls, content=text)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])
        client.chat.completions.create.side_effect = [reply([call], ""), reply([], "你想要什么主题？")]
        result = agent.run_agent_turn("3:4 海报，标题校园印记", [], {}, client)
        self.assertEqual(result["state"]["brief"]["title"], "校园印记")
        self.assertEqual(len(agent.missing_for_generation(result["state"])), 1)
        self.assertEqual(result["steps"][0]["tool"], "update_poster_brief")
        self.assertNotIn("poster", result["state"])
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_index_filter_ranking_threshold_and_layout_sample(self):
        im = SimpleNamespace(model_name="fixed-image", embed_images=lambda _: np.array([[1., 0.]]))
        tx = SimpleNamespace(model_name="fixed-text", embed=lambda _: np.array([[1., 0.]]))
        records = []
        for i, name in enumerate("abc"):
            file = "展览/ref-" + name + ".jpg"
            records.append(dict(id=name, file=file, category="展览", aspect="3:4", temperature="暖色调",
                                asset_path="datasets/posters/demo/" + file, source="测试来源", sha1=core.file_sha1(DEMO / file),
                                profile={"layout_boxes": [{"role": "title", "box": [0.1, 0.1, 0.8, 0.2]}]}))
        vecs = {"image_vecs": np.array([[1., 0.], [.8, .6], [0., 1.]]),
                "text_vecs": np.array([[1., 0.], [0., 1.], [1., 0.]])}
        meta = {"image_model": im.model_name, "image_dim": 2, "text_model": tx.model_name, "text_dim": 2}
        core.save_index(core.INDEX_DIR / "demo", records, vecs, meta)
        picture = DEMO / "展览/ref-a.jpg"
        with patch.object(core, "get_image_embedder", return_value=im), patch.object(core, "get_text_embedder", return_value=tx), \
                patch.object(search, "MIN_SCORE_IMAGE_QUERY", None):
            rows = search.search_poster_library(query_image_path=picture, query_text="暖色", category="展览")
            self.assertEqual(rows["weights"], {"image": .7, "text": .3})
            self.assertEqual([r["id"] for r in rows["results"]], ["b", "c"])
            self.assertFalse(search.search_poster_library(query_image_path=picture, min_score=.95)["results"])
            self.assertFalse(search.search_poster_library(query_image_path=picture, aspect="16:9")["results"])
            with patch.object(agent, "upload_path", return_value=picture):
                boxes, used = agent.library_examples([{"id": "sample"}], {"summary": "暖色"})
            self.assertEqual(len(used), 2)
            self.assertEqual(boxes[0]["layout_boxes"][0]["role"], "title")

    def test_demo_csv_references_exist(self):
        rows = core.read_csv_any(DEMO / "posters.csv")
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertTrue((DEMO / row["file"]).is_file() and row["source"])
        notes = (ROOT / "datasets/design_knowledge/styles.md").read_text(encoding="utf-8")
        for row in core.read_csv_any(ROOT / "test_queries.csv"):
            if row["type"] == "image":
                self.assertTrue((ROOT / row["query"]).is_file())
            expected = row["expected"]
            if expected and row["type"] == "knowledge":
                self.assertIn("## " + expected, notes)
            elif expected:
                self.assertTrue((DEMO / expected).is_file())

    def test_incomplete_environment_has_copyable_fix(self):
        with patch.object(core.importlib.util, "find_spec", return_value=None), \
                patch.object(core, "get_llm_client") as client, \
                patch.object(core, "get_image_embedder") as clip, \
                patch.object(core.sys, "executable", "/tmp/Poster Test/.venv/bin/python"), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(builder.main(["--library", "demo"]), 2)
            for word in ["openai", "torch", "transformers", "Poster Test/.venv/bin/python", "-m pip install -r", "requirements.txt"]:
                self.assertIn(word, output.getvalue())
            self.assertNotIn("Traceback", output.getvalue())
            self.assertEqual(self.web.get("/api/status").json["missing_packages"], ["openai", "torch", "transformers"])
            client.assert_not_called()
            clip.assert_not_called()

    def test_dry_run_skips_model_and_key_checks(self):
        with patch.object(core, "check_runtime", side_effect=AssertionError("没有必要加载模型")), \
                patch.object(core, "save_index") as save, redirect_stdout(io.StringIO()):
            self.assertEqual(builder.main(["--library", "demo", "--dry-run"]), 0)
            save.assert_not_called()

    def test_local_path_only_needs_clip_packages(self):
        with patch.object(core.importlib.util, "find_spec", return_value=None):
            self.assertEqual(core.missing_packages(api=False), ["torch", "transformers"])
            self.assertEqual(core.missing_packages(clip=False), ["openai"])
        with patch.object(core, "check_runtime") as check, \
                patch.object(core, "get_image_embedder") as embed, redirect_stdout(io.StringIO()):
            self.assertEqual(builder.main(["--check-env", "--no-llm", "--no-text-vec"]), 0)
            check.assert_called_once_with(api=False, key=False)
            embed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
