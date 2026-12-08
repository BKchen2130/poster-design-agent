# 海报设计 Agent

本项目是我在 **Lyu Yanjun 老师** 的指导下完成的课程作业。

从参考海报提取版式与视觉特征，检索相似案例，再生成可编辑的海报。项目把图像、文字和色块分开，方便设计师保留一张满意的背景，反复调整标题、日期和信息层级。

**研究问题**　设计师能否借助参考图和案例库，把对风格的判断转化为可以继续调整的版式？

| 参考海报 | 可编辑示例《校园印记》 |
| :---: | :---: |
| <img src="datasets/posters/demo/展览/ref-a.jpg" width="300" alt="参考海报，左侧竖排标题和右侧建筑插画"> | <img src="docs/campus.png" width="300" alt="校园印记，建筑图下方是横排标题和展览信息"> |
| 关注暖纸色、朱红与深色刻线 | 保留这组配色，把竖排标题移到下方横排 |

右图来自[随仓库提供的示例工程](examples/campus.json)，用现有插画与手工编排的文字、色块演示改稿。图中展览信息为虚构示例。这个案例展示编辑能力，不代表实测的模型生成效果。

## 安装与启动

**需要验收建库和检索时，请安装完整版。** `demo` 是内置的三张参考图的库名。选择这个库并不会跳过模型加载。

| 要验证的功能 | 安装文件 | 需要密钥吗 |
| --- | --- | --- |
| 打开工程、改稿、取色、规则排版、检查 CSV | `requirements-demo.txt` | 无需密钥 |
| 仅本地建立图像索引 | `requirements.txt` | 无需密钥，首次需下载 Chinese-CLIP |
| 生成风格档案、完整建库、知识检索与 AI 对话 | `requirements.txt` | 使用自己的模型服务密钥 |

### Mac 上验证完整功能

在解压后的项目目录打开终端。如果已启动了旧版网页，请在运行它的终端按 `Ctrl+C`。第一次运行且没有 `.venv` 时，先执行 `python3 -m venv .venv`。已有虚拟环境的用户可直接运行下面三行。

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build_poster_index.py --check-env
.venv/bin/python app.py
```

命令分别用于安装完整依赖、检查导入、启动网页。环境检查不会下载模型或向外发送请求，只提示密钥是否配置，不会显示密钥内容。未填密钥时可以先启动网页，在「设置」中选 OpenRouter、输入自己的密钥并保存。

进入「参考库」选择 `demo`，先点「检查文件夹和 CSV」，再点「检查建库环境」。需要验证完整流程时点「正式建库」，会向配置的服务发送样图和文字并可能产生费用。完成后核对日志中的「3 条记录，3 条有风格档案」。如只生成了索引而档案数不足 3，请查看失败原因。

**如果遇到 `No module named 'openai'`**，当前启动项目的 Python 没有安装在线服务客户端。即使服务商选的是 OpenRouter，本项目仍通过 `openai` 这个 Python 包调用兼容接口。请用上面的同一个 `.venv/bin/python` 安装完整依赖并重启程序，不需要更换服务商。若安装过程出现 `ERROR`，请先处理安装错误。不要把真实的 `.env` 提交到 GitHub。

### 只体验无需密钥的本地示例

建议用 Python 3.11 或 3.12。在项目根目录打开终端。以下命令适用于 macOS 和 Linux。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python app.py
```

Windows 可用 `py -3.12 -m venv .venv` 创建环境，再在 PowerShell 执行 `.\.venv\Scripts\Activate.ps1` 后运行最后两行。浏览器默认打开 [本地工作台](http://127.0.0.1:7860/)，端口占用时按终端给出的地址访问。保持终端运行，按 `Ctrl+C` 结束。网页由 Flask 提供，直接双击 `web/index.html` 无法连接后端。

1. **体验编辑**　点击画布上方的「打开」，选择 [examples/campus.json](examples/campus.json)。双击主标题改字，单击日期后在「属性」中调整字号或位置，导出 PNG 或 SVG。
2. **从头创作**　先保留空白密钥。在「创作」中上传[一张参考图](datasets/posters/demo/展览/ref-b.jpg)，填写主标题，选择 3:4，点击「生成海报」。程序计算主色并用规则排版和本地渐变背景生成草稿。
3. **检查图库**　在「参考库」中选 `demo`，点「检查文件夹和 CSV」。应读到 3 张展览海报，且 3 个来源记录都能匹配。此步骤不会下载模型。

首次安装依赖需要网络。完成轻量安装且未配置密钥时，以上三项不调用在线模型。已配置密钥时，上传参考图可能立即触发看图请求，选择「本地占位」只控制背景。

## 人和 Agent 如何合作

```mermaid
flowchart TD
  U["设计师提供文案、画幅和参考图或主题"] --> B["整理需求与参考图特征"]
  B --> G{"信息齐全吗？"}
  G -->|缺项| Q["表单提示或对话追问"]
  Q --> U
  G -->|齐全| R{"有图库和可读取的参考图吗？"}
  R -->|有| S["取最多两张相似案例的版式框"]
  R -->|无| P["整理设计条件"]
  S --> P
  P --> L["排版引擎输出文字与色块"]
  P --> I["生成无字背景或本地占位图"]
  L --> C["合成可编辑画布"]
  I --> C
  C --> H{"设计师审稿"}
  H -->|改稿| E["手动修改或发出改稿指令"]
  E --> C
  H -->|定稿| X["导出 PNG、SVG 或保存工程"]
```

- **人决定**　主参考图、要传达的内容、画幅、是否生成、哪些视觉特征该保留，以及文字是否准确易读。
- **Agent 决定下一步**　对话模型可以记录需求、查相似海报、查设计词条、生成和改稿。每次调用的结果会返回给模型，界面显示执行记录。表单按钮也可以直接触发生成。
- **程序执行与校验**　程序检查必填项、统计色值、比对向量、校验版式坐标并绘制图层。缺少主标题、画幅或风格来源时，后端会拦截生成。对话中先说明方案、征求同意由提示词引导。

[阅读完整流程、调用条件与测试方法](docs/workflow.md)

## 启用在线模型与多模态检索

如果已按上方「Mac 上验证完整功能」完成安装和启动，可以直接配置服务商。若从轻量演示升级，请在已激活的同一虚拟环境中安装完整依赖并重启。

```bash
python -m pip install -r requirements.txt
python build_poster_index.py --check-env
python app.py
```

1. 打开「设置」，选择所用的服务商，再填写自己的密钥。也可将 [.env.example](.env.example) 复制为 `.env` 后配置。网页将密钥明文保存在本机 `.env` 中。外部环境变量在程序启动时优先。
2. 使用 OpenRouter 时，接口根地址填 `https://openrouter.ai/api/v1`。看图与对话预设为 `openai/gpt-4o-mini`，文本向量为 `openai/text-embedding-3-small`。完整路径中的 `/chat/completions` 由客户端添加。模型可按账户权限更换，对话模型需支持工具调用。
3. 切换预设时默认使用本地占位背景。要测试在线生图，可在「创作」左下角选择「背景：OpenRouter 生图」。预设使用 `google/gemini-2.5-flash-image` 和 [OpenRouter Images 接口](https://openrouter.ai/docs/guides/overview/multimodal/image-generation)。模型可用性与费用以服务商为准。
4. 在「参考库」先检查 `demo`，再按需要选择「正式建库」和「建设计知识库」。本地 Chinese-CLIP 首次使用需下载权重。在线建库会把压缩后的参考图发给看图服务，并把描述和词条发给向量服务。只使用有权发送的素材。
5. 图库建好后，可用图片或文字搜索。在创作页对话中试试「找两张跟参考图版式接近的海报，说明出处」或「这种网格和字体有哪些设计流派依据」。检索需要相应的索引。

如果只安装演示依赖，请保持密钥为空。若要使用自己的图库，把图片按类别放进 `datasets/posters/mine/展览/` 等文件夹，复制 [CSV 表头](examples/posters-template.csv) 为 `datasets/posters/mine/posters.csv` 并登记来源。程序按文件夹扫描图库，无需导入 ZIP。创作页上传的图只进入本次工作区。

## 复现与边界

```bash
python -m unittest discover -s tests -v
python build_poster_index.py --library demo --dry-run
python build_knowledge_index.py --dry-run
```

以上三条命令可用轻量依赖运行。自动测试覆盖本地上传、取色、排版、索引排序、条件拦截和工具选择衔接。模型响应和向量使用测试数据。真实检索效果需建好两个库后用 [9 个示例问题](test_queries.csv) 单独测量，小样本只用于演示。

- **有无检索**　不建库仍可创作。生成阶段在图库可用时自动查案例，风格词条按对话需要查询。以「属性」中列出的出处和命中的版式框为依据，不能把每张成品都算作使用了 RAG。
- **保存方式**　PNG 是位图，SVG 包含文字与内嵌背景。普通 JSON 工程引用本机图片路径，跨电脑时还要保留相关图片和文件结构。随附示例的背景已放在仓库中。
- **数据范围**　随仓库提供三张教学样图和五条风格词条。个人收藏、密钥、模型权重、索引和日常生成文件不随仓库分发。请在本机使用此 Flask 程序。

## 项目与素材来源

基础项目 `poster_rag` 由我独立完成，包括 Python 后端和网页界面。在此基础上，我使用 AI 辅助完成了 OpenRouter 适配、示例工程制作、离线测试和文档整理。

三张海报与校园插画来自此前「版间」项目的演示素材，图源记录见 [posters.csv](datasets/posters/demo/posters.csv)。五条设计史词条沿用基础项目中的[教学示例](datasets/design_knowledge/styles.md)，供检索练习使用。

代码入口包括 [本地服务](app.py)、[Agent 与排版](poster_agent.py)、[取色及向量计算](rag_core.py)、[检索工具](poster_rag_tools.py)、[海报建库](build_poster_index.py)、[知识建库](build_knowledge_index.py)和[编辑界面](web/index.html)。

## 致谢

衷心感谢 **Lyu Yanjun 老师** 在课程中给予我的指导与启发。她对人机协作的强调，让我在设计这个工具时始终思考一个问题——AI 生成初稿后，设计师还能做哪些决定？

这个问题影响了我对画布的设计。我把背景、文字和色块分成独立的图层，让设计师可以保留喜欢的主视觉，继续推敲标题的位置、文字的层级和画面的节奏。
