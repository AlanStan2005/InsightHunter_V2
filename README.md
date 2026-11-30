# InsightHunter V2

输入一个具体行业研究问题，Agent 会提取回答该问题的共识线索，从可定位的原文中寻找弱信号，逐条孵化候选答案。界面提供在线研究和历史回放。默认问题为“具身智能大脑产业中，何种竞争优势最难被复制？”。

打开后默认显示真实探索运行 `embodied-demo`。在同一批 94 份材料上，探索档重新提出 4 条答案，3 条查了反例，2 条进入最终「语料内非共识候选」。例如，长期在工厂运行的机器人，持续发现并纠正性能下降的能力，可能比单纯增加部署次数更难复制。严格运行 `embodied-standard` 的 6 条均待验证，两处原文已经人工核读。两次运行独立保存。

## Windows 快速启动

在解压后的工程根目录打开 PowerShell。开发和独立安装验证使用 Python 3.12.4。无需激活虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

浏览器打开本地 8512 端口。默认选择“历史回放”和 `embodied-demo`。先看 2 条探索候选，再打开“最终洞察”查看各自的依据。切换 `embodied-standard` 可看严格档和人工核读。下载按钮提供中文 Markdown 和包含引文、偏移、状态及人工核读的 JSON。[本地 Demo](http://127.0.0.1:8512)

回放只读本地文件，无需密钥。命令行可以打印完整报告或核查回放中的引文。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.research --run-id embodied-standard --replay
.\.venv\Scripts\python.exe -X utf8 -m scripts.audit_run embodied-standard
.\.venv\Scripts\python.exe -X utf8 -m scripts.check_offline embodied-standard
.\.venv\Scripts\python.exe -m pytest -q
```

## 在线研究

在新安装中复制空密钥模板，填入自己的本地凭据。当前开发工作区已配置。任务书中的初始密钥曾以明文提供，可在完成本地验收后轮换。

```powershell
if (!(Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
.\.venv\Scripts\python.exe -X utf8 -m scripts.check_apis --run-id smoke-phase1
```

DeepSeek 和 Tavily 用于模型、搜索与网页提取。OpenAlex 可选，arXiv 使用公开 Atom API。已验证模型为 `deepseek-flash`；清空模板中的模型名时，客户端向官方模型列表查询可识别型号。同一 smoke 编号复用成功响应；另行检测新密钥时请使用新编号或省略编号。失效或余额不足时在本地检查相应服务账号。

在线表单中输入明确问句，选择规模并点击“开始在线研究”。表单支持降低预算、设置候选轮次、粘贴每行一个的公开 URL。以下命令启动同一研究流程，程序自动生成新编号。研究调用消耗服务额度。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.research --mode quick --stage full
.\.venv\Scripts\python.exe -X utf8 -m scripts.research --mode standard --stage full
.\.venv\Scripts\python.exe -X utf8 -m scripts.research --mode quick --stage full --exploratory
.\.venv\Scripts\python.exe -X utf8 -m scripts.research --minimal --stage full --question '具身智能大脑在仓储机器人跨仓部署时，哪些适配成本会重复发生？'
```

只建立初始语料可用 `--stage pool`。恢复开发目录中未完成的在线运行，沿用其 `--run-id`、原始问题与预算。网页中也可点击“继续所选运行”。同一运行使用进程锁、逐节点检查点和成功请求缓存。交付包中的精简历史记录用于回放，新研究使用新编号。

| 预设 | quick | standard |
|---|---:|---:|
| B0 有效文档目标 | 35–50 | 80–120 |
| 初始搜索次数 | 8 | 16 |
| 默认候选上限 | 4 | 6，可调至 8 |
| 每条原命题补证轮次 | 1 | 2 |
| 每条谱系最多变异／变异后轮次 | 1／1 | 1／1 |
| Tavily 全局搜索上限 | 24 | 65 |
| Extract 文档总上限 | 25 | 80 |
| 学术 API / 模型调用上限 | 6 / 45 | 12 / 100 |

每次实际尝试在用量账本中单列，Extract 按文档计预算，服务端返回的 credits 和 token 分开记录。程序为终审保留额度。材料不足、接口受限、未完成的反证均会显示原因。

## 主要代码入口

| 入口 | 职责 |
|---|---|
| [app.py](app.py) | 五个研究页签、在线表单、离线回放、下载与人工核读 |
| [src/config.py](src/config.py)、[src/schemas.py](src/schemas.py) | 原问题与陈述句契约、数据模型、预算及预设阈值 |
| [src/services.py](src/services.py)、[src/retrieval.py](src/retrieval.py) | DeepSeek JSON、API 适配、限速、脱敏错误与持久缓存 |
| [src/pool.py](src/pool.py)、[src/evidence.py](src/evidence.py) | 计划、分层检索、缺类补查、来源归组、引文偏移和 B0 冻结 |
| [src/discovery.py](src/discovery.py) | 固定相关独立组分母，统计表态，验证信号及候选锚点 |
| [src/workflow.py](src/workflow.py)、[src/incubation.py](src/incubation.py) | LangGraph 队列、补证账本、E/F/L、有限变异及谱系 |
| [src/review.py](src/review.py) | 单轮反证、共识增量、对称冗余矩阵和最终分层 |
| [src/report.py](src/report.py)、[src/replay.py](src/replay.py) | 从已有记录渲染中文报告，导出带原始位置的短引文 |
| [prompts](prompts)、[config/source_registry.json](config/source_registry.json) | 中文研究提示词和可修改的来源域名建议 |
| [scripts](scripts)、[tests](tests) | 在线 smoke、基线、修复复测、完整性和浏览器检查、合成单元测试 |

每个在线运行在 `outputs/<run_id>/` 保存配置、计划、B0、逐候选补证池、图状态、事件、用量、评分和报告。压缩包中有五份真实回放，含一份从解压后源码发起的全新问题。精简 JSON 中保存证据短引文、来源链接、原段落偏移、运行事件和冻结语料指纹。浏览器或命令行都可以单独打开。

### 两种证据门槛

在线默认使用严格档。暂存需要证据 2、验证方案 2、逻辑至少 1，终审总分线为 70。探索档让三项均至少 1、能找到同范围间接或直接支持的判断参加反证，终审总分线为 50。两档都检查关键引文、验证可行性、反例、重复和相对已有说法的增量。探索档用本批材料中可定位的常见回答作比较，输出仍待外部验证。百分制是程序汇总的工程分数。

可用 `python -m scripts.research --run-id embodied-demo --replay` 打开已保存报告。上方带 `--exploratory` 的完整运行命令从零采集新材料。在保留标准运行完整原文缓存的开发工作区，`python -m scripts.demo_run --source embodied-standard --run-id my-new-demo` 可复用冻结语料，重新在线生成和检验候选。重复运行可能得到不同判断。


[真实案例报告](docs/CASE_REPORT.md) · [现场 Demo 与代码评审](docs/DEMO_AND_REVIEW.md) · [公开参考与许可](docs/REFERENCES.md) · [开发与验收记录](PROGRESS.md)
