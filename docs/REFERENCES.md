# 实际查阅的公开参考

查阅时间为 2026-11-29。实现和提示词均在新工程中编写。

| 参考 | 实际查阅的文件或页面 | 采用的思路 |
|---|---|---|
| LangChain Open Deep Research | [state.py](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/state.py)、[deep_researcher.py](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/deep_researcher.py)、[MIT LICENSE](https://github.com/langchain-ai/open_deep_research/blob/main/LICENSE) | 研究状态和图内条件路由 |
| ResearchAgent | [README](https://github.com/JinheonBaek/ResearchAgent/blob/main/README.md)、[NAACL 论文](https://aclanthology.org/2025.naacl-long.342/) | 从已有材料建立联系，再由有界评审改进想法。仓库根目录列表未显示 LICENSE，未复制代码 |
| 接口 | [DeepSeek JSON](https://api-docs.deepseek.com/guides/json_mode/)、[模型与调用](https://api-docs.deepseek.com/)、[Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)、[Extract](https://docs.tavily.com/documentation/api-reference/endpoint/extract)、[OpenAlex](https://help.openalex.org/api/)、[arXiv](https://info.arxiv.org/help/api/user-manual.html) | 核对 JSON、检索字段、摘要和串行限速 |
| LangGraph | [Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) | 由 Python 条件边控制研究过程 |

GitHub REST 仓库元数据从本机访问返回 HTTP 403。`git ls-remote` 确认 ResearchAgent HEAD 为 `babb49b51ebfcebedc39ccde12c9785be7bef46c`。Open Deep Research 的 Git 连接超时，使用可访问的 main 分支原始文件。
