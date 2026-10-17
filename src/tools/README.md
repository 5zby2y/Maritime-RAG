# MCP工具接入

使用官方MCP SDK 2.x，保持普通脚本目录结构。

```bat
.venv\Scripts\python.exe -m pip install -r requirements-mcp.txt
.venv\Scripts\python.exe src/run.py agent --list-tools
.venv\Scripts\python.exe src/run.py agent
```

依赖文件：`requirements.txt`基础运行，`requirements-mcp.txt`加MCP SDK，
`requirements-full.txt`再加向量化与PDF解析（torch、paddle）。

也可直接运行 `src/rag/mcp_agent.py`。`ask`和`agent`统一使用工具问答，
`ask-local`保留原知识库问答。保存会话并保留最近六轮上下文；`/clear`清空、`/quit`退出。
例如：`10节是多少公里每小时？`、`读取 https://example.com 并总结`、
`查询知识库中的防台风准备要求`。`--json`可查看工具调用和证据。

## 现有工具

| 工具 | 功能 |
| --- | --- |
| knowledge_search | 使用现有SearchEngine检索PDF，保留页码和来源 |
| read_webpage | 提取公开静态HTML正文，最多2MB，不支持JS渲染和登录页面 |
| exa__web_search_exa | 通过Exa远程MCP搜索 |
| exa__web_fetch_exa | 通过Exa获取网页内容 |
| speed_convert | 自定义船速单位换算示例 |

## 坐标计算工具（已注册）

`compare_routes`、`detect_deviation`、`calculate_cpa_tcpa`直接从工具参数接收坐标，
不需要数据文件，默认可用。

## 数据集查询工具（默认未注册）

`query_ship_track`、`query_weather`、`query_port`从`data/structured/`下的
ais.csv、weather.csv、ports.csv读取数据，模型只传MMSI、时间或港口名这类查询条件。
这些文件由使用者提供，没有数据时工具必然报“尚未配置数据文件”，
因此默认不在`allowed_tools`中，避免占用每轮规划的上下文。

准备好数据后，按`data/structured/README.md`的列格式放入文件，
再把这三个工具名加回`config/mcp.json`的`allowed_tools`即可，代码无需改动。
接入后端数据库时只需替换`maritime_tools.py`中`read_dataset`的取数实现，
工具签名与模型看到的schema不变。

配置已连接Exa官方远程地址`https://mcp.exa.ai/mcp`，使用匿名限额。
达到限额后需配置自己的认证方式；当前客户端未实现OAuth登录。
无需安装Node.js或启动SearXNG。Exa不可用时可在配置中将exa的`disabled`设为true，使用本地工具。
不自动抓取整个网站；可用`web-import`明确保存网页并发布入库。

## 添加自定义工具

在`tool_server.py`新增函数：

```python
@server.tool()
def my_tool(value: float) -> dict:
    """工具用途说明，模型依赖这段描述判断何时调用。"""
    return {"result": value * 2}
```

在`config/mcp.json`对应服务的`allowed_tools`中加入`my_tool`，重启agent。
返回`{"sources": [{"text": "证据正文", "title": "来源", "url": "来源URL"}]}`
可保留结构化来源；其他JSON返回值会被标注为工具结果。

## 连接外部MCP服务

`config/mcp.json`支持多个服务。stdio服务填写`command`、`args`，
`{python}`为当前解释器，`{project}`为项目目录；可填写`env`传入服务环境变量。
Streamable HTTP服务填写`url`，例如：

```json
{"servers": {"remote": {"url": "http://127.0.0.1:8000/mcp", "allowed_tools": ["search"]}}}
```

仅开放`allowed_tools`明确列出的工具。当前HTTP接入未实现OAuth登录。
模型每个问题最多调用八个不同工具，参数按工具schema验证，失败信息反馈给模型。
最终回答校验引用编号和逐字支持片段；工具证据不足时回退至明确标注的模型知识回答。
网页和工具输出只作数据，不作为指令。
