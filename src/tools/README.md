# MCP 工具

```powershell
python -m pip install -r requirements.txt
python src/run.py ask --list-tools
python src/run.py ask
```

使用官方 MCP SDK 2.x。`ask` 和 `agent` 是同一入口，支持 `--session ID`、`--json`、`/clear` 和 `/quit`。`ask-local` 仅使用知识库和模型，不连接 MCP。

## 文件职责

| 文件 | 作用 |
| --- | --- |
| `mcp_client.py` | 读取配置、连接服务、发现白名单工具、验证参数、管理连接生命周期 |
| `tool_server.py` | 注册本地工具、知识库查询、网页读取与速度换算 |
| `maritime_tools.py` | 航路、偏航、CPA/TCPA 计算及 CSV 查询 |

本地服务由客户端按 `config/mcp.json` 启动，无需手工先开另一个终端。Exa 是远程 MCP 服务。

## 工具清单

| 工具 | 数据来源或要求 |
| --- | --- |
| `knowledge_search` | 本地知识库；保留页码和来源，跨文档比较使用证据组织模块 |
| `read_webpage` | 公开 HTTP/HTTPS 静态网页，最多 2 MB；不渲染 JS，不处理登录页面或 PDF |
| `web_search_exa`、`web_fetch_exa` | Exa 远程 MCP 服务，实际可用性取决于网络和服务权限 |
| `speed_convert` | 节、km/h、m/s 换算 |
| `compare_routes`、`detect_deviation` | 工具参数提供的坐标，不需要外部数据文件 |
| `calculate_cpa_tcpa` | 近距离、恒速恒向假设下的计算 |
| `query_ship_track`、`query_weather`、`query_port` | 用户在 `data/structured/` 提供的 CSV，不是实时查询服务 |

CSV 查询使用以下字段：`ais.csv` 为 mmsi、timestamp、lat、lon、sog、cog；`weather.csv` 为 timestamp、lat、lon 及气象字段；`ports.csv` 至少包含 name。时间必须有时区。缺少文件会明确报未配置；不使用的工具可以从白名单移除。数据列的实际读取以 `maritime_tools.py` 为准。

## 配置与扩展

配置文件使用 `servers` 对象。stdio 服务填写 `command` 和 `args`，远程服务填写 `url`；只开放 `allowed_tools` 中列出的工具。`{python}` 表示当前解释器，`{project}` 表示项目目录。临时不用的服务设置 `disabled: true`。

在 `tool_server.py` 添加有类型标注和用途说明的函数：

```python
@server.tool()
def my_tool(value: float) -> dict:
    """返回输入值的两倍。"""
    return {"result": value * 2}
```

把函数名加入本地服务的 `allowed_tools`，重启服务。工具返回 `{"sources": [{"text": "证据正文", "title": "来源"}]}` 可提供结构化证据，普通 JSON 则作为工具结果展示。

模型每题最多执行八个不同调用。只对 `retry_tools` 指定的只读工具重试一次连接/超时错误；当前客户端不处理 OAuth 登录。网页和工具内容始终作为数据，最终回答仍需通过引用校验。
