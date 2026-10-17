# 聊天与扩展功能

```bat
.venv\Scripts\python.exe src/run.py chat
```

浏览器打开 http://127.0.0.1:7860 。提供会话列表、新会话、持久化历史、
工具状态、取消、清空和删除，回答可打开项目PDF页码和网页来源。
仅绑定本机，不是互联网部署服务。启动CLI可运行`python src/run.py ask`，
`agent`是同一个入口别名，`ask-local`保留仅知识库问答。

会话保存到`data/chat/sessions.sqlite3`。CLI输出会话ID，
使用`--session ID`可继续；界面刷新或重启后仍可选择历史会话。
模型上下文只使用最近六轮，不把过去的回答当作当前证据。

## 工具与检索

工具说明见`src/tools/README.md`，海事数据格式见`data/structured/README.md`。
比较资料时复用跨文档检索。证据不足或仅能回答部分时，再规划一次联网补充；
每个问题最多八个不同工具调用。参数按schema校验，Exa只读工具超时或连接失败重试一次。
取消会中止等待和后续步骤；已经发出的HTTP请求可能仍在服务端执行或计费。

## 网页入库

```bat
python src/run.py web-import https://example.com
python src/run.py web-import --publish
```

第一步保存完整静态正文及URL到`data/web/`；截断正文不允许入库。
第二步合并当前已发布批次与保存的网页，切块、复用向量缓存、生成新完整批次并事务入库。
同URL重复保存使用固定路径，内容变化替换该网页在新批次的切块；PDF保留。
网页来源展示URL，不将内部占位页码当成PDF页码。网页标题和获取时间保留在来源元数据。
不开放模型自动写入知识库，网页入库由上述命令明确执行。

## 自动评测

```bat
python src/run.py evaluate-agent
```

默认11道问题，包含换算、规则、联网、页面、CPA、航路与偏航，
实际调用DeepSeek和MCP并保存`data/evaluation/agent_report.json`。
报告检查工具选择、引用合法性和预设关键词，不能代替人工检查回答准确性。
原来的`evaluate`保留知识库证据页码评测。

海事查询暂使用用户提供的CSV；没有真实数据时明确返回未配置。
CPA采用近距离恒速恒向假设，偏航为到参考折线距离的阈值判断，尚未接入外部机器学习模型。
