"""Validation shared by HTTP and command-line chat use cases."""

from src.clients.deepseek_client import CHAT_MODELS


def identifier(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError("会话或任务ID不合法")
    return value

def answer_options(value=None):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - {"model", "thinking", "web_search"}:
        raise ValueError("回答设置不合法")
    model = value.get("model", "")
    if not isinstance(model, str) or model not in {item[0] for item in CHAT_MODELS}:
        raise ValueError("请选择列表中的模型")
    result = {"model": model}
    for key, default in (("thinking", False), ("web_search", True)):
        flag = value.get(key, default)
        if type(flag) is not bool:
            raise ValueError("回答设置必须使用布尔值")
        result[key] = flag
    return result
