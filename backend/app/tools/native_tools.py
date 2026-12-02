"""Register built-in native tools on a ToolRegistry."""

from ..core.config import shell_enabled
from .knowledge_tool import KnowledgeSearchArgs, knowledge_search
from .registry import ToolRegistry, ToolSpec
from .shell_tool import ShellArgs, execute_shell


def register_native_tools(registry: ToolRegistry) -> None:
    """向工具注册表注册进程内原生工具；公网共享部署可通过 MARITIME_ENABLE_SHELL=false 关闭 Shell。"""
    registry.register(
        ToolSpec(
            name="native__knowledge_search",
            description=(
                "检索本地海事知识库（支持中英文 BM25 词法 + BGE-M3 语义混合检索与邻块扩展）；"
                "可结合 local_knowledge_documents 传入 source_file 精准限定单份文档，"
                "复杂/多条件问题可设 rerank=true 启用精排。"
            ),
            arguments=KnowledgeSearchArgs,
            handler=knowledge_search,
        )
    )
    if not shell_enabled():
        return
    registry.register(
        ToolSpec(
            name="native__shell",
            description=(
                "执行本地 Shell 命令（Windows PowerShell / Unix sh）。可读写文件、执行代码、运行测试和系统命令。"
                "以服务进程账号权限执行，无命令白名单；默认工作目录为项目的 workspace 文件夹，生成文件放在该目录，"
                "除非用户指定其他位置。根据退出码及输出判断结果。"
            ),
            arguments=ShellArgs,
            handler=execute_shell,
        )
    )
