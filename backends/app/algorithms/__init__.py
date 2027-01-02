"""科研算法独立层（纯算法实现、特征工程、物理模型与统一模型资产注册/延迟加载）。

架构分层约束：
- 本包仅承载无 HTTP/FastAPI/MCP 耦合的确定性科研算法与只读模型加载器；
- 所有外部预训练权重与先验表均通过环境变量配置路径加载，绝不复制或提交二进制权重至 Git 仓库；
- 与源科研仓算法保持数值等价，未经专项对照验证严禁擅自修改阈值、特征定义或统计口径。
"""

from .registry import ModelAssetSpec, ResearchModelRegistry, build_default_model_registry

__all__ = [
    "ModelAssetSpec",
    "ResearchModelRegistry",
    "build_default_model_registry",
]
