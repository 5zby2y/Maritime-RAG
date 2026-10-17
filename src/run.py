"""One command entry point for the Maritime-RAG pipeline."""
import argparse
import importlib
import sys
import runtime

COMMANDS = {
    'agent': ('mcp_agent', '知识库与MCP工具的多轮问答'),
    'parse': ('pdf_parser', '解析PDF为Markdown及来源JSON'),
    'chunk': ('document_chunker', '结构化切块'),
    'embed': ('embeddings', '向量化并发布完整批次'),
    'import': ('import_vectors', '导入已发布的向量批次'),
    'database': ('database', '初始化或检查数据库'),
    'search': ('search', '返回检索证据'),
    'ask': ('mcp_agent', '统一知识库、联网与工具问答'),
    'ask-local': ('answer_generator', '仅知识库与模型知识问答'),
    'chat': ('chat_server', '启动本地聊天界面'),
    'web-import': ('web_import', '保存网页并准备知识库入库'),
    'evaluate-agent': ('evaluate_agent', '评测工具选择与证据引用'),
    'evaluate': ('evaluate_rag', '真实检索与回答评测'),
    'export-cache': ('export_cached_vectors', '导出尚未完成整批任务的缓存向量'),
}


def main():
    parser = argparse.ArgumentParser(description='Maritime-RAG：解析 → 切块 → 向量化 → 入库 → 检索 → 问答')
    parser.add_argument('command', choices=COMMANDS, help='；'.join(f'{key}: {value[1]}' for key,value in COMMANDS.items()))
    # Preserve all downstream arguments, including the selected command's help.
    if len(sys.argv)<2 or sys.argv[1] in ('-h','--help'):
        parser.print_help()
        return
    selected = parser.parse_args(sys.argv[1:2]).command
    module = importlib.import_module(COMMANDS[selected][0])
    sys.argv = [sys.argv[0]+' '+selected,*sys.argv[2:]]
    module.main()


if __name__=='__main__':
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
