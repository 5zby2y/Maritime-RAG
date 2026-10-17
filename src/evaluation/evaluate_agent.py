"""Real model/MCP routing evaluation; outcomes are mechanical checks, not semantic grading."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime
import argparse
import asyncio
import json
from mcp_client import MCPTools, PROJECT_ROOT
from mcp_agent import MCPAgent
from deepseek_client import DeepSeekClient, DeepSeekConfig
from embeddings import _atomic_json


def score_case(case, result):
    calls = {o.get('tool') for o in result['tool_calls'] if 'error' not in o}
    expected = case.get('expected_tools', [])
    return {'tools_hit': all(name in calls for name in expected) and (
                not case.get('any_tools') or any(name in calls for name in case['any_tools'])),
            'citation_validation_passed': result['validation'] == 'passed',
            'answer_terms_hit': all(t in result['answer'] for t in case.get('answer_terms', [])),
            'calls': sorted(c for c in calls if c)}


async def evaluate(args):
    cases = json.loads(args.questions.read_text(encoding='utf-8'))
    report = {'note': '真实模型和MCP调用；工具和关键词检查不代表回答语义正确。', 'cases': []}
    async with MCPTools(args.config) as tools:
        client = DeepSeekClient(DeepSeekConfig.load())
        for case in cases:
            agent = MCPAgent(tools, client)  # Independent questions must not leak history.
            try:
                result = await agent.answer(case['question'])
                report['cases'].append({'id': case['id'], **score_case(case, result), 'result': result})
            except Exception as exc:
                report['cases'].append({'id': case['id'], 'error': str(exc)[:1000]})
            _atomic_json(args.report, report)
            print(case['id'], '已记录')
    count = len(report['cases'])
    report['tool_success_rate'] = sum(r.get('tools_hit', False) for r in report['cases'])/count if count else 0
    _atomic_json(args.report, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', type=Path, default=PROJECT_ROOT/'data/evaluation/agent_questions.json')
    parser.add_argument('--config', type=Path, default=PROJECT_ROOT/'config/mcp.json')
    parser.add_argument('--report', type=Path, default=PROJECT_ROOT/'data/evaluation/agent_report.json')
    asyncio.run(evaluate(parser.parse_args()))


if __name__ == '__main__':
    main()
