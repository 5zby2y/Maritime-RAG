import type { Job } from '../types';
import { isTerminal } from './questionFlow.ts';

const stages: Record<string, string> = {
  skill_loaded: '已加载工作流技能',
  connecting_tools: '正在连接所需工具',
  tool_connected: '工具已连接', planning: '正在规划工具调用',
  tool_running: '正在调用工具', compacting_context: '正在压缩长任务上下文',
  loop_guard: '检测到重复失败，正在汇总结果', tool_complete: '工具调用完成',
  tool_failed: '工具暂不可用', service_failed: '服务连接中断',
  generating: '正在生成回答', validating: '正在校验引用', complete: '回答完成',
};
export const eventLabel = (stage: string) => stages[stage] || stage;
export function jobLabel(job: Job) {
  if (job.status === 'cancelling') return '正在停止生成…';
  if (isTerminal(job.status)) return {complete: '回答完成', failed: '回答失败', cancelled: '回答已停止'}[job.status];
  const event = job.events[job.events.length - 1];
  return event ? eventLabel(event.stage) + (event.tool ? ' · ' + event.tool : '') : '正在准备回答…';
}
