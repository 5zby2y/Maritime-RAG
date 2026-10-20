'use strict';

const $ = selector => document.querySelector(selector);
const state = {session: null, sessions: [], turns: [], job: null, phase: 'loading', view: 0, loaded: false};
let pollTicket = 0;
let listTicket = 0;
let dialogResolve = null;
const stages = {planning: '正在理解问题', tool_running: '正在调用工具', tool_complete: '工具调用完成',
  tool_failed: '工具暂不可用', generating: '正在生成回答', validating: '正在校验引用', complete: '回答完成'};
const terminal = new Set(['complete', 'failed', 'cancelled']);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

function storage(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch (_) { /* Private mode or disabled storage must not prevent chatting. */ }
  return null;
}

async function api(path, data) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(path, {signal: controller.signal, cache: 'no-store',
      ...(data === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)})});
    let value;
    try { value = await response.json(); }
    catch (_) { throw Object.assign(new Error('服务返回了无法读取的数据，请重新连接'), {status: response.status}); }
    if (!response.ok) throw Object.assign(new Error(value.error || '请求失败，请重试'), {status: response.status});
    return value;
  } catch (error) {
    if (error.status === undefined) throw Object.assign(new Error('无法连接聊天服务，请检查服务是否仍在运行'), {status: 0});
    throw error;
  } finally { clearTimeout(timeout); }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function icon(name) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  node.setAttribute('class', 'icon');
  node.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', '#i-' + name);
  node.append(use);
  return node;
}

function status(text) { $('#status').textContent = text; }
function report(error, reconnect = false) {
  $('#notice-text').textContent = error.message || String(error);
  $('#notice').hidden = false;
  $('#reload').hidden = !reconnect;
}
function dismissNotice() { $('#notice').hidden = true; }
function setPhase(phase) { state.phase = phase; controls(); }

function controls() {
  const locked = state.phase !== 'ready';
  const active = Boolean(state.job);
  $('#send').disabled = locked || active || !$('#question').value.trim();
  $('#send').title = active ? '当前回答结束后可继续发送' : '发送消息';
  $('#new').disabled = locked;
  $('#sidebar-open').disabled = locked;
  $('#clear').disabled = locked || active || !state.session || !state.turns.length;
  $('#clear').title = active ? '停止生成后可清空消息' : '清空当前会话的消息';
  $('#delete').disabled = locked || !state.session;
  $('#question').disabled = locked;
  $('#reload').disabled = locked;
  $('#cancel').hidden = !active;
  $('#send').hidden = active;
  $('#cancel').disabled = locked || state.job?.status === 'cancelling' || !state.job?.id;
  $('#cancel').lastChild.textContent = state.job?.status === 'cancelling' ? '正在停止' : '停止生成';
  $('#messages').setAttribute('aria-busy', String(locked || active));
  for (const button of $('#sessions').querySelectorAll('button')) button.disabled = locked;
}

function resizeInput() {
  const input = $('#question');
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 180) + 'px';
  $('#char-count').textContent = input.value.length + ' / 2000';
  controls();
}

function saveDraft() { if (state.loaded) storage('maritime-draft-' + (state.session || 'new'), $('#question').value || null); }
function scrollBottom() { $('#messages').scrollTop = $('#messages').scrollHeight; }
function nearBottom() { const m = $('#messages'); return m.scrollHeight - m.scrollTop - m.clientHeight < 100; }
function sidebar(open) {
  document.body.classList.toggle('sidebar-open', open);
  $('#sidebar-open').setAttribute('aria-expanded', String(open));
  if (open) $('#sidebar-close').focus();
}

function renderSessions() {
  const filter = $('#session-filter').value.trim().toLocaleLowerCase();
  const rows = state.sessions.filter(s => s.title.toLocaleLowerCase().includes(filter));
  $('#sessions').replaceChildren();
  $('#session-count').textContent = state.sessions.length;
  for (const session of rows) {
    const row = el('div', 'session-row' + (session.id === state.session ? ' selected' : ''));
    const button = el('button', 'session-select');
    button.type = 'button';
    button.title = session.title;
    if (session.id === state.session) button.setAttribute('aria-current', 'page');
    button.append(icon('chat'), el('span', '', session.title));
    button.onclick = () => { if (state.phase === 'ready') selectSession(session.id).catch(report); };
    const remove = el('button', 'session-delete');
    remove.type = 'button';
    remove.setAttribute('aria-label', '删除会话：' + session.title);
    remove.title = '删除此会话';
    remove.append(icon('trash'));
    remove.onclick = () => { if (state.phase === 'ready') removeSession(session.id).catch(report); };
    row.append(button, remove);
    $('#sessions').append(row);
  }
  if (!rows.length) $('#sessions').append(el('p', 'sessions-empty', filter ? '没有匹配的会话' : '还没有历史会话'));
  const selected = state.sessions.find(s => s.id === state.session);
  $('#session-title').textContent = selected?.title || '新会话';
  controls();
}

async function refreshSessions() {
  const ticket = ++listTicket;
  const rows = await api('/api/sessions');
  if (ticket === listTicket) { state.sessions = rows; renderSessions(); }
  return rows;
}

// All answer content is constructed with text nodes, including Markdown.
// Model output never becomes executable HTML.
function inline(parent, text, prefix) {
  for (const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`|\[S\d+\])/g)) {
    if (part.startsWith('**') && part.endsWith('**')) parent.append(el('strong', '', part.slice(2, -2)));
    else if (part.startsWith('`') && part.endsWith('`')) parent.append(el('code', '', part.slice(1, -1)));
    else if (/^\[S\d+\]$/.test(part)) {
      const ref = el('a', 'citation-ref', part);
      ref.href = '#' + prefix + '-' + part.slice(1, -1);
      parent.append(ref);
    } else parent.append(document.createTextNode(part));
  }
}

function markdown(text, prefix) {
  const body = el('div', 'answer-body');
  const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
  const cells = line => line.trim().replace(/^\||\|$/g, '').split('|').map(v => v.trim());
  let paragraph = [], list = null;
  function flush() {
    if (paragraph.length) { const p = el('p'); inline(p, paragraph.join('\n'), prefix); body.append(p); paragraph = []; }
    list = null;
  }
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (/^\s*```/.test(line)) {
      flush(); const code = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      const pre = el('pre'); pre.append(el('code', '', code.join('\n'))); body.append(pre);
    } else if (line.includes('|') && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1] || '')) {
      flush(); const wrap = el('div', 'table-scroll'), table = el('table'), head = el('thead'), tr = el('tr');
      for (const value of cells(line)) { const cell = el('th'); inline(cell, value, prefix); tr.append(cell); }
      head.append(tr); table.append(head); const tbody = el('tbody'); i++;
      while (i + 1 < lines.length && lines[i + 1].includes('|') && lines[i + 1].trim()) {
        const row = el('tr');
        for (const value of cells(lines[++i])) { const cell = el('td'); inline(cell, value, prefix); row.append(cell); }
        tbody.append(row);
      }
      table.append(tbody); wrap.append(table); body.append(wrap);
    } else if (/^#{1,4}\s+/.test(line)) {
      flush(); const heading = el('h3'); inline(heading, line.replace(/^#{1,4}\s+/, ''), prefix); body.append(heading);
    } else if (/^\s*(?:[-*+]\s+|\d+[.)]\s+)/.test(line)) {
      if (paragraph.length) flush();
      const tag = /^\s*\d/.test(line) ? 'ol' : 'ul';
      if (!list || list.localName !== tag) { list = el(tag); body.append(list); }
      const item = el('li'); inline(item, line.replace(/^\s*(?:[-*+]\s+|\d+[.)]\s+)/, ''), prefix); list.append(item);
    } else if (!line.trim()) flush();
    else { list = null; paragraph.push(line); }
  }
  flush(); return body;
}

function safeWebURL(value) {
  if (typeof value !== 'string') return null;
  try { const url = new URL(value); return /^https?:$/.test(url.protocol) && !url.username && !url.password ? url.href : null; }
  catch (_) { return null; }
}

function sourceCard(source, prefix) {
  const card = el('article', 'source-card');
  card.id = prefix + '-' + String(source.id || 'source').replace(/[^\w-]/g, '');
  const title = el('div', 'source-title');
  title.append(el('span', 'source-id', source.id || '来源'),
    el('strong', '', source.canonical_title || source.title || source.source_file || source.tool || '工具结果'));
  card.append(title);
  const url = safeWebURL(source.url);
  const pages = Array.isArray(source.pages) ? source.pages.filter(p => Number.isInteger(p) && p > 0) : [];
  const isPDF = !url && Boolean(source.source_pdf);
  card.append(el('div', 'source-meta', url ? (source.source_type === 'search_snippet' ? '网页搜索摘要' : '网页来源') :
    isPDF ? 'PDF资料' + (pages.length ? ' · 第 ' + pages.join('、') + ' 页' : '') : '工具结果'));
  const href = url || (isPDF ? '/source?path=' + encodeURIComponent(source.source_pdf) + '#page=' + (pages[0] || 1) : null);
  if (href) { const link = el('a', '', isPDF ? '打开 PDF ↗' : '打开网页 ↗'); link.href = href; link.target = '_blank'; link.rel = 'noopener noreferrer'; card.append(link); }
  if (source.text) {
    const details = el('details'); details.append(el('summary', '', '查看证据原文'), el('div', 'source-text', source.text)); card.append(details);
  }
  return card;
}

function assistantMessage(result, prefix) {
  const box = el('article', 'message assistant');
  const head = el('div', 'message-head'), avatar = el('span', 'avatar'); avatar.append(icon('ship'));
  head.append(avatar, el('strong', '', '海事知识助手'));
  if (result.validation === 'failed' || result.status === 'invalid') head.append(el('span', 'answer-badge warning', '引用未通过校验'));
  else if (result.validation === 'passed') head.append(el('span', 'answer-badge', '引用已校验'));
  else if (result.status === 'general' || result.status === 'general_knowledge' || result.answer_mode === 'general_knowledge') head.append(el('span', 'answer-badge warning', '通用知识'));
  const copy = el('button', 'icon-button copy-answer'); copy.type = 'button'; copy.title = '复制回答'; copy.setAttribute('aria-label', '复制回答'); copy.append(icon('copy'));
  copy.onclick = async () => {
    try { await navigator.clipboard.writeText(result.answer || ''); copy.title = '已复制'; status('回答已复制'); }
    catch (_) { report(new Error('复制不可用，请选中回答文字进行复制')); }
  };
  head.append(copy); box.append(head, markdown(result.answer, prefix));
  if (Array.isArray(result.citations) && result.citations.length) {
    const sources = el('details', 'sources'); sources.open = true;
    sources.append(el('summary', '', '证据来源 · ' + result.citations.length)); const grid = el('div', 'source-grid');
    for (const source of result.citations) if (source && typeof source === 'object') grid.append(sourceCard(source, prefix));
    sources.append(grid); box.append(sources);
  }
  if (result.tool_calls?.length || Object.keys(result.service_warnings || {}).length) {
    const details = el('details', 'tool-details'), events = el('ul', 'tool-events');
    details.append(el('summary', '', '查看工具调用与服务提示'));
    for (const call of result.tool_calls || []) events.append(el('li', call.error ? 'event-error' : '', call.tool ? call.tool + (call.error ? '：' + call.error : ' · 已完成') : call.assessment || '证据评估'));
    for (const [name, message] of Object.entries(result.service_warnings || {})) events.append(el('li', 'event-error', name + '：' + message));
    details.append(events); box.append(details);
  }
  return box;
}

function renderTurns() {
  $('#thread').replaceChildren();
  $('#welcome').hidden = Boolean(state.turns.length || state.job);
  state.turns.forEach((turn, index) => {
    $('#thread').append(el('article', 'message user', turn.question), assistantMessage(turn, 'turn-' + index));
  });
}

function jobLabel(job) {
  if (job.status === 'cancelling') return '正在停止生成…';
  if (job.status === 'cancelled') return '回答已停止';
  if (job.status === 'failed') return '回答失败';
  if (job.status === 'complete') return '回答完成';
  const event = job.events?.at(-1);
  return event ? (stages[event.stage] || '正在处理') + (event.tool ? ' · ' + event.tool : '') : '正在连接工具与模型…';
}

function renderPending() {
  const stick = nearBottom();
  let user = $('#pending-user'), pending = $('#pending-assistant');
  if (!user) {
    user = el('article', 'message user', state.job.question); user.id = 'pending-user';
    pending = el('article', 'message assistant'); pending.id = 'pending-assistant';
    const label = el('div', 'pending-label'); label.append(el('span', 'spinner'), el('span', 'pending-text'));
    pending.append(label, el('details', 'tool-details'));
    $('#thread').append(user, pending); $('#welcome').hidden = true;
  }
  const label = jobLabel(state.job); pending.querySelector('.pending-text').textContent = label; status(label);
  const events = state.job.events || [];
  const details = pending.querySelector('details');
  if (details.dataset.count !== String(events.length)) {
    details.dataset.count = events.length; details.replaceChildren(el('summary', '', '处理进度 · ' + events.length));
    const list = el('ul', 'tool-events');
    for (const event of events) list.append(el('li', event.stage === 'tool_failed' ? 'event-error' : '',
      (stages[event.stage] || event.stage) + (event.tool ? ' · ' + event.tool : '') + (event.error ? '：' + event.error : '')));
    details.append(list);
  }
  details.hidden = !events.length;
  controls(); if (stick) scrollBottom();
}

async function selectSession(id, saveCurrent = true) {
  if (saveCurrent) saveDraft();
  const view = ++state.view; ++pollTicket;
  state.session = id; state.job = null; state.turns = [];
  storage('maritime-session', id); sidebar(false); setPhase('loading');
  $('#thread').replaceChildren(el('p', 'transient-message', '正在加载会话…')); $('#welcome').hidden = true;
  renderSessions(); status('正在加载会话…');
  try {
    const jobs = await api('/api/jobs?session=' + encodeURIComponent(id));
    const turns = await api('/api/sessions/' + encodeURIComponent(id));
    if (view !== state.view) return;
    state.turns = turns; state.job = jobs[0] || null;
    $('#question').value = storage('maritime-draft-' + id) || '';
    state.loaded = true;
    setPhase('ready'); renderTurns(); resizeInput();
    if (state.job) { renderPending(); pollJob(state.job.id); }
    else status(turns.length ? '历史会话已加载' : '准备就绪');
    if (turns.length || state.job) scrollBottom();
    else $('#messages').scrollTop = 0;
  } catch (error) {
    if (view !== state.view) return;
    state.session = null; state.turns = []; state.job = null;
    setPhase('ready'); renderTurns(); renderSessions(); report(error, true); status('会话加载失败');
  }
}

async function freshSession(saveCurrent = true) {
  if (saveCurrent) saveDraft();
  ++state.view; ++pollTicket;
  state.session = null; state.job = null; state.turns = [];
  storage('maritime-session', 'new');
  $('#question').value = storage('maritime-draft-new') || '';
  state.loaded = true;
  sidebar(false); setPhase('ready'); renderTurns(); renderSessions(); resizeInput();
  $('#messages').scrollTop = 0; status('准备就绪'); $('#question').focus();
}

async function finishJob(job, ticket) {
  setPhase('loading');
  try {
    const turns = await api('/api/sessions/' + encodeURIComponent(state.session));
    if (ticket !== pollTicket) return;
    state.turns = turns;
  } catch (error) {
    if (ticket !== pollTicket) return;
    if (job.result) state.turns.push({question: job.question, ...job.result});
    report(error, true);
  }
  if (ticket !== pollTicket) return;
  state.job = null; renderTurns(); setPhase('ready');
  if (job.status !== 'complete') {
    $('#thread').append(el('article', 'message user', job.question),
      el('div', 'transient-message', job.status === 'cancelled' ? '回答已停止。你可以修改问题后重新发送。' : job.error || '回答失败，请稍后重试。'));
    $('#welcome').hidden = true;
    if (!$('#question').value) { $('#question').value = job.question; resizeInput(); saveDraft(); }
  }
  status(job.status === 'complete' ? '回答完成 · 会话已保存' : jobLabel(job));
  if (job.status === 'failed') report(new Error(job.error || '回答失败，请重试'));
  refreshSessions().catch(error => report(error, true));
  if (nearBottom()) scrollBottom();
}

async function pollJob(id) {
  const ticket = ++pollTicket;
  let failures = 0;
  while (ticket === pollTicket && state.job?.id === id) {
    try {
      const job = await api('/api/jobs/' + encodeURIComponent(id));
      if (ticket !== pollTicket) return;
      state.job = job;
      if (failures) dismissNotice();
      failures = 0; renderPending();
      if (terminal.has(job.status)) { await finishJob(job, ticket); return; }
    } catch (error) {
      if (ticket !== pollTicket) return;
      if (error.status === 404) {
        const sid = state.session;
        state.job = null; await selectSession(sid); report(error, true); return;
      }
      failures++;
      status('连接中断，正在尝试恢复任务…');
      if (failures === 1) report(new Error('连接暂时中断，任务可能仍在执行。恢复连接后会继续显示结果。'), true);
    }
    await sleep(failures ? Math.min(1000 * 2 ** Math.min(failures, 3), 8000) : 650);
  }
}

async function sendQuestion(event) {
  event.preventDefault();
  if (state.phase !== 'ready' || state.job) return;
  const question = $('#question').value.trim();
  if (!question) return;
  if (question.length > 2000) { report(new Error('问题不能超过2000个字符')); return; }
  dismissNotice(); setPhase('sending');
  let sid = state.session;
  const request_id = crypto.randomUUID ? crypto.randomUUID() : Date.now() + '-' + Math.random().toString(16).slice(2);
  state.job = {id: null, question, status: 'running', events: []}; renderPending(); scrollBottom();
  try {
    if (!sid) {
      sid = (await api('/api/sessions', {})).id;
      state.session = sid; storage('maritime-session', sid);
      state.sessions.unshift({id: sid, title: '新会话'}); renderSessions();
    }
    const result = await api('/api/ask', {session: sid, question, request_id});
    state.job.id = result.job; $('#question').value = ''; saveDraft();
    storage('maritime-draft-new', null);
    setPhase('ready'); resizeInput(); pollJob(result.job);
  } catch (error) {
    // A POST may have reached the server even when its response was lost.
    // Retry with the same idempotency key, including an already completed job.
    try {
      if (!sid) throw error;
      if (error.status === 0) {
        const recovered = await api('/api/ask', {session: sid, question, request_id});
        state.job = {id: recovered.job, question, status: 'running', events: []};
        $('#question').value = ''; saveDraft(); storage('maritime-draft-new', null);
        setPhase('ready'); resizeInput(); renderPending(); pollJob(recovered.job); return;
      }
      const jobs = await api('/api/jobs?session=' + encodeURIComponent(sid));
      if (jobs.length) {
        state.job = jobs[0]; $('#question').value = ''; saveDraft(); setPhase('ready'); resizeInput(); renderPending(); pollJob(state.job.id); return;
      }
      state.turns = await api('/api/sessions/' + encodeURIComponent(sid));
    } catch (_) { /* Keep the question in the composer for explicit retry. */ }
    state.job = null; setPhase('ready'); renderTurns(); resizeInput(); report(error, true); status('发送未完成，问题已保留在输入框');
  }
}

async function stopJob() {
  if (!state.job?.id || state.job.status === 'cancelling') return;
  const id = state.job.id;
  try { await api('/api/cancel', {job: id}); if (state.job?.id === id) { state.job.status = 'cancelling'; renderPending(); } }
  catch (error) { report(error, true); }
}

function confirmAction(title, description, label) {
  if ($('#confirm-dialog').open) return Promise.resolve(false);
  $('#dialog-title').textContent = title; $('#dialog-description').textContent = description;
  $('#dialog-confirm').textContent = label;
  $('#confirm-dialog').showModal(); $('#dialog-cancel').focus();
  return new Promise(resolve => { dialogResolve = resolve; });
}
function closeDialog(confirmed) {
  const resolve = dialogResolve; dialogResolve = null;
  $('#confirm-dialog').close(); if (resolve) resolve(confirmed);
}

async function removeSession(id) {
  const session = state.sessions.find(s => s.id === id);
  if (!session || state.phase !== 'ready') return;
  const confirmed = await confirmAction('删除这个会话？', '“' + session.title + '”中的所有消息将被永久删除。\n如果正在生成回答，将先停止任务。此操作无法撤销。', '删除会话');
  if (!confirmed) return;
  const current = state.session === id;
  setPhase('mutating'); status('正在删除会话…');
  ++pollTicket; ++listTicket;
  try {
    const jobs = await api('/api/jobs?session=' + encodeURIComponent(id));
    for (const job of jobs) {
      await api('/api/cancel', {job: job.id});
      const deadline = Date.now() + 20000;
      while (!terminal.has((await api('/api/jobs/' + job.id)).status)) {
        if (Date.now() >= deadline) throw new Error('任务还在停止中，会话尚未删除，请稍后重试');
        await sleep(250);
      }
    }
    await api('/api/delete', {session: id});
    storage('maritime-draft-' + id, null);
    state.sessions = state.sessions.filter(s => s.id !== id); renderSessions();
    if (current) {
      state.session = null; state.job = null; state.turns = []; $('#question').value = ''; storage('maritime-session', null);
      // Reuse an existing conversation; an empty list stays empty.
      if (state.sessions.length) await selectSession(state.sessions[0].id, false);
      else await freshSession(false);
    } else {
      setPhase('ready');
      if (state.job?.id) pollJob(state.job.id);
    }
    dismissNotice(); status('会话已删除');
  } catch (error) {
    setPhase('ready'); report(error, true); status('删除未完成，请重新连接查看会话');
    if (state.job?.id) pollJob(state.job.id);
  }
}

async function clearSession() {
  if (state.phase !== 'ready' || state.job || !state.turns.length) return;
  if (!await confirmAction('清空当前会话？', '所有消息将被永久清空，会话本身会保留。此操作无法撤销。', '清空消息')) return;
  const sid = state.session; setPhase('mutating');
  try { await api('/api/clear', {session: sid}); await refreshSessions(); await selectSession(sid); dismissNotice(); status('消息已清空'); }
  catch (error) { setPhase('ready'); report(error, true); }
}

async function initialize() {
  ++pollTicket; setPhase('loading'); dismissNotice();
  try {
    const rows = await refreshSessions(), saved = storage('maritime-session');
    if (rows.length && saved !== 'new') await selectSession(rows.some(s => s.id === saved) ? saved : rows[0].id);
    else await freshSession(false);
  } catch (error) { setPhase('ready'); status('连接失败，请重新连接'); report(error, true); }
}

$('#new').onclick = () => freshSession().catch(report);
$('#delete').onclick = () => removeSession(state.session).catch(report);
$('#clear').onclick = () => clearSession().catch(report);
$('#cancel').onclick = () => stopJob().catch(report);
$('#composer').onsubmit = sendQuestion;
$('#session-filter').oninput = renderSessions;
$('#question').oninput = () => { resizeInput(); saveDraft(); };
$('#question').onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) { event.preventDefault(); sendQuestion(event); }
};
$('#notice-close').onclick = dismissNotice;
$('#reload').onclick = () => { saveDraft(); initialize().catch(report); };
$('#dialog-cancel').onclick = () => closeDialog(false);
$('#dialog-confirm').onclick = () => closeDialog(true);
$('#confirm-dialog').addEventListener('cancel', event => { event.preventDefault(); closeDialog(false); });
$('#confirm-dialog').addEventListener('click', event => { if (event.target === $('#confirm-dialog')) closeDialog(false); });
$('#sidebar-open').onclick = () => sidebar(true);
$('#sidebar-close').onclick = () => { sidebar(false); $('#sidebar-open').focus(); };
$('#sidebar-overlay').onclick = () => sidebar(false);
document.addEventListener('keydown', event => { if (event.key === 'Escape') sidebar(false); });
$('#scroll-bottom').onclick = scrollBottom;
$('#messages').onscroll = () => { $('#scroll-bottom').hidden = nearBottom(); };
for (const suggestion of document.querySelectorAll('[data-question]')) suggestion.onclick = () => {
  $('#question').value = suggestion.dataset.question; resizeInput(); saveDraft(); $('#question').focus();
};
window.addEventListener('pagehide', saveDraft);
initialize().catch(report);
