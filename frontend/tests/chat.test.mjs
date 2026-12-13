import assert from 'node:assert/strict';
import { setImmediate } from 'node:timers/promises';
import test from 'node:test';
import { createChat } from '../src/lib/chatStore.ts';

const turn = {question: '同一个问题', answer: '同一个回答', turn_id: '1'};
const active = {id: 'job', status: 'running', events: [], question: turn.question};
const complete = result => ({...active, status: 'complete', result});

function chatWith(routes, storage = () => null) {
  const api = async (path, data) => {
    if (path === '/api/sessions' && !data) return [];
    assert.ok(path in routes, path);
    return typeof routes[path] === 'function' ? routes[path](data) : routes[path];
  };
  return createChat(api, storage);
}

for (const [name, initial, result, expected] of [
  ['finishes after loading history', [], turn, ['1']],
  ['history already has the finished answer', [turn], turn, ['1']],
  ['intentional repeat has a separate turn', [turn], {...turn, turn_id: '2'}, ['1', '2']],
]) {
  test(name, async () => {
    const chat = chatWith({
      '/api/jobs?session=a': [active],
      '/api/sessions/a': initial,
      '/api/jobs/job': complete(result),
    });
    await chat.select('a');
    await setImmediate();
    assert.equal(chat.snapshot().job, null);
    assert.deepEqual(chat.snapshot().turns.map(t => t.turn_id), expected);
    chat.dispose();
  });
}

test('a late completion never overwrites the newly selected session', async () => {
  const pending = Promise.withResolvers();
  const chat = chatWith({
    '/api/jobs?session=a': [active],
    '/api/sessions/a': [],
    '/api/jobs/job': pending.promise,
    '/api/jobs?session=b': [],
    '/api/sessions/b': [],
  });
  await chat.select('a');
  await chat.select('b');
  pending.resolve(complete(turn));
  await setImmediate();
  assert.equal(chat.snapshot().session, 'b');
  assert.deepEqual(chat.snapshot().turns, []);
  chat.dispose();
});

test('deleting another session while a job finishes does not lose the answer', async () => {
  const pending = Promise.withResolvers();
  const deleting = Promise.withResolvers();
  const chat = chatWith({
    '/api/jobs?session=a': [active],
    '/api/sessions/a': [],
    '/api/jobs/job': pending.promise,
    '/api/jobs?session=b': [],
    '/api/delete': deleting.promise,
  });
  await chat.select('a');
  const removed = chat.remove('b');
  pending.resolve(complete(turn));
  await setImmediate();
  assert.equal(chat.snapshot().phase, 'mutating');
  deleting.resolve({});
  await removed;
  assert.equal(chat.snapshot().phase, 'ready');
  assert.equal(chat.snapshot().job, null);
  assert.deepEqual(chat.snapshot().turns, [turn]);
  chat.dispose();
});

test('an older server without turn IDs uses the final saved history', async () => {
  const oldTurn = {question: turn.question, answer: turn.answer};
  const chat = chatWith({
    '/api/jobs?session=a': [active],
    '/api/sessions/a': [oldTurn],
    '/api/jobs/job': complete(oldTurn),
  });
  await chat.select('a');
  await setImmediate();
  assert.deepEqual(chat.snapshot().turns, [oldTurn]);
  chat.dispose();
});

test('a reply lost twice recovers by the original request ID', async () => {
  const attempts = [];
  const chat = createChat(async (path, data) => {
    if (path === '/api/sessions') return data ? {id: 'a'} : [];
    if (path === '/api/ask') {
      attempts.push({...data});
      throw Object.assign(new Error('offline'), {status: 0});
    }
    if (path.startsWith('/api/jobs?')) {
      const query = new URL(path, 'http://localhost').searchParams;
      assert.equal(query.get('session'), 'a');
      assert.equal(query.get('request_id'), attempts[0].request_id);
      return [{...active, request_id: attempts[0].request_id}];
    }
    assert.equal(path, '/api/jobs/job');
    return complete(turn);
  }, () => null);
  chat.fresh();
  chat.setDraft(turn.question);
  chat.submit();
  chat.submit();
  await setImmediate();
  assert.equal(attempts.length, 2);
  assert.ok(attempts[0].request_id);
  assert.deepEqual(attempts[1], attempts[0]);
  assert.deepEqual(chat.snapshot().turns, [turn]);
  assert.equal(chat.snapshot().draft, '');
  chat.dispose();
});

test('an HTTP conflict does not send the question again and keeps the draft', async () => {
  let attempts = 0;
  const chat = chatWith({
    '/api/sessions': {id: 'a'},
    '/api/ask': () => {
      attempts++;
      throw Object.assign(new Error('conflict'), {status: 409});
    },
  });
  chat.fresh();
  chat.setDraft(turn.question);
  chat.submit();
  await setImmediate();
  assert.equal(attempts, 1);
  assert.equal(chat.snapshot().draft, turn.question);
  assert.equal(chat.snapshot().notice, 'conflict');
  assert.equal(chat.snapshot().phase, 'ready');
  chat.dispose();
});

test('submitting an existing session preserves the new-session draft', async () => {
  const saved = new Map();
  const chat = chatWith({
    '/api/jobs?session=a': [],
    '/api/sessions/a': [],
    '/api/ask': {job: active.id},
    '/api/jobs/job': complete(turn),
  }, (key, value) => {
    if (value === undefined) return saved.get(key);
    if (value === null) saved.delete(key);
    else saved.set(key, value);
  });
  chat.fresh();
  chat.setDraft('另外的问题');
  await chat.select('a');
  chat.setDraft(turn.question);
  chat.submit();
  await setImmediate();
  assert.equal(chat.snapshot().draft, '');
  chat.fresh();
  assert.equal(chat.snapshot().draft, '另外的问题');
  chat.dispose();
});

test('a stale cancellation failure does not affect another session', async () => {
  const cancelling = Promise.withResolvers();
  const pending = Promise.withResolvers();
  const chat = chatWith({
    '/api/jobs?session=a': [active],
    '/api/sessions/a': [],
    '/api/jobs/job': pending.promise,
    '/api/cancel': cancelling.promise,
    '/api/jobs?session=b': [],
    '/api/sessions/b': [],
  });
  await chat.select('a');
  chat.cancel();
  await chat.select('b');
  cancelling.reject(new Error('too late'));
  pending.resolve(complete(turn));
  await setImmediate();
  assert.equal(chat.snapshot().notice, '');
  assert.equal(chat.snapshot().job, null);
  chat.dispose();
});
