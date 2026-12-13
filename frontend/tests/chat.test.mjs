import assert from 'node:assert/strict';
import { setImmediate } from 'node:timers/promises';
import test from 'node:test';
import { createChat } from '../src/lib/chatStore.ts';

const turn = {question: '同一个问题', answer: '同一个回答', turn_id: '1'};
const active = {id: 'job', status: 'running', events: [], question: turn.question};
const complete = result => ({...active, status: 'complete', result});

function chatWith(routes) {
  const api = async (path, data) => {
    if (path === '/api/sessions') return [];
    assert.ok(path in routes, path);
    return typeof routes[path] === 'function' ? routes[path](data) : routes[path];
  };
  return createChat(api, () => null);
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
