import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setTimeout as nextTask } from 'node:timers/promises';
import { loadAllData, setLocalResult } from '../src/data.ts';

test('Best Bets shows the shortlist first and only publishes current records', async t => {
  const board = { innerHTML: '', querySelectorAll: () => [] };
  const records = { innerHTML: '' };
  let active = false;
  const daily = {
    classList: {
      add: () => { active = true; },
      remove: () => { active = false; },
      contains: () => active,
    },
  };
  const ui = {} as {
    switchTab: (name: string) => void;
    setDailyDecisionFilter: (filter: string) => void;
  };
  const writes: { decision: string; rows: { key: string; wins: number; losses: number }[] }[] = [];
  const globals = {
    window: ui,
    document: {
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: (selector: string) => selector === '.tab-content' ? [daily] : [],
      getElementById: (id: string) => ({
        'tab-daily': daily, 'daily-container': board, 'daily-records': records,
      })[id] || null,
    },
    localStorage: {
      getItem: () => null,
      setItem(key: string, value: string) {
        if (key.startsWith('pickledger_bestbets_filter_ledger')) writes.push(JSON.parse(value));
      },
    },
  };
  for (const [key, value] of Object.entries(globals)) {
    const original = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => {
      if (original) Object.defineProperty(globalThis, key, original);
      else Reflect.deleteProperty(globalThis, key);
    });
  }
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    if (url !== './data/model_cache/latest.json') return new Response(null, { status: 404 });
    return Response.json({
      date: '2026-10-08',
      models: { nfl: { ok: true, picks: [
        { id: 'one', sport: 'NFL', pick: 'Away ML', decision: 'BET', result: 'win' },
        { id: 'two', sport: 'NFL', pick: 'Over 45', decision: 'LEAN', result: 'loss' },
      ] } },
    });
  });
  await import('../src/main.ts');
  await loadAllData({ includeHistory: false });

  ui.switchTab('daily');
  assert.match(board.innerHTML, /<h1>Best bets<\/h1>/);
  assert.match(board.innerHTML, /Working out how each list has done/);
  assert.equal(writes.length, 0);
  ui.switchTab('search');
  await nextTask(0);
  assert.equal(writes.length, 0);

  ui.switchTab('daily');
  ui.setDailyDecisionFilter('BET');
  await nextTask(0);
  assert.equal(writes.length, 1);
  assert.equal(writes[0].decision, 'BET');
  assert.equal(writes[0].rows.find(row => row.key === 'picks')?.wins, 1);
  assert.match(records.innerHTML, /How each list has done/);

  // Filter changes reuse completed work. A grade change must discard an
  // in-flight replay even if the number of picks stays the same.
  ui.setDailyDecisionFilter('LEAN');
  assert.equal(writes[1].rows.find(row => row.key === 'picks')?.losses, 1);
  setLocalResult('two', 'pending');
  ui.switchTab('daily');
  setLocalResult('two', 'win');
  await nextTask(0);
  await nextTask(0);
  assert.equal(writes.length, 3);
  assert.equal(writes[2].rows.find(row => row.key === 'picks')?.wins, 1);
});
