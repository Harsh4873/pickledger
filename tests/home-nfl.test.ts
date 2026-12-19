import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { getTeamPicks, loadAllData } from '../src/data.ts';

test('Home ranks only verified NFL sides above the exact price and keeps the full board', async t => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  assert.match(html, /id="home-nfl-prices"[^>]*><\/section>\s*<section id="simulator-research"/);
  const section = { hidden: true, innerHTML: '' };
  const ui = {} as { switchTab: (tab: string) => void };
  const date = '2026-12-19';
  let now = Date.parse(date + 'T16:00:00Z');
  t.mock.method(Date, 'now', () => now);
  const button = {
    dataset: { date }, click() {},
    addEventListener(_event: string, handler: () => void) { this.click = handler; },
  };
  const calendar = {
    classList: { toggle() {} },
    querySelectorAll: (selector: string) => selector === '[data-date]' ? [button] : [],
  };
  Object.assign(globalThis, {
    window: ui,
    document: {
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: () => [],
      getElementById: (id: string) => id === 'home-nfl-prices' ? section : id === 'home-date-popover' ? calendar : null,
    },
  });
  t.after(() => {
    Reflect.deleteProperty(globalThis, 'window');
    Reflect.deleteProperty(globalThis, 'document');
  });
  const base = {
    date, sport: 'NFL', decision_basis: 'nfl_side_price', market: 'h2h', matchup: 'CIN @ KC',
    decision: 'LEAN', units: 0, probability: 0.61, odds: -150, opposite_odds: 130,
    market_break_even_probability: 0.6, odds_source: 'posted_market', market_priced: true,
    start_time: date + 'T18:00:00Z', market_updated_at: date + 'T15:55:00Z',
  };
  const picks = [
    { ...base, pick: 'KC ML (CIN @ KC)' },
    { ...base, pick: 'CIN +3.5 (CIN @ KC)', market: 'spread', line: 3.5, market_line: 3.5,
      odds: 105, opposite_odds: -125, probability: 0.52, market_break_even_probability: 100 / 205 },
    { ...base, pick: 'Below price', probability: 0.59, decision: 'PASS', start_time: date + 'T20:00:00Z' },
    { ...base, pick: 'Changed price', odds: -165 },
    { ...base, pick: 'Assumed price', odds_source: 'assumed' },
    { ...base, pick: 'Stale price', market_updated_at: '2026-12-17T15:55:00Z' },
    { ...base, pick: 'Other market', market: 'totals' },
    { ...base, pick: 'Already started', start_time: date + 'T15:58:00Z' },
    { ...base, pick: 'Already graded', result: 'win' },
  ];
  t.mock.method(globalThis, 'fetch', async (path: string) => path === './data/model_cache/latest.json'
    ? Response.json({ date, models: { nfl: { ok: true, picks } } })
    : new Response(null, { status: 404 }));
  await import('../src/main.ts');
  await loadAllData({ includeHistory: false });
  ui.switchTab('home');
  button.click();
  assert.equal(getTeamPicks().length, picks.length);
  assert.equal(section.hidden, false);
  assert.match(section.innerHTML, /CIN \+3\.5 · \+105[\s\S]*KC ML · -150/);
  assert.match(section.innerHTML, /\+1.00 pp/);
  assert.match(section.innerHTML, /61.00%.*Break-even 60.00%/);
  assert.doesNotMatch(section.innerHTML, /Below|Changed|Assumed|Already|Other market|Stale/);
  now = Date.parse(date + 'T18:00:00Z');
  ui.switchTab('home');
  assert.match(section.innerHTML, /No upcoming NFL sides/);
  assert.doesNotMatch(section.innerHTML, /CIN|KC/);
  button.dataset.date = '2026-12-20';
  button.click();
  assert.equal(section.hidden, true);
  assert.equal(getTeamPicks().length, picks.length);
});
