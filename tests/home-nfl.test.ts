import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { getTeamPicks, loadAllData } from '../src/data.ts';

test('Home separates NHL prices from cover forecasts and ranks only verified NFL sides', async t => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  assert.match(html, /id="home-nfl-prices"[^>]*><\/section>\s*<section id="home-nhl-prices"/);
  const section = { hidden: true, innerHTML: '' };
  const nhl = { hidden: true, innerHTML: '' };
  const ml = { hidden: true, innerHTML: '' };
  assert.match(html, /id="home-nhl-prices"[^>]*><\/section>\s*<section id="home-nhl-ml-prices"/);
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
      getElementById: (id: string) => ({
        'home-nfl-prices': section, 'home-nhl-prices': nhl, 'home-nhl-ml-prices': ml, 'home-date-popover': calendar,
      } as Record<string, unknown>)[id] ?? null,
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
  const quote = date + 'T15:55:00Z';
  const puck = {
    date, sport: 'NHL', market: 'spread', decision: 'PASS', units: 0, start_time: date + 'T18:00:00Z',
    away_team: 'Philadelphia Flyers', home_team: 'Boston Bruins', matchup: 'PHI @ BOS', pick: 'Boston Bruins +1.5',
    line: 1.5, market_line: 1.5, odds: -220, opposite_odds: 180, probability: .60, side: 'home',
    odds_source: 'draftkings', price_verified: true, market_priced: true,
    market_retrieved_at: quote, market_odds_captured_at: quote,
    puck_line_price: { side: 'away', team: 'Philadelphia Flyers', probability: .40, line: -1.5, odds: 180, above_price: true },
  };
  const winner = {
    date, sport: 'NHL', season_type: 'REG', market: 'h2h', decision: 'PASS', units: 0,
    start_time: date + 'T18:00:00Z', market_retrieved_at: quote, market_odds_captured_at: quote,
    market_priced: true, odds_source: 'draftkings', price_verified: true, odds: -140, opposite_odds: 120,
    team: 'Boston Bruins', home_team: 'Boston Bruins', away_team: 'Philadelphia Flyers', matchup: 'PHI @ BOS',
    pick: 'Boston Bruins ML', side: 'home', probability: .6, moneyline_price: {
      rule: 'nhl_ml_winner_above_price_v1', team: 'Boston Bruins', side: 'home', probability: .6,
      odds: -140, opposite_odds: 120, above_price: true, worst_odds: -149,
    },
  };
  const hockey = [
    winner,
    { ...winner, pick: 'Changed odds', odds: -142 },
    { ...winner, pick: 'Changed opponent price', opposite_odds: 125 },
    { ...winner, pick: 'Wrong side', moneyline_price: { ...winner.moneyline_price, side: 'away' } },
    { ...winner, pick: 'Stale ML', market_retrieved_at: '2026-12-17T16:30Z', market_odds_captured_at: '2026-12-17T16:30Z' },
    { ...winner, pick: 'Moneyline finished', result: 'win' },
    { ...winner, pick: 'Tied price', start_time: date + 'T21:00:00Z', odds: -150,
      moneyline_price: { ...winner.moneyline_price, odds: -150 } },
    { ...winner, team: 'Minnesota Wild', away_team: 'Minnesota Wild', pick: 'Minnesota Wild ML',
      matchup: 'MIN @ BOS', side: 'away', probability: .65,
      moneyline_price: { ...winner.moneyline_price, probability: .65, side: 'away', team: 'Minnesota Wild', worst_odds: -185 } },
    puck, { ...puck, pick: 'Line changed', market_line: -1.5 },
    { ...puck, pick: 'Price changed', opposite_odds: 160 },
    { ...puck, pick: 'Expired', market_retrieved_at: '2026-12-17T16:30Z', market_odds_captured_at: '2026-12-17T16:30Z' },
    { ...puck, pick: 'Started', start_time: date + 'T16:00:00Z' },
    { ...puck, pick: 'No edge', probability: .66, start_time: date + 'T21:00:00Z',
      puck_line_price: { ...puck.puck_line_price, above_price: false } },
  ];
  t.mock.method(globalThis, 'fetch', async (path: string) => path === './data/model_cache/latest.json'
    ? Response.json({ date, models: { nfl: { ok: true, picks }, nhl: { ok: true, picks: hockey } } })
    : new Response(null, { status: 404 }));
  await import('../src/main.ts');
  await loadAllData({ includeHistory: false });
  ui.switchTab('home');
  button.click();
  assert.equal(getTeamPicks().length, picks.length + hockey.length);
  assert.equal(section.hidden, false);
  assert.equal(ml.hidden, false);
  assert.match(ml.innerHTML, /NHL moneylines above break-even/);
  assert.equal(ml.innerHTML.match(/<article/g)?.length, 2);
  assert.match(ml.innerHTML, /Minnesota Wild ML · -140[\s\S]*Boston Bruins ML · -140/);
  assert.match(ml.innerHTML, /60.00%.*Break-even 58.33%/);
  assert.match(ml.innerHTML, /Price needed.*-149.*or better/);
  assert.ok(getTeamPicks().some(row => row.pick === winner.pick && row.decision === 'PASS' && row.units === 0));
  assert.equal(nhl.hidden, false);
  assert.match(nhl.innerHTML, /Opposite the forecast/);
  assert.match(nhl.innerHTML, /Philadelphia Flyers -1.5 · \+180/);
  assert.match(nhl.innerHTML, /40.00%.*Break-even 35.71%/);
  assert.equal(nhl.innerHTML.match(/<article/g)?.length, 1);
  assert.ok(getTeamPicks().some(row => row.pick === puck.pick && row.decision === 'PASS' && row.units === 0));
  assert.match(section.innerHTML, /CIN \+3\.5 · \+105[\s\S]*KC ML · -150/);
  assert.match(section.innerHTML, /\+1.00 pp/);
  assert.match(section.innerHTML, /61.00%.*Break-even 60.00%/);
  assert.doesNotMatch(section.innerHTML, /Below|Changed|Assumed|Already|Other market|Stale/);
  now = Date.parse(date + 'T18:00:00Z');
  ui.switchTab('home');
  assert.match(section.innerHTML, /No upcoming NFL sides/);
  assert.match(nhl.innerHTML, /No verified price/);
  assert.match(ml.innerHTML, /No verified price/);
  assert.doesNotMatch(section.innerHTML, /CIN|KC/);
  button.dataset.date = '2026-12-20';
  button.click();
  assert.equal(section.hidden, true);
  assert.equal(nhl.hidden, true);
  assert.equal(ml.hidden, true);
  assert.equal(getTeamPicks().length, picks.length + hockey.length);
});
