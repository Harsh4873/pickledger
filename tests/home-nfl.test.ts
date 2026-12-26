import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { getTeamPicks, loadAllData } from '../src/data.ts';

test('Home separates NHL prices from cover forecasts and ranks only verified NFL sides', async t => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  assert.match(html, /id="home-nfl-prices"[^>]*><\/section>\s*<section id="home-nhl-prices"/);
  const prices = { hidden: true, innerHTML: '' };
  const reviewed = { innerHTML: '' };
  const report = { innerHTML: '' };
  const audit = {
    dataset: {}, openReport() {},
    addEventListener(_event: string, handler: () => void) { this.openReport = handler; },
  };
  assert.match(html, /id="home-price-audit"/);
  const section = { hidden: true, innerHTML: '' };
  const nhl = { hidden: true, innerHTML: '' };
  const totals = { hidden: true, innerHTML: '' };
  assert.match(html, /id="home-nhl-totals-prices"/);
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
        'home-sport-prices': prices, 'home-reviewed-winners': reviewed,
        'home-price-audit': audit, 'home-price-report': report,
        'home-nfl-prices': section, 'home-nhl-prices': nhl, 'home-nhl-ml-prices': ml, 'home-nhl-totals-prices': totals, 'home-date-popover': calendar,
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
    { ...base, pick: 'CIN +3.5 (CIN @ BUF)', matchup: 'CIN @ BUF', market: 'spread', line: 3.5, market_line: 3.5,
      odds: 105, opposite_odds: -125, probability: 0.52, market_break_even_probability: 100 / 205 },
    { ...base, pick: 'BUF ML (CIN @ BUF)', matchup: 'CIN @ BUF' },
    { ...base, pick: 'Below price', probability: 0.59, decision: 'PASS', start_time: date + 'T20:00:00Z' },
    { ...base, pick: 'Changed price', odds: -165 },
    { ...base, pick: 'Assumed price', odds_source: 'assumed' },
    { ...base, pick: 'Stale price', market_updated_at: '2026-12-17T15:55:00Z' },
    { ...base, pick: 'Other market', market: 'totals' },
    { date, sport: 'NFL', decision: 'PASS', projection_only: true, pick: 'Projected total 44.1', market: 'totals' },
    { ...base, pick: 'Already started', start_time: date + 'T15:58:00Z' },
    { ...base, pick: 'Already graded', result: 'win' },
  ];
  const quote = date + 'T15:55:00Z';
  const college = {
    date, sport: 'CFB', market: 'h2h', pick: 'B ML (A @ B)', team: 'B', home_team: 'B', away_team: 'A',
    game_id: '1', matchup: 'A @ B', side: 'home', decision: 'PASS', units: 0,
    probability: .6, odds: -140, market_priced: true, odds_source: 'posted_market',
    start_time: date + 'T18:00:00Z', market_updated_at: quote, market_odds_captured_at: quote,
    certification_timing: { trusted: true, published_at: quote },
  };
  const cfb = [
    { ...college, pregame_snapshot: college },
    { ...college, pick: 'C ML (A @ C)', team: 'C', home_team: 'C', pregame_snapshot: college },
    { ...college, id: 'tie', game_id: '2', odds: -150, pregame_snapshot: { ...college, game_id: '2' } },
    { ...college, id: 'moved', game_id: '3', pregame_snapshot: { ...college, game_id: '3', probability: .51 } },
  ];
  const puck = {
    date, sport: 'NHL', market: 'spread', decision: 'PASS', units: 0, start_time: date + 'T18:00:00Z',
    away_team: 'Philadelphia Flyers', home_team: 'New York Rangers', matchup: 'PHI @ NYR', pick: 'New York Rangers +1.5',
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
  const total = {
    date, sport: 'NHL', season_type: 'REG', market: 'totals', decision: 'PASS', units: 0,
    start_time: date + 'T18:00:00Z', market_retrieved_at: quote, market_odds_captured_at: quote,
    market_priced: true, odds_source: 'draftkings', price_verified: true, odds: -110, opposite_odds: -110,
    matchup: 'PHI @ BOS', pick: 'Under 6.5', direction: 'under', line: 6.5, market_line: 6.5,
    probability: .55, push_probability: 0, total_price: {
      rule: 'nhl_totals_ev5_cap125_v1', market: 'totals', line: 6.5, direction: 'under', quoted_at: quote,
      odds: -110, opposite_odds: -110, probability: .55, push_probability: 0, shortlisted: true, worst_odds: -110,
    },
  };
  const expired = '2026-12-17T16:30Z';
  const hockey = [
    total, { ...total, pick: 'Different direction', direction: 'over' },
    { ...total, pick: 'Moved line', line: 5.5, market_line: 5.5 },
    { ...total, pick: 'Moved price', odds: 105 },
    { ...total, pick: 'Changed push', push_probability: .1 },
    { ...total, pick: 'Expired total', market_retrieved_at: expired, market_odds_captured_at: expired,
      total_price: { ...total.total_price, quoted_at: expired } },
    { ...total, pick: 'No signal', start_time: date + 'T21:00:00Z', total_price: { ...total.total_price, shortlisted: false } },
    { ...total, pick: 'Graded', result: 'loss' },
    { ...total, pick: 'Team total', team: 'PHI', market: 'team_total',
      total_price: { ...total.total_price, market: 'team_total', team: 'PHI' } },
    { ...total, pick: 'Over 6', matchup: 'MIN @ DAL', direction: 'over', line: 6, market_line: 6, odds: 120,
      probability: .45, push_probability: .1, total_price: { ...total.total_price, direction: 'over',
        line: 6, odds: 120, probability: .45, push_probability: .1, worst_odds: 112 } },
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
    ? Response.json({ date, models: { cfb: { ok: true, picks: cfb }, nfl: { ok: true, picks }, nhl: { ok: true, picks: hockey } } })
    : new Response(null, { status: 404 }));
  await import('../src/main.ts');
  await loadAllData({ includeHistory: false });
  ui.switchTab('home');
  button.click();
  assert.equal(getTeamPicks().length, picks.length + hockey.length + cfb.length);
  assert.equal(prices.hidden, false);
  assert.equal(reviewed.innerHTML.match(/<article/g)?.length, 1);
  assert.match(reviewed.innerHTML, /B ML<[\s\S]*<strong>-140</);
  assert.match(reviewed.innerHTML, /60\.0% to win\. Good down to -149\./);
  assert.equal(report.innerHTML, '');
  audit.openReport();
  assert.match(report.innerHTML, /Five cents worse/);
  assert.match(report.innerHTML, /Retrained moneylines/);
  assert.match(report.innerHTML, /Retrained CFB spreads[\s\S]*17–21–1/);
  assert.match(report.innerHTML, /Retrained CFB moneylines[\s\S]*56–25–0[\s\S]*40–23–0/);
  assert.match(report.innerHTML, /Retrained CFB game totals[\s\S]*5–5–0/);
  assert.match(report.innerHTML, /Retrained WNBA spreads[\s\S]*20–14–0[\s\S]*136 other archived price pairs/);
  assert.match(report.innerHTML, /Retrained WNBA moneylines[\s\S]*19 matched pregame prices/);
  assert.match(report.innerHTML, /Retrained WNBA game totals[\s\S]*20–21–0/);
  assert.match(report.innerHTML, /Retrained NHL puck lines/);
  assert.match(report.innerHTML, /Retrained NHL moneylines/);
  assert.match(report.innerHTML, /Retrained NHL game totals/);
  assert.match(report.innerHTML, /Retrained NHL team totals[\s\S]*954 forecasts/);
  assert.match(report.innerHTML, /Retrained NFL spreads[\s\S]*31–13–1/);
  assert.match(report.innerHTML, /Retrained NFL moneylines[\s\S]*21–10–0/);
  assert.match(report.innerHTML, /Retrained NFL totals[\s\S]*Testing only/);
  assert.ok(getTeamPicks().some(p => p.pick === 'Projected total 44.1' && p.odds == null));
  assert.match(report.innerHTML, /Brier score, lower is better/);
  assert.match(report.innerHTML, /Too few signals to establish an edge/);
  assert.match(report.innerHTML, /No verified sample/);
  assert.match(report.innerHTML, /Retrained MLB run lines[\s\S]*204 paired pregame prices/);
  assert.match(report.innerHTML, /Retrained MLB moneylines[\s\S]*19–21–0/);
  assert.match(report.innerHTML, /Retrained MLB game totals[\s\S]*Blend 32–19–0/);
  assert.match(report.innerHTML, /Retrained MLB team totals[\s\S]*13–11–0/);
  assert.match(report.innerHTML, /Retrained MLB first five winners[\s\S]*12–10–4/);
  assert.match(report.innerHTML, /Retrained MLB first five totals[\s\S]*10–11–0/);
  assert.match(report.innerHTML, /NFL/);
  assert.match(report.innerHTML, /Tennis/);
  assert.equal(section.hidden, false);
  assert.equal(totals.hidden, false);
  assert.equal(totals.innerHTML.match(/<article/g)?.length, 2);
  assert.match(totals.innerHTML, /Over 6<[\s\S]*\+120<[\s\S]*Under 6.5<[\s\S]*-110</);
  assert.match(totals.innerHTML, /50\.0% to win, pushes left out\. Good down to \+112\./);
  assert.match(totals.innerHTML, /needs 45\.5% to break even/);
  assert.equal(ml.hidden, false);
  assert.match(ml.innerHTML, /NHL moneylines our model likes/);
  assert.equal(ml.innerHTML.match(/<article/g)?.length, 2);
  assert.match(ml.innerHTML, /Minnesota Wild ML<[\s\S]*-140<[\s\S]*Boston Bruins ML<[\s\S]*-140</);
  assert.match(ml.innerHTML, /60\.0% to win\. Good down to -149\./);
  assert.match(ml.innerHTML, /needs 58\.3% to break even/);
  assert.ok(getTeamPicks().some(row => row.pick === winner.pick && row.decision === 'PASS' && row.units === 0));
  assert.equal(nhl.hidden, false);
  assert.match(nhl.innerHTML, /The model thinks the other side is likelier/);
  assert.match(nhl.innerHTML, /Philadelphia Flyers -1.5<[\s\S]*\+180</);
  assert.match(nhl.innerHTML, /40\.0% to cover\. The price needs 35\.7%\./);
  assert.equal(nhl.innerHTML.match(/<article/g)?.length, 1);
  assert.ok(getTeamPicks().some(row => row.pick === puck.pick && row.decision === 'PASS' && row.units === 0));
  assert.match(section.innerHTML, /CIN \+3\.5<[\s\S]*\+105<[\s\S]*KC ML<[\s\S]*-150</);
  assert.match(section.innerHTML, /Left out BUF ML because our NFL model has CIN \+3\.5\. We only back one side of a game\./);
  assert.equal(section.innerHTML.match(/<article/g)?.length, 2);
  assert.match(section.innerHTML, /61\.0% to win\. The price needs 60\.0%\./);
  assert.doesNotMatch(section.innerHTML, /Below|Changed|Assumed|Already|Other market|Stale/);
  now = Date.parse(date + 'T18:00:00Z');
  ui.switchTab('home');
  assert.equal(reviewed.innerHTML, '');
  assert.match(section.innerHTML, /No side today has a better chance/);
  assert.match(nhl.innerHTML, /None today has a better chance/);
  assert.match(ml.innerHTML, /None today has a better chance/);
  assert.match(totals.innerHTML, /None today clears the price check/);
  assert.doesNotMatch(section.innerHTML, /CIN|KC|BUF/);
  button.dataset.date = '2026-12-20';
  button.click();
  assert.equal(section.hidden, true);
  assert.equal(nhl.hidden, true);
  assert.equal(ml.hidden, true);
  assert.equal(totals.hidden, true);
  assert.equal(getTeamPicks().length, picks.length + hockey.length + cfb.length);
});

test('MLB price cards require a verified current price and the same initial winner', async () => {
  const { reviewedWinner } = await import('../src/sport-prices.ts');
  const now = Date.parse('2026-08-01T16:00Z');
  const quote = '2026-08-01T15:30Z';
  const row = {
    id: 'abc', date: '2026-08-01', sport: 'MLB', source: 'MLB ML', market_type: 'h2h',
    team: 'Tigers', pick: 'Tigers ML (Pirates vs Tigers)', result: 'pending' as const,
    start_time: '2026-08-01T20:30Z', decision: 'PASS', units: 0, pl: 0,
    probability: .64, odds: -120, market_priced: true, price_verified: true,
    odds_source: 'posted_market', market_updated_at: quote,
    certification_timing: { trusted: true, published_at: quote },
  };
  const pick = { ...row, pregame_snapshot: row };
  assert.equal(reviewedWinner(pick, now)?.limit, -177);
  assert.equal(reviewedWinner({ ...pick, mlb_form: { mode: 'retrained' } }, now), null);
  const updated = '2026-08-01T15:59Z';
  const refreshed = { ...pick, market_updated_at: updated, market_odds_captured_at: updated,
    market_odds_provider: 'espn_scoreboard:DraftKings', price_source: 'espn_scoreboard:DraftKings',
    odds: -130, selected_odds: -130 };
  assert.equal(reviewedWinner(refreshed, now)?.odds, -130);
  assert.equal(reviewedWinner({ ...refreshed, selected_odds: -120 }, now), null);
  assert.equal(reviewedWinner({ ...refreshed, pregame_snapshot: refreshed }, now), null);
  assert.equal(reviewedWinner({ ...refreshed, odds: -180, selected_odds: -180 }, now), null);
  for (const change of [
    { odds_source: 'assumed' }, { selected_odds: -125 }, { odds: -180 }, { price_verified: false },
    { source: 'NBA New' }, { scraped: true }, { certification_timing: undefined },
    { market_updated_at: '2026-07-31T15:30Z' }, { market_updated_at: '2026-08-01T17:30Z' },
    { pregame_snapshot: { ...row, team: 'Pirates' } }, { pregame_snapshot: { ...row, odds: -220 } },
    { probability: .5 }, { market_type: 'totals' }, { start_time: quote }, { result: 'win' as const },
  ]) assert.equal(reviewedWinner({ ...pick, ...change }, now), null);
  assert.equal(pick.decision, 'PASS');
  assert.equal(pick.units, 0);
});

test('MLB total cards require a matching blend, price pair and push-adjusted edge on both quotes', async () => {
  const { reviewedMlbTotal } = await import('../src/sport-prices.ts');
  const quote = '2027-05-01T15:30Z';
  const now = Date.parse('2027-05-01T16:00Z');
  const row = {
    id: 'total', date: '2027-05-01', sport: 'MLB', source: 'MLB Total', market: 'totals',
    pick: 'Over 8 (A @ B)', game_id: '123', result: 'pending' as const, season_type: 'regular',
    start_time: '2027-05-01T20:30Z', decision: 'PASS', units: 0, pl: 0, direction: 'over',
    probability: .56, push_probability: .12, mlb_form: { mode: 'blend' }, price_verified: true,
    line: 8, market_line: 8, odds: -110, selected_odds: -110, opposite_odds: -110,
    market_over_odds: -110, market_under_odds: -110, market_priced: true,
    market_odds_provider: 'espn_scoreboard:DraftKings', price_source: 'espn_scoreboard:DraftKings',
    line_source: 'posted_market', odds_source: 'posted_market', market_updated_at: quote,
    market_odds_captured_at: quote, certification_timing: { trusted: true, published_at: quote },
  };
  const pick = { ...row, pregame_snapshot: row };
  assert.equal(reviewedMlbTotal(pick, now)?.limit, -112);
  for (const change of [
    { mlb_form: { mode: 'retrained' } }, { line_source: 'reference' }, { market_line: 8.5 },
    { opposite_odds: null }, { direction: 'under' }, { odds: -130 }, { market_priced: false },
    { push_probability: .35 }, { probability: .51 }, { market_updated_at: row.start_time },
  ]) {
    assert.equal(reviewedMlbTotal({ ...pick, ...change }, now), null);
    assert.equal(reviewedMlbTotal({ ...pick, pregame_snapshot: { ...row, ...change } }, now), null);
  }
});

test('WNBA spreads need an unchanged selection above both prices with current results', async () => {
  const { reviewedWnbaSpread } = await import('../src/sport-prices.ts');
  const date = '2027-06-11';
  const quote = date + 'T15:30Z';
  const now = Date.parse(date + 'T16:00Z');
  const fit = { mode: 'retrained', version: 'wnba_team_form_v1', first: .4, push: .04, history_current: true };
  const row = {
    id: 'spread', date, sport: 'WNBA', source: 'WNBA Spread', market: 'spread',
    pick: 'Chicago Sky +6.0 (Chicago Sky @ Indiana Fever)', game_id: '777', espn_event_id: '777',
    result: 'pending' as const, season_type: 'regular', side: 'away', team: 'Chicago Sky',
    home_team: 'Indiana Fever', away_team: 'Chicago Sky', start_time: date + 'T23:00Z',
    decision: 'PASS', units: 0, pl: 0, probability: .6, push_probability: .04, wnba_form: fit,
    line: 6, market_line: 6, odds: -110, selected_odds: -110, opposite_odds: -110,
    market_odds_provider: 'espn_scoreboard:DraftKings', price_source: 'espn_scoreboard:DraftKings',
    line_source: 'posted_market', odds_source: 'posted_market', market_updated_at: quote,
    market_odds_captured_at: quote, market_priced: true, price_verified: true,
    certification_timing: { trusted: true, published_at: quote },
  };
  const pick = { ...row, pregame_snapshot: row };
  const card = reviewedWnbaSpread(pick, now);
  assert.equal(card?.limit, -149);
  assert.equal(card?.history.selected, 34);
  for (const change of [
    { line_source: 'reference' }, { market_line: -6 }, { line: 5.5 }, { opposite_odds: null },
    { side: 'home' }, { push_probability: 0 }, { wnba_form: { ...fit, history_current: false } },
    { odds: -150, selected_odds: -150, opposite_odds: 125 }, { market_priced: false },
    { market_updated_at: row.start_time }, { probability: .51 }, { team: 'Indiana Fever' },
    { market_updated_at: '2027-06-09T16:00Z', market_odds_captured_at: '2027-06-09T16:00Z' },
  ]) {
    assert.equal(reviewedWnbaSpread({ ...pick, ...change }, now), null);
    assert.equal(reviewedWnbaSpread({ ...pick, pregame_snapshot: { ...row, ...change } }, now), null);
  }
  assert.equal(reviewedWnbaSpread(pick, Date.parse(row.start_time)), null);
});

test('Home only highlights the verified previous CFB winner above both pregame prices', async () => {
  const { reviewedWinner } = await import('../src/sport-prices.ts');
  const now = Date.parse('2027-01-01T16:00Z');
  const quote = '2027-01-01T15:30Z';
  const fit = { version: 'cfb_form_v3', mode: 'previous', previous: .6, history_current: true };
  const row = {
    id: 'cfb', date: '2027-01-01', sport: 'CFB', source: 'CFB ML', market: 'h2h', cfb_form: fit,
    team: 'Irish', home_team: 'Irish', side: 'home', pick: 'Irish ML (A @ Irish)', result: 'pending' as const,
    start_time: '2027-01-01T20:30Z', decision: 'PASS', units: 0, pl: 0, game_id: '1', espn_event_id: '1',
    probability: .6, odds: -120, selected_odds: -120, opposite_odds: 105, market_priced: true, price_verified: true,
    odds_source: 'posted_market', market_updated_at: quote, market_odds_captured_at: quote,
    price_source: 'espn_scoreboard:DraftKings', market_odds_provider: 'espn_scoreboard:DraftKings',
    certification_timing: { trusted: true, published_at: quote },
  };
  const pick = { ...row, pregame_snapshot: row };
  assert.equal(reviewedWinner(pick, now)?.history.net, 6.07);
  for (const change of [{ cfb_form: { ...fit, mode: 'retrained' } }, { cfb_form: { ...fit, history_current: false } },
    { market_odds_provider: 'unknown' }, { odds: -155, selected_odds: -155 }, { espn_event_id: '2' }]) {
    assert.equal(reviewedWinner({ ...pick, ...change }, now), null);
    assert.equal(reviewedWinner({ ...pick, pregame_snapshot: { ...row, ...change } }, now), null);
  }
});
