import assert from 'node:assert/strict';
import { afterEach, test } from 'node:test';
import { simulatorGradeNote, simulatorRecord, simulatorSport, type SimulatorPick } from '../src/simulator-research';

import {
  getTeamPicks,
  getResearchPicks,
  getSourceStatuses,
  getParlayCardsPayload,
  getProfitDeskPayload,
  getAllPicks,
  loadAllData,
  loadLatestAndNewestDated,
  normalizedPriceProvenance,
  setPickMode,
  setHideScrapedPicks,
  setHideTennisPicks,
  setLocalResult,
} from '../src/data.ts';

type CachePayload = Record<string, unknown>;

const realFetch = globalThis.fetch;

async function freshHistoryData(name: string) {
  const url = new URL('../src/data.ts', import.meta.url);
  url.searchParams.set('history-test', name);
  return await import(url.href) as typeof import('../src/data.ts');
}

async function finishHistory(data: typeof import('../src/data.ts')) {
  await new Promise<void>((resolve, reject) => {
    void data.loadAllData({ onHistory: resolve }).catch(reject);
  });
}

function installFetch(responses: Map<string, CachePayload>): string[] {
  const requests: string[] = [];
  globalThis.fetch = async (input: RequestInfo | URL): Promise<Response> => {
    const path = typeof input === 'string' ? input : input.toString();
    requests.push(path);
    const payload = responses.get(path);
    if (!payload) return new Response(null, { status: 404 });
    return new Response(JSON.stringify(payload), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };
  return requests;
}

afterEach(() => {
  globalThis.fetch = realFetch;
  setHideScrapedPicks(false);
  setHideTennisPicks(false);
});

test('retries failed history without refetching successful dates or replacing fresh picks', { concurrency: false, timeout: 5000 }, async () => {
  const data = await freshHistoryData('file-recovery');
  const date = '2026-10-01';
  const failedDate = '2026-01-15';
  const loadedDate = '2026-01-16';
  const current = (pick: string) => ({ date, models: { nfl: { ok: true, picks: [
    { id: 'current-recovery', sport: 'NFL', pick, decision: 'BET' },
  ] } } });
  const responses = new Map<string, CachePayload>([
    ['./data/model_cache/latest.json', current('Initial current pick')],
    ['./data/model_cache/index.json', { files: [`${failedDate}.json`, `${loadedDate}.json`, `${date}.json`] }],
    [`./data/model_cache/${loadedDate}.json`, { date: loadedDate, models: { nfl: { ok: true, picks: [
      { id: 'loaded-recovery', sport: 'NFL', pick: 'Already loaded history', decision: 'BET' },
    ] } } }],
    ['./data/player_props_cache/index.json', { files: [] }],
    ['./data/parlay_cards/index.json', { files: [] }],
    ['./data/profit_desk/index.json', { files: [] }],
  ]);
  const requests = installFetch(responses);
  await finishHistory(data);
  assert.equal(data.isPickHistoryIncomplete(), true);
  assert.equal(data.isPickHistoryLoading(), false);
  assert.equal(data.getTeamPicks().some(pick => pick.date === failedDate), false);
  responses.set('./data/model_cache/latest.json', current('Corrected current pick'));
  responses.set(`./data/model_cache/${failedDate}.json`, { date: failedDate, models: { nfl: { ok: true, picks: [
    { id: 'failed-recovery', sport: 'NFL', pick: 'Recovered history', decision: 'BET', result: 'loss' },
  ] } } });
  await finishHistory(data);
  assert.equal(data.isPickHistoryIncomplete(), false);
  assert.ok(data.getTeamPicks().some(pick => pick.pick === 'Recovered history' && pick.result === 'loss'));
  assert.deepEqual(data.getTeamPicks().filter(pick => pick.date === date).map(pick => pick.pick), ['Corrected current pick']);
  assert.equal(requests.filter(path => path === `./data/model_cache/${failedDate}.json`).length, 2);
  assert.equal(requests.filter(path => path === `./data/model_cache/${loadedDate}.json`).length, 1);
});

test('does not mark history complete when a manifest request fails', { concurrency: false, timeout: 5000 }, async () => {
  const data = await freshHistoryData('manifest-recovery');
  const date = '2026-10-02';
  const older = '2026-01-17';
  const responses = new Map<string, CachePayload>([
    ['./data/model_cache/latest.json', { date, models: {} }],
    ['./data/player_props_cache/index.json', { files: [] }],
    ['./data/parlay_cards/index.json', { files: [] }],
    ['./data/profit_desk/index.json', { files: [] }],
  ]);
  installFetch(responses);
  await finishHistory(data);
  assert.equal(data.isPickHistoryIncomplete(), true);
  responses.set('./data/model_cache/index.json', { files: [`${older}.json`, `${date}.json`] });
  responses.set(`./data/model_cache/${older}.json`, { date: older, models: { nfl: { ok: true, picks: [
    { id: 'manifest-recovery', sport: 'NFL', pick: 'Manifest recovered pick', decision: 'BET' },
  ] } } });
  await finishHistory(data);
  assert.equal(data.isPickHistoryIncomplete(), false);
  assert.ok(data.getTeamPicks().some(pick => pick.pick === 'Manifest recovered pick'));
});

test('loads a newer dated payload alongside latest.json', { concurrency: false }, async () => {
  const requests = installFetch(new Map([
    ['./data/model_cache/latest.json', { date: '2026-08-26' }],
    ['./data/model_cache/index.json', { files: ['2026-08-25.json', '2026-08-27.json'] }],
    ['./data/model_cache/2026-08-27.json', { date: '2026-08-27' }],
  ]));

  const payloads = await loadLatestAndNewestDated<{ date?: string }>(
    './data/model_cache/latest.json',
    './data/model_cache/index.json',
    './data/model_cache',
    payload => payload.date || '',
  );

  assert.deepEqual(payloads.map(payload => payload.date), ['2026-08-26', '2026-08-27']);
  assert.ok(requests.includes('./data/model_cache/index.json'));
  assert.ok(requests.includes('./data/model_cache/2026-08-27.json'));
});

test('does not refetch a dated payload when latest.json already has that date', { concurrency: false }, async () => {
  const requests = installFetch(new Map([
    ['./data/model_cache/latest.json', { date: '2026-08-27' }],
    ['./data/model_cache/index.json', { files: ['2026-08-26.json', '2026-08-27.json'] }],
  ]));

  const payloads = await loadLatestAndNewestDated<{ date?: string }>(
    './data/model_cache/latest.json',
    './data/model_cache/index.json',
    './data/model_cache',
    payload => payload.date || '',
  );

  assert.deepEqual(payloads.map(payload => payload.date), ['2026-08-27']);
  assert.ok(!requests.includes('./data/model_cache/2026-08-27.json'));
});

test('falls back to the newest dated payload when latest.json is unavailable', { concurrency: false }, async () => {
  const requests = installFetch(new Map([
    ['./data/model_cache/index.json', { files: ['2026-08-27.json'] }],
    ['./data/model_cache/2026-08-27.json', { date: '2026-08-27' }],
  ]));

  const payloads = await loadLatestAndNewestDated<{ date?: string }>(
    './data/model_cache/latest.json',
    './data/model_cache/index.json',
    './data/model_cache',
    payload => payload.date || '',
  );

  assert.deepEqual(payloads.map(payload => payload.date), ['2026-08-27']);
});

test('first paint keeps prior-day models on their original date', { concurrency: false }, async () => {
  const requests = installFetch(new Map([
    ['./data/model_cache/latest.json', {
      date: '2026-08-26',
      models: {
        mlb_new: {
          ok: true,
          picks: [{ sport: 'MLB', pick: 'Yesterday model', decision: 'BET' }],
        },
      },
    }],
    ['./data/model_cache/index.json', { files: ['2026-08-26.json', '2026-08-27.json'] }],
    ['./data/model_cache/2026-08-27.json', {
      date: '2026-08-27',
      models: {
        scores24_mlb: {
          ok: true,
          picks: [{ sport: 'MLB', pick: 'Today Scores24', decision: 'BET' }],
        },
      },
    }],
  ]));

  setPickMode('team');
  await loadAllData({ includeHistory: false });

  const priorDay = getTeamPicks().filter(pick => pick.date === '2026-08-26');
  const todayTracked = getTeamPicks().filter(pick => pick.date === '2026-08-27');
  const todayResearch = getResearchPicks('2026-08-27');
  assert.deepEqual(priorDay.map(pick => pick.pick), ['Yesterday model']);
  assert.deepEqual(todayTracked.map(pick => pick.pick), []);
  assert.deepEqual(todayResearch.map(pick => pick.pick), ['Today Scores24']);
  assert.equal(todayResearch[0]?.decision, 'BET');
  assert.equal(todayResearch[0]?.research, true);
  assert.ok(requests.includes('./data/model_cache/2026-08-27.json'));
});

test('same-day refresh replaces picks, grades, and summary caches', { concurrency: false }, async () => {
  const date = '2026-09-06';
  const responses = new Map<string, CachePayload>([
    ['./data/model_cache/latest.json', { date, models: {
      nfl: { ok: true, picks: [{ id: 'refresh-pick', sport: 'NFL', pick: 'Original pick', decision: 'BET' }] },
    } }],
    ['./data/parlay_cards/latest.json', { date, cards: [{ id: 'original-card' }] }],
    ['./data/profit_desk/latest.json', { date, candidates: [{ id: 'original-candidate' }] }],
  ]);
  installFetch(responses);
  await loadAllData({ includeHistory: false });
  responses.set('./data/model_cache/latest.json', { date, models: {
    nfl: { ok: true, picks: [{ id: 'refresh-pick', sport: 'NFL', pick: 'Corrected pick', decision: 'BET', result: 'win' }] },
  } });
  responses.set('./data/parlay_cards/latest.json', { date, cards: [{ id: 'refreshed-card' }] });
  responses.set('./data/profit_desk/latest.json', { date, candidates: [{ id: 'refreshed-candidate' }] });
  await loadAllData({ includeHistory: false });
  assert.deepEqual(getTeamPicks().filter(pick => pick.date === date).map(pick => [pick.pick, pick.result]), [
    ['Corrected pick', 'win'],
  ]);
  assert.equal(getParlayCardsPayload(date)?.cards?.[0]?.id, 'refreshed-card');
  assert.equal(getProfitDeskPayload(date)?.candidates?.[0]?.id, 'refreshed-candidate');

  responses.set('./data/model_cache/latest.json', { date, models: { nfl: { ok: true, picks: [] } } });
  await loadAllData({ includeHistory: false });
  assert.deepEqual(getTeamPicks().filter(pick => pick.date === date), []);
});

test('publishes scraped tips and CFB shadow forecasts as research with preserved decisions', { concurrency: false }, async () => {
  const date = '2026-09-07';
  const pass = { id: 'research-feed', date, sport: 'CFB', pick: 'Provider forecast', decision: 'PASS', units: 2 };
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, models: {
      cfb: { ok: true, shadow_mode: true, picks: [
        { id: 'research-cfb', sport: 'CFB', pick: 'Shadow forecast', decision: 'BET', units: 3, result: 'win', odds: -110, price_verified: true },
      ] },
      scores24_cfb: { ok: true, picks: [pass, pass, { ...pass, id: 'wrong-date', date: '2026-09-06' }] },
      sportytrader_cfb: { ok: false, picks: [{ ...pass, id: 'failed-feed' }] },
      forebet_mlb: { date: '2026-09-05', ok: true, picks: [
        { sport: 'MLB', pick: 'Stale carried forecast', decision: 'PASS' },
      ] },
      covers_cfb: { ok: true, picks: [{ ...pass, id: 'retired' }] },
      sportytrader_nba_summer: { ok: true, picks: [{ ...pass, id: 'archived', sport: 'NBA SUMMER' }] },
      nfl: { ok: true, picks: [{ id: 'tracked-nfl', sport: 'NFL', pick: 'Tracked model', decision: 'BET' }] },
    }, external_feeds: {
      scores24_cfb: { ok: true, picks: [pass] },
      tennistonic_tennis: { date, ok: true, picks: [{ id: 'research-tennis', sport: 'TENNIS', pick: 'Tennis forecast', decision: 'PASS' }] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  const research = getResearchPicks(date);
  assert.deepEqual(research.map(pick => pick.id).sort(), ['failed-feed', 'research-cfb', 'research-feed', 'research-tennis']);
  assert.ok(research.every(pick => pick.research === true));
  const shadow = research.find(pick => pick.id === 'research-cfb');
  assert.equal(shadow?.decision, 'BET');
  assert.equal(shadow?.units, 3);
  assert.ok((shadow?.pl || 0) > 0);
  assert.ok(research.filter(pick => pick.id !== 'research-cfb').every(pick => pick.decision === 'PASS' && pick.units === 0 && pick.pl === 0));
  assert.deepEqual(getTeamPicks().filter(pick => pick.date === date).map(pick => pick.id), ['tracked-nfl']);
  assert.equal(getSourceStatuses(date).find(source => source.key === 'cfb')?.researchCount, 1);
  assert.equal(getSourceStatuses(date).find(source => source.key === 'scores24_cfb')?.researchCount, 1);

  setHideTennisPicks(true);
  assert.equal(getResearchPicks(date).length, 3);
  setHideScrapedPicks(true);
  assert.deepEqual(getResearchPicks(date).map(pick => pick.id), ['research-cfb']);
  assert.equal(getSourceStatuses(date).find(source => source.key === 'scores24_cfb')?.researchCount, 1);
});

test('a grade from the browser shows on outside-site tips right away', { concurrency: false }, async () => {
  const date = '2026-09-08';
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, external_feeds: {
      scores24_nba: { ok: true, picks: [{ id: 'tip-graded-live', date, sport: 'NBA', pick: 'Chicago Bulls Handicap (+9,5)', decision: 'PASS' }] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  assert.equal(getResearchPicks(date)[0]?.result, 'pending');
  setLocalResult('tip-graded-live', 'win');
  assert.equal(getResearchPicks(date)[0]?.result, 'win');
});

test('keeps scraped BET/LEAN out of tracked picks and restores source_decision for research', { concurrency: false }, async () => {
  const date = '2026-09-17';
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, models: {
      mlb_new: { ok: true, picks: [
        { id: 'mlb-tracked', sport: 'MLB', market: 'h2h', pick: 'Yankees ML', decision: 'BET', units: 1, result: 'loss', odds: -110, price_verified: true },
      ] },
      scores24_mlb: { ok: false, picks: [
        { id: 'scores-bet', sport: 'MLB', pick: 'Brewers ML', decision: 'BET', units: 1, result: 'win', odds: -143 },
        { id: 'scores-lean', sport: 'MLB', pick: 'Cubs ML', decision: 'LEAN', units: 1, result: 'loss', odds: -120 },
      ] },
      forebet_mlb: { ok: true, picks: [
        { id: 'forebet-demoted', sport: 'MLB', pick: 'Dodgers ML', decision: 'PASS', units: 0, source_decision: 'BET', source_units: 1, scraped_tip_demoted: true, result: 'loss', odds: -105 },
      ] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  assert.deepEqual(getTeamPicks().filter(pick => pick.date === date).map(pick => pick.id), ['mlb-tracked']);
  const research = getResearchPicks(date);
  assert.deepEqual(research.map(pick => pick.id).sort(), ['forebet-demoted', 'scores-bet', 'scores-lean']);
  assert.equal(research.find(pick => pick.id === 'scores-bet')?.decision, 'BET');
  assert.equal(research.find(pick => pick.id === 'scores-lean')?.decision, 'LEAN');
  assert.equal(research.find(pick => pick.id === 'forebet-demoted')?.decision, 'BET');
  assert.ok(research.every(pick => pick.research === true && pick.units === 0 && pick.pl === 0));
  // Graded W–L must reflect real results — not invent an all-win research card.
  const decided = research.filter(pick => pick.result === 'win' || pick.result === 'loss');
  assert.equal(decided.filter(pick => pick.result === 'win').length, 1);
  assert.equal(decided.filter(pick => pick.result === 'loss').length, 2);
  assert.equal(getSourceStatuses(date).find(source => source.key === 'scores24_mlb')?.pickCount, 0);
  assert.equal(getSourceStatuses(date).find(source => source.key === 'scores24_mlb')?.researchCount, 2);
});

test('posts in-house model PASS on the team board and keeps scraped PASS as research', { concurrency: false }, async () => {
  const date = '2026-09-13';
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, models: {
      nfl: { ok: true, shadow_mode: false, picks: [
        { id: 'nfl-pass', sport: 'NFL', pick: 'Seahawks ML (Patriots @ Seahawks)', decision: 'PASS', units: 0, probability: 0.61, matchup: 'Patriots @ Seahawks' },
        { id: 'nfl-bet', sport: 'NFL', pick: 'Seahawks -3 (Patriots @ Seahawks)', decision: 'BET', units: 0.5, matchup: 'Patriots @ Seahawks' },
        { id: 'nfl-low-pass', sport: 'NFL', pick: 'Patriots ML', decision: 'PASS', units: 0, probability: 0.24 },
      ] },
      cfb: { ok: true, shadow_mode: false, picks: [
        { id: 'cfb-pass', sport: 'CFB', pick: 'Home State ML', decision: 'PASS', units: 0, probability: 0.74 },
        { id: 'cfb-low-pass', sport: 'CFB', pick: 'Away Dog ML +500', decision: 'PASS', units: 0, probability: 0.247 },
        { id: 'cfb-lean', sport: 'CFB', pick: 'Home State -3.5', decision: 'LEAN', units: 0.25 },
      ] },
      scores24_nfl: { ok: true, picks: [
        { id: 'scraped-nfl-pass', sport: 'NFL', pick: 'Chiefs -3.5', decision: 'PASS', units: 0 },
      ] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  const team = getTeamPicks().filter(pick => pick.date === date).map(pick => pick.id).sort();
  assert.deepEqual(team, ['cfb-lean', 'cfb-pass', 'nfl-bet', 'nfl-pass']);
  assert.ok(!team.includes('cfb-low-pass') && !team.includes('nfl-low-pass'));
  assert.deepEqual(getResearchPicks(date).map(pick => pick.id), ['scraped-nfl-pass']);
  assert.ok(getResearchPicks(date).every(pick => pick.research === true && pick.decision === 'PASS' && pick.units === 0));
  const statuses = new Map(getSourceStatuses(date).map(status => [status.key, status]));
  assert.equal(statuses.get('nfl')?.pickCount, 2);
  assert.equal(statuses.get('cfb')?.pickCount, 2);
  assert.equal(statuses.get('cfb')?.researchCount, 0);
  assert.equal(statuses.get('scores24_nfl')?.researchCount, 1);
  assert.equal(statuses.get('scores24_nfl')?.pickCount, 0);
});

test('hides the live ASU +500 PASS immediately and posts A&M ML plus A&M -14.5 spread', { concurrency: false }, async () => {
  const date = '2026-09-12';
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, models: {
      cfb: { ok: true, shadow_mode: false, picks: [
        {
          id: 'asu-ml',
          sport: 'CFB',
          market: 'h2h',
          pick: 'Arizona State Sun Devils ML (Arizona State Sun Devils @ Texas A&M Aggies)',
          decision: 'PASS',
          units: 0,
          probability: 0.247126,
          calibrated_probability: 0.247126,
          model_home_win_probability: 0.752874,
          matchup: 'Arizona State Sun Devils @ Texas A&M Aggies',
        },
        {
          id: 'tamu-spread',
          sport: 'CFB',
          market: 'spread',
          pick: 'Texas A&M Aggies -14.5 (Arizona State Sun Devils @ Texas A&M Aggies)',
          decision: 'PASS',
          units: 0,
          probability: 0.401103,
          calibrated_probability: 0.401103,
          raw_probability: 0.401103,
        },
        {
          id: 'tamu-ml-after-refresh',
          sport: 'CFB',
          market: 'h2h',
          pick: 'Texas A&M Aggies ML (Arizona State Sun Devils @ Texas A&M Aggies)',
          decision: 'PASS',
          units: 0,
          probability: 0.752874,
          matchup: 'Arizona State Sun Devils @ Texas A&M Aggies',
        },
        {
          id: 'cfb-lean-ok',
          sport: 'CFB',
          pick: 'Some Team -3.5',
          decision: 'LEAN',
          units: 0.25,
          probability: 0.53,
        },
      ] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  const team = getTeamPicks().filter(pick => pick.date === date).map(pick => pick.id).sort();
  assert.deepEqual(team, ['cfb-lean-ok', 'tamu-ml-after-refresh', 'tamu-spread']);
  assert.ok(!team.includes('asu-ml'));
  assert.deepEqual(getResearchPicks(date), []);
});

test('source health distinguishes blocked, stale, missing, no-games, and unqualified results', { concurrency: false }, async () => {
  const date = '2026-09-08';
  const forecast = { id: 'health-research', sport: 'MLB', pick: 'Research only', decision: 'PASS' };
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, updatedAt: '2026-09-08T12:00:00Z', models: {
      nfl: { ok: true, picks: [], note: 'NFL active slate: 0 game(s), 0 row(s).' },
      mlb_new: { ok: false, error: '502 upstream URL https://private.example/key', picks: [] },
      mlb_first_five: { ok: true, games: [{ matchup: 'Away @ Home' }], picks: [{ ...forecast, decision: 'PASS' }] },
      sportytrader_wnba: { ok: true, picks: [], meta: { zeroSlateSports: ['wnba'] } },
      sportytrader_mlb: { ok: true, picks: [], errors: ['cfb: blocked upstream'], meta: { sportErrors: { cfb: 'blocked upstream' } } },
      sportytrader_cfb: { ok: true, picks: [], errors: ['cfb: blocked upstream'], meta: { sportErrors: { cfb: 'blocked upstream' } } },
      scores24_mlb: { ok: true, picks: [forecast, forecast, { ...forecast, id: 'stale-row', date: '2026-09-07' }], meta: { officialMatchups: 2, missingMatchups: ['Away @ Home'] } },
      tennistonic_tennis: { ok: true, picks: [], meta: { officialMatchups: 4, expectedMatchups: 0, blockedUrls: 4 } },
      covers_mlb: { ok: true, picks: [] },
      nba: { ok: true, picks: [] },
    }, external_feeds: {
      forebet_mlb: { date: '2026-09-07', updatedAt: '2026-09-07T12:00:00Z', ok: true, picks: [forecast] },
      scores24_fifa_world_cup: { date, ok: true, picks: [] },
    }, external_feed_errors: ['forebet_mlb: Cloudflare blocked https://private.example/token'] }],
  ]));
  await loadAllData({ includeHistory: false });
  const statuses = getSourceStatuses(date);
  const byKey = new Map(statuses.map(status => [status.key, status]));
  assert.equal(byKey.get('cfb')?.state, 'missing');
  assert.ok(byKey.get('cfb')?.filterLabels.includes('CFB ML'));
  assert.ok(byKey.get('mlb_new')?.filterLabels.includes('MLB Total'));
  assert.equal(byKey.get('nfl')?.detail, 'No games scheduled for this date.');
  assert.equal(byKey.get('sportytrader_wnba')?.detail, 'No games scheduled for this date.');
  assert.equal(byKey.get('sportytrader_mlb')?.state, 'empty');
  assert.equal(byKey.get('sportytrader_cfb')?.state, 'error');
  assert.equal(byKey.get('mlb_first_five')?.detail, '1 tracked pick published.');
  assert.equal(byKey.get('mlb_first_five')?.pickCount, 1);
  assert.equal(byKey.get('mlb_new')?.state, 'error');
  assert.equal(byKey.get('tennistonic_tennis')?.state, 'error');
  assert.match(byKey.get('tennistonic_tennis')?.detail || '', /blocked/);
  assert.equal(byKey.get('scores24_mlb')?.state, 'error');
  assert.equal(byKey.get('scores24_mlb')?.researchCount, 1);
  assert.match(byKey.get('scores24_mlb')?.detail || '', /1 scheduled matchup/);
  assert.equal(byKey.get('forebet_mlb')?.state, 'stale');
  assert.equal(byKey.get('forebet_mlb')?.date, '2026-09-07');
  assert.equal(byKey.get('forebet_mlb')?.updatedAt, '2026-09-07T12:00:00Z');
  assert.equal(byKey.get('forebet_mlb')?.researchCount, 0);
  assert.match(byKey.get('forebet_mlb')?.detail || '', /failed/);
  assert.ok(statuses.every(status => !/https?:|private|502/.test(status.detail)));
  assert.ok(!byKey.has('covers_mlb') && !byKey.has('scores24_fifa_world_cup'));
  assert.ok(byKey.has('nba'));
});

test('failed refresh preserves same-day forecasts and reports failure honestly', { concurrency: false }, async () => {
  const date = '2026-09-09';
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, models: {
      cfb: { date, ok: true, shadow_mode: true, picks: [], note: 'No fully priced FBS games on the CFB slate.' },
      nfl: { date, ok: false, preserved_after_refresh_error: true, error: 'Upstream failed', picks: [
        { id: 'preserved-model', date, sport: 'NFL', pick: 'Earlier model pick', decision: 'BET' },
        { id: 'wrong-day-model', date: '2026-09-08', sport: 'NFL', pick: 'Prior-day pick', decision: 'BET' },
      ] },
      scores24_cfb: { date, ok: true, refreshStatus: 'error', lastAttemptDate: date,
        lastAttemptAt: '2026-09-09T15:00:00Z', lastError: 'Cloudflare blocked https://example.test',
        updatedAt: '2026-09-09T12:00:00Z', picks: [
          { id: 'preserved-research', sport: 'CFB', pick: 'Earlier forecast', decision: 'PASS' },
        ] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  const byKey = new Map(getSourceStatuses(date).map(status => [status.key, status]));
  assert.equal(byKey.get('cfb')?.state, 'empty');
  assert.equal(byKey.get('cfb')?.detail, 'No fully priced games; no qualified picks.');
  assert.equal(byKey.get('scores24_cfb')?.state, 'error');
  assert.equal(byKey.get('scores24_cfb')?.researchCount, 1);
  assert.equal(byKey.get('scores24_cfb')?.updatedAt, '2026-09-09T12:00:00Z');
  assert.equal(byKey.get('nfl')?.state, 'error');
  assert.equal(byKey.get('nfl')?.pickCount, 1);
  assert.deepEqual(getTeamPicks().filter(pick => pick.date === date).map(pick => pick.id), ['preserved-model']);
  assert.deepEqual(getResearchPicks(date).map(pick => pick.id), ['preserved-research']);
});

test('a delayed history request cannot overwrite a newer latest refresh', { concurrency: false, timeout: 5000 }, async () => {
  const firstDate = '2026-09-10';
  const nextDate = '2026-09-11';
  let latest: CachePayload = { date: firstDate, models: {} };
  let manifestReads = 0;
  let historyStarted!: () => void;
  let releaseHistory!: (payload: CachePayload) => void;
  const started = new Promise<void>(resolve => { historyStarted = resolve; });
  const delayedHistory = new Promise<CachePayload>(resolve => { releaseHistory = resolve; });
  globalThis.fetch = async (input: RequestInfo | URL): Promise<Response> => {
    const path = String(input);
    let payload: CachePayload;
    if (path === './data/model_cache/latest.json') payload = latest;
    else if (path === './data/model_cache/index.json') {
      manifestReads += 1;
      payload = { files: manifestReads === 1 ? [`${firstDate}.json`] : [`${firstDate}.json`, `${nextDate}.json`] };
    } else if (path === `./data/model_cache/${nextDate}.json`) {
      historyStarted();
      payload = await delayedHistory;
    } else return new Response(null, { status: 404 });
    return new Response(JSON.stringify(payload), { status: 200 });
  };
  let historyFinished!: () => void;
  const finished = new Promise<void>(resolve => { historyFinished = resolve; });
  await loadAllData({ onHistory: historyFinished });
  await started;
  latest = { date: nextDate, models: { nfl: { ok: true, picks: [
    { id: 'history-race', sport: 'NFL', pick: 'Fresh latest', decision: 'BET' },
  ] } } };
  await loadAllData({ includeHistory: false });
  releaseHistory({ date: nextDate, models: { nfl: { ok: true, picks: [
    { id: 'history-race', sport: 'NFL', pick: 'Old history response', decision: 'BET' },
  ] } } });
  await finished;
  assert.deepEqual(getTeamPicks().filter(pick => pick.date === nextDate).map(pick => pick.pick), ['Fresh latest']);
});

test('CFB health distinguishes an empty official slate from excluded or incomplete games', { concurrency: false }, async () => {
  const date = '2026-09-12';
  const responses = new Map<string, CachePayload>();
  installFetch(responses);
  const publishCoverage = async (coverage: Record<string, number>) => {
    responses.set('./data/model_cache/latest.json', { date, models: {
      cfb: { date, ok: true, shadow_mode: true, picks: [], games: [], coverage },
    } });
    await loadAllData({ includeHistory: false });
    return getSourceStatuses(date).find(status => status.key === 'cfb');
  };
  assert.equal((await publishCoverage({ official_games: 0, pregame_games: 0 }))?.detail, 'No games scheduled for this date.');
  const excluded = await publishCoverage({ official_games: 3, pregame_games: 1, forecast_games: 0, started_games: 2, excluded_non_fbs_games: 1 });
  assert.equal(excluded?.state, 'empty');
  assert.match(excluded?.detail || '', /No eligible pregame.*started games and unsupported opponents/);
  const incomplete = await publishCoverage({ official_games: 1, pregame_games: 0, incomplete_games: 1 });
  assert.match(incomplete?.detail || '', /slate details are incomplete/);
});

test('all active football scraper sources publish research rows with league labels', { concurrency: false }, async () => {
  const date = '2026-09-10';
  const models = Object.fromEntries(['sportytrader', 'sportsgambler', 'scores24', 'forebet'].flatMap(provider =>
    ['cfb', 'nfl'].map(sport => [`${provider}_${sport}`, { ok: true, date, picks: [
      { id: `${provider}_${sport}`, sport: sport.toUpperCase(), pick: 'Home ML', decision: 'PASS', units: 0 },
    ] }]),
  ));
  installFetch(new Map([['./data/model_cache/latest.json', { date, models }]]));
  await loadAllData({ includeHistory: false });
  assert.equal(getTeamPicks().filter(pick => pick.date === date).length, 0);
  assert.equal(getResearchPicks(date).length, 8);
  const statuses = new Map(getSourceStatuses(date).map(status => [status.key, status]));
  for (const key of Object.keys(models)) {
    assert.equal(statuses.get(key)?.researchCount, 1);
    assert.equal(statuses.get(key)?.pickCount, 0);
  }
  assert.equal(getResearchPicks(date).find(pick => pick.id === 'forebet_cfb')?.source, 'ForebetCFB');
  assert.equal(getResearchPicks(date).find(pick => pick.id === 'forebet_nfl')?.source, 'ForebetNFL');
});

test('failed refresh retains loaded picks while reporting download failure', { concurrency: false }, async () => {
  const { didLatestCacheLoad } = await import('../src/data.ts');
  setPickMode('team');
  installFetch(new Map([['./data/model_cache/latest.json', { date: '2026-09-13', models: {
    nfl: { ok: true, picks: [{ id: 'offline-retain', sport: 'NFL', pick: 'Home ML', decision: 'BET' }] },
  } }]]));
  await loadAllData({ includeHistory: false });
  assert.equal(didLatestCacheLoad(), true);
  installFetch(new Map());
  await loadAllData({ includeHistory: false });
  assert.equal(didLatestCacheLoad(), false);
  assert.ok(getTeamPicks().some(pick => pick.id === 'offline-retain'));
});

test('player source status distinguishes abstention, missing data, failure and stale slates', { concurrency: false }, async () => {
  const { getPlayerSourceStatuses } = await import('../src/data.ts');
  const date = '2026-09-14';
  const responses = new Map<string, CachePayload>();
  installFetch(responses);
  const publish = async (bucket: CachePayload) => {
    responses.set('./data/player_props_cache/latest.json', { date, models: { mlb_player_props: bucket } });
    await loadAllData({ includeHistory: false });
    return getPlayerSourceStatuses(date).find(source => source.key === 'mlb_player_props')!;
  };
  const abstained = await publish({ ok: true, games: 5, picks: [], abstained: true, candidate_count: 1445 });
  assert.equal(abstained.state, 'empty');
  assert.equal(abstained.held, true);
  assert.match(abstained.detail, /None posted\. No prop rule has made money/);
  assert.equal((await publish({ ok: true, games: 5, picks: [], abstained: true })).state, 'error');
  assert.equal((await publish({ ok: false, games: 5, picks: [] })).state, 'error');
  const idle = await publish({ ok: true, games: 0, picks: [] });
  assert.equal(idle.detail, 'No games scheduled for this date.');
  assert.equal(idle.held, undefined);
  assert.equal(getPlayerSourceStatuses('2026-09-15')[0].state, 'stale');
  assert.equal(getPlayerSourceStatuses(date).find(source => source.key === 'wnba_player_props')?.state, 'missing');
  assert.equal(getPlayerSourceStatuses(date).find(source => source.key === 'nfl_player_props')?.state, 'missing');
  assert.equal(getPlayerSourceStatuses(date).find(source => source.key === 'cfb_player_props')?.state, 'missing');
});

test('CFB baseline projections stay visible with PASS and explain unvalidated status', { concurrency: false }, async () => {
  const { getPlayerSourceStatuses, getAllPicks } = await import('../src/data.ts');
  const date = '2026-09-14';
  const responses = new Map<string, CachePayload>();
  installFetch(responses);
  responses.set('./data/player_props_cache/latest.json', { date, models: { cfb_player_props: {
    ok: true, games: 1, football_baseline: true, picks: [{
      id: 'cfb-baseline', sport: 'CFB', date, scope: 'player', decision: 'PASS', units: 0,
      baseline_only: true, probability_calibrated: false, ml_model_active: false,
      pick: 'Marcel Reed Under 235.5 Passing Yards', projection: 234,
    }],
  } } });
  await loadAllData({ includeHistory: false });
  const status = getPlayerSourceStatuses(date).find(source => source.key === 'cfb_player_props')!;
  assert.equal(status.state, 'ready');
  assert.equal(status.pickCount, 1);
  assert.match(status.detail, /PASS.*unvalidated/);
  setPickMode('player');
  assert.ok(getAllPicks().some(pick => pick.id === 'cfb-baseline' && pick.units === 0));
  setPickMode('team');
});

test('NBA research candidates publish on the player board as PASS at 0u', { concurrency: false }, async () => {
  const { getPlayerSourceStatuses, getAllPicks } = await import('../src/data.ts');
  const date = '2026-10-21';
  const responses = new Map<string, CachePayload>();
  installFetch(responses);
  const researchRow = {
    id: 'ppr_nba_research', research_only: true, decision: 'PASS', units: 0,
    sport: 'NBA', date, game_id: 'g1', matchup: 'Hawks @ Magic',
    player_name: 'Jalen Johnson', team: 'Hawks', stat_key: 'points', stat_label: 'Points',
    selection: 'Over', line: 24.5, pick: 'Jalen Johnson Over 24.5 Points', odds: 181,
    market_priced: true, result: 'pending', research_probability: 0.61,
    research_baseline_probability: 0.52, research_baseline_kind: 'no_vig', research_edge: 0.09,
    variants_supporting: ['season', 'hot_l10'], consensus_qualified: false,
    consensus_rejection_reason: 'no NBA consensus model configured', season_type: 'regular',
  };
  const trackedTwin = {
    ...researchRow, id: 'ppr_tracked_twin', player_name: 'Trae Young',
    pick: 'Trae Young Over 24.5 Points',
  };
  const qualified = {
    ...researchRow, id: 'ppr_qualified', player_name: 'Paolo Banchero',
    pick: 'Paolo Banchero Over 24.5 Points', consensus_qualified: true,
  };
  responses.set('./data/player_props_cache/latest.json', { date, models: { nba_player_props: {
    ok: true, games: 11, abstained: true, candidate_count: 600,
    picks: [{
      id: 'nba-tracked', sport: 'NBA', date, game_id: 'g1', matchup: 'Hawks @ Magic',
      player_name: 'Trae Young', stat_key: 'points', selection: 'Over', line: 24.5,
      pick: 'Trae Young Over 24.5 Points', decision: 'PASS', units: 0, odds: -110, result: 'pending',
    }],
    research_candidates: [researchRow, trackedTwin, qualified],
    research_candidate_count: 590,
  } } });
  await loadAllData({ includeHistory: false });
  setPickMode('player');
  const player = getAllPicks();
  const research = player.find(pick => pick.id === 'ppr_nba_research');
  assert.ok(research, 'research candidate is visible on the player board');
  assert.equal(research.research, true);
  assert.equal(research.decision, 'PASS');
  assert.equal(research.units, 0);
  assert.equal(research.probability, 0.61);
  assert.ok(!player.some(pick => pick.id === 'ppr_tracked_twin'), 'tracked market is not duplicated as research');
  assert.ok(!player.some(pick => pick.id === 'ppr_qualified'), 'consensus-qualified markets publish as tracked picks only');
  const status = getPlayerSourceStatuses(date).find(source => source.key === 'nba_player_props')!;
  assert.equal(status.researchCount, 1);
  setPickMode('team');
  assert.ok(!getAllPicks().some(pick => pick.id === 'ppr_nba_research'), 'research props stay out of team mode');
});

test('CFB ESPN scoreboard odds verify, assumed model prices do not', () => {
  assert.equal(normalizedPriceProvenance({
    market_priced: true,
    pricing_type: 'market',
    odds_source: 'espn_scoreboard:DraftKings',
    market_odds_provider: 'espn_scoreboard:DraftKings',
  }, -110).verified, true);
  assert.equal(normalizedPriceProvenance({
    market_priced: true,
    pricing_type: 'market',
    odds_source: 'nflverse_market_lines',
  }, -170).verified, true);
  assert.equal(normalizedPriceProvenance({
    market_priced: true,
    pricing_type: 'assumed',
    odds_source: 'model_price',
  }, -110).verified, false);
});

test('ESPN scoreboard and nflverse market prices count as verified CFB/NFL units', { concurrency: false }, async () => {
  const date = '2026-09-12';
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, models: {
      cfb: { ok: true, shadow_mode: false, picks: [
        {
          id: 'cfb-priced-win',
          sport: 'CFB',
          market: 'h2h',
          pick: 'Minnesota Golden Gophers ML',
          decision: 'BET',
          result: 'win',
          units: 0.5,
          odds: -110,
          market_priced: true,
          pricing_type: 'market',
          odds_source: 'espn_scoreboard:DraftKings',
          market_odds_provider: 'espn_scoreboard:DraftKings',
        },
        {
          id: 'cfb-priced-pass',
          sport: 'CFB',
          market: 'totals',
          pick: 'Under 54.5',
          decision: 'PASS',
          result: 'loss',
          units: 0,
          odds: -108,
          probability: 0.61,
          market_priced: true,
          pricing_type: 'market',
          odds_source: 'espn_scoreboard:DraftKings',
        },
      ] },
      nfl: { ok: true, shadow_mode: false, picks: [
        {
          id: 'nfl-priced-lean',
          sport: 'NFL',
          market: 'h2h',
          pick: 'Seahawks ML',
          decision: 'LEAN',
          result: 'win',
          units: 0.25,
          odds: -170,
          market_priced: true,
          pricing_type: 'market',
          odds_source: 'nflverse_market_lines',
          market_odds_provider: 'espn_scoreboard:Draft Kings',
        },
      ] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  const team = getTeamPicks().filter(row => row.date === date);
  const byId = new Map(team.map(row => [row.id, row]));
  assert.equal(byId.get('cfb-priced-win')?.source, 'CFB ML');
  assert.equal(byId.get('cfb-priced-win')?.price_verified, true);
  assert.equal(byId.get('cfb-priced-win')?.pl, 0.45);
  assert.equal(byId.get('cfb-priced-pass')?.source, 'CFB Total');
  assert.equal(byId.get('cfb-priced-pass')?.price_verified, true);
  assert.equal(byId.get('cfb-priced-pass')?.pl || 0, 0);
  assert.equal(byId.get('nfl-priced-lean')?.source, 'NFL ML');
  assert.equal(byId.get('nfl-priced-lean')?.price_verified, true);
  assert.equal(byId.get('nfl-priced-lean')?.pl, 0.15);
});


test('fresh tennis cache still exposes stale feature inputs', { concurrency: false }, async () => {
  const date = '2026-09-21';
  installFetch(new Map([['./data/model_cache/latest.json', { date, models: { tennis: {
    ok: true, picks: [], meta: { ratingsThrough: '2026-09-20', archiveThrough: '2026-07-20', unknownPlayers: 24 },
  } } }]]));
  await loadAllData({ includeHistory: false });
  const status = getSourceStatuses(date).find(source => source.key === 'tennis')!;
  assert.equal(status.state, 'error');
  assert.match(status.detail, /24 unrated players/);
  assert.match(status.detail, /archive is stale/);
});

test('NHL player props leave the team board and appear in player mode', { concurrency: false }, async () => {
  const date = '2026-10-03';
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, models: {
      nhl: { ok: true, picks: [
        {
          id: 'nhl-total',
          sport: 'NHL',
          market: 'totals',
          pick: 'Over 5.5 (Chicago Blackhawks @ Buffalo Sabres)',
          decision: 'PASS',
          units: 0,
        },
        {
          id: 'nhl-prop',
          sport: 'NHL',
          market: 'player_props',
          market_type: 'player_props',
          player: 'Shayne Gostisbehere',
          player_name: 'Shayne Gostisbehere',
          stat_label: 'Shayne Gostisbehere Points O/U',
          pick: 'Shayne Gostisbehere Shayne Gostisbehere Points O/U over 0.5 (Chicago Blackhawks @ Buffalo Sabres)',
          decision: 'PASS',
          units: 0,
        },
      ] },
      nfl: { ok: true, picks: [{ id: 'nfl-ml', sport: 'NFL', market: 'h2h', pick: 'Seahawks ML', decision: 'BET' }] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  setPickMode('team');
  const team = getAllPicks().filter(pick => pick.date === date);
  assert.deepEqual(team.map(pick => pick.id).sort(), ['nfl-ml', 'nhl-total']);
  assert.equal(team.find(pick => pick.id === 'nhl-total')?.source, 'NHL Total');
  setPickMode('player');
  const player = getAllPicks().filter(pick => pick.date === date);
  assert.deepEqual(player.map(pick => pick.id), ['nhl-prop']);
  assert.equal(player[0]?.source, 'NHL Player Prop');
  assert.equal(player[0]?.sport, 'NHL');
  setPickMode('team');
});

test('NBA regular-season picks appear on the main board while summer and FIFA stay archived', { concurrency: false }, async () => {
  const date = '2026-10-03';
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, models: {
      nba: { ok: true, picks: [{ id: 'nba-ml', sport: 'NBA', market: 'h2h', pick: 'Celtics ML', decision: 'BET' }] },
      nfl: { ok: true, picks: [{ id: 'nfl-ml', sport: 'NFL', market: 'h2h', pick: 'Seahawks ML', decision: 'BET' }] },
      nba_summer: { ok: true, picks: [{ id: 'summer-ml', sport: 'NBA SUMMER', pick: 'Summer ML', decision: 'BET' }] },
      fifa_world_cup: { ok: true, picks: [{ id: 'fifa-ml', sport: 'FIFA WC', pick: 'USA ML', decision: 'BET' }] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  setPickMode('team');
  const team = getAllPicks().filter(pick => pick.date === date);
  assert.deepEqual(team.map(pick => pick.id).sort(), ['nba-ml', 'nfl-ml']);
  assert.ok(getSourceStatuses(date).some(source => source.key === 'nba' && source.sport === 'NBA'));
  assert.equal(getSourceStatuses(date).find(source => source.key === 'nba_summer'), undefined);
  setPickMode('team');
});

test('Simulator research keeps voids and pushes out of the win-loss record', () => {
  const pick = { category: 'prop', result: null } as SimulatorPick;
  assert.equal(simulatorSport(pick), 'NBA');
  assert.equal(simulatorSport({ ...pick, category: 'nfl_spread' }), 'NFL');
  assert.equal(simulatorSport({ ...pick, category: 'nhl_spread' }), 'NHL');
  assert.equal(simulatorSport({ ...pick, category: 'nhl_prop' }), 'NHL');
  assert.equal(simulatorSport({ ...pick, category: 'cbb_spread' }), 'CBB');
  assert.equal(simulatorRecord([
    pick,
    { ...pick, result: { outcome: 'win', units: 0.9091 } },
    { ...pick, result: { outcome: 'push', units: 0 } },
    { ...pick, result: { outcome: 'void', units: 0, reason: 'dnp' } },
  ]), '1–0–1, +0.91u, 1 void, 1 open');
});

test('a Simulator grade carries the record of the picks that had it before their games', () => {
  const edge = { category: 'spread', grade: 'EDGE', source_origin: 'pregame', result: { outcome: 'loss', units: -1 } } as SimulatorPick;
  const picks: SimulatorPick[] = [
    edge,
    { ...edge, result: { outcome: 'win', units: 0.9091 } },
    { ...edge, result: null },
    { ...edge, source_origin: 'retrospective', result: { outcome: 'win', units: 0.9091 } },
    { ...edge, grade: 'THIN', result: { outcome: 'win', units: 0.9091 } },
  ];
  assert.equal(simulatorGradeNote('EDGE', picks), 'Simulator’s grade: untested edge. Picks with that grade are 1–1, -0.09u.');
  assert.equal(simulatorGradeNote('BET', picks), 'Simulator’s grade: bet.');
});

test('a feed copied into models keeps the grade written to external_feeds', { concurrency: false }, async () => {
  const date = '2026-11-20';
  const stamp = '2026-11-21T00:15:11Z';
  const tip = {
    date, sport: 'NBA', source: 'Scores24NBA', matchup: 'Charlotte Hornets @ Atlanta Hawks',
    pick: 'Atlanta Hawks Total Over (112,5)', decision: 'PASS', source_decision: 'BET', scraped_tip_demoted: true, odds: -116,
  };
  const other = { ...tip, pick: 'Total Under (236,5)', matchup: 'Indiana Pacers @ Cleveland Cavaliers' };
  installFetch(new Map([
    ['./data/model_cache/latest.json', { date, models: {
      scores24_nba: { ok: true, updatedAt: stamp, picks: [tip, other] },
    }, external_feeds: {
      scores24_nba: { ok: true, updatedAt: stamp, picks: [{ ...tip, result: 'loss' }, other] },
    } }],
  ]));
  await loadAllData({ includeHistory: false });
  const research = getResearchPicks(date);
  assert.equal(research.length, 2);
  assert.equal(research.find(pick => pick.pick.startsWith('Atlanta'))?.result, 'loss');
  assert.equal(research.find(pick => pick.pick.startsWith('Total Under'))?.result, 'pending');
});
