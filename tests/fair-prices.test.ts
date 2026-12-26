import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
  ALT_TEST, altsNow, altTitle, betValue, chanceText, chargeByChance, fairForPick, fairOdds, fairSides, goodNow, nightlyDays, nightlyRecord, priceWord, recordRows, searchFair,
  SPREAD_TEST, spreadTitle, upcoming, valueText, type AltLine, type FairGame,
} from '../src/fair-prices.ts';
import { checkAnswer, nightlySections, refreshFairPrices } from '../src/fair-page.ts';

const game: FairGame = {
  id: 'NBA-26DEC25OKCMIN', sport: 'NBA', start: '2026-12-26T01:00:00Z',
  away: { code: 'OKC', name: 'Thunder' }, home: { code: 'MIN', name: 'Timberwolves' },
  lines: [
    { kind: 'winner', fair: 0.615, gap: 0.005, dk: [-178, 149] },
    { kind: 'spread', line: -4.5, fair: 0.5, gap: 0.01, dk: [-110, -110] },
    { kind: 'total', line: 226.5, fair: 0.48, gap: 0.01 },
  ],
  players: [
    { name: 'Shai Gilgeous-Alexander', team: 'OKC', espn: '4278073', lines: [
      { stat: 'points', line: 24.5, fair: 0.81, gap: 0.005, dk: [-489, null] },
      { stat: 'points', line: 31.5, fair: 0.52, gap: 0.01, dk: [105, -135] },
    ] },
  ],
};

test('a price costs what the chance says it does', () => {
  assert.equal(Math.round(betValue(0.5, -110) * 1000) / 1000, -0.045);
  assert.equal(Math.round(betValue(0.5, 110) * 1000) / 1000, 0.05);
  assert.equal(fairOdds(0.5), 100);
  assert.equal(fairOdds(0.6), -150);
  assert.equal(fairOdds(0.4), 150);
  assert.equal(priceWord(0.02), 'good');
  assert.equal(priceWord(-0.005), 'fair');
  assert.equal(priceWord(-0.03), 'skip');
  assert.equal(valueText(-0.024), 'Costs $2.40 per $100');
  assert.equal(valueText(-0.05), 'Costs $5 per $100');
  assert.equal(valueText(0.031), 'Pays $3.10 more per $100 than it should');
});

test('each side is named the way a book lists it', () => {
  const titles = fairSides([game]).map(side => side.title);
  assert.deepEqual(titles.slice(0, 6), ['Timberwolves to win', 'Thunder to win', 'Timberwolves -4.5', 'Thunder +4.5', 'Over 226.5 points', 'Under 226.5 points']);
  assert.ok(titles.includes('Shai Gilgeous-Alexander 25+ points'));
  assert.ok(titles.includes('Shai Gilgeous-Alexander under 24.5 points'));
});

test('two sides of a line always show percents that add to 100', () => {
  const [yes, no] = fairSides([{ ...game, lines: [{ kind: 'winner', fair: 0.945, gap: 0.01 }], players: [] }]);
  assert.equal(chanceText(yes), '95%');
  assert.equal(chanceText(no), '5%');
});

test('a good price beats fair even at the worse end of the exchange quote', () => {
  const good = goodNow(fairSides([game]));
  assert.deepEqual(good.map(side => side.title), ['Shai Gilgeous-Alexander 32+ points']);
  const wide = { ...game, players: [{ ...game.players[0], lines: [{ stat: 'points', line: 31.5, fair: 0.52, gap: 0.04, dk: [105, -135] as [number, number] }] }] };
  assert.equal(goodNow(fairSides([wide])).length, 0);
});

test('a price for another bet is never shown beside a line', () => {
  const [over] = fairSides([{ ...game, lines: [], players: [{ ...game.players[0], lines: [{ stat: 'steals', line: 1.5, fair: 0.38, gap: 0.01, dk: [-112, null] }] }] }]);
  assert.deepEqual(over.prices, []);
});

test('alternate lines stay in the price range, best priced first, one a player', () => {
  const line = (fair: number, odds: number, stat = 'points') => ({ stat, line: 19.5, fair, gap: 0.005, dk: [odds, null] as [number, null] });
  const players = [
    { name: 'Steep', team: 'OKC', lines: [line(0.8, -360)] },
    { name: 'Short', team: 'OKC', lines: [line(0.72, -240)] },
    { name: 'A', team: 'OKC', lines: [line(0.72, -300), line(0.74, -300, 'rebounds')] },
    { name: 'B', team: 'OKC', lines: [line(0.735, -300)] },
    { name: 'C', team: 'OKC', lines: [line(0.76, -290, 'steals')] },
  ];
  const now = altsNow([{ ...game, lines: [], players }]);
  assert.deepEqual(now.map(side => side.title), ['A 20+ rebounds', 'B 20+ points']);
  assert.equal(altsNow([{ ...game, sport: 'NFL', lines: [], players }]).length, 0);
});

test('the list of three takes at most two lines from a game and none that cost more than 5%', () => {
  const line = (fair: number, odds: number) => ({ stat: 'points', line: 19.5, fair, gap: 0.005, dk: [odds, null] as [number, null] });
  const night = (id: string, names: string[], fair: number) => ({ ...game, id, lines: [], players: names.map(name => ({ name, team: 'OKC', lines: [line(fair, -300)] })) });
  const games = [night('one', ['A', 'B', 'C'], 0.74), night('two', ['D'], 0.72), night('three', ['E'], 0.7)];
  assert.deepEqual(altsNow(games).map(side => side.player?.name), ['A', 'B', 'D']);
  // The longer list below it is for browsing, so it keeps every game's lines.
  assert.deepEqual(altsNow(games, 12).map(side => side.player?.name), ['A', 'B', 'C', 'D']);
});

test('the records on the page are the ones in the published test picks', () => {
  type Tested = { date: string; result: string; odds?: number; cost?: number; fair?: number; t?: string };
  const read = (name: string): Tested[] => JSON.parse(readFileSync(new URL(`../data/backtests/${name}`, import.meta.url), 'utf8')).rows;
  for (const test of [ALT_TEST, SPREAD_TEST]) {
    const rows = read(test.picks);
    assert.equal(rows.filter(row => row.result === 'win').length, test.wins);
    assert.equal(rows.filter(row => row.result === 'loss').length, test.losses);
    const needed = rows.reduce((sum, row) => sum + (row.cost ?? -row.odds! / (100 - row.odds!)), 0) / rows.length;
    assert.ok(Math.abs(needed - test.needed) < 0.001);
  }
  // The caps on the live list come from what the test picked.
  const alternates = read(ALT_TEST.picks);
  const games = new Map<string, number>();
  for (const row of alternates) {
    assert.ok(row.odds! >= -350 && row.odds! <= -250);
    assert.ok(row.fair! * (1 - 100 / row.odds!) - 1 >= -0.05);
    const id = row.t!.split('-')[1];
    games.set(id, (games.get(id) ?? 0) + 1);
  }
  assert.equal(Math.max(...games.values()), 2);
});

test('the nightly record counts hits, misses and what is still open', () => {
  const row = (date: string, result?: 'win' | 'loss' | 'void', units?: number): AltLine => ({
    date, posted: `${date}T23:00:00Z`, sport: 'NBA', event: 'x', start: `${date}T23:30:00Z`, game: 'A at B', player: 'Nikola Jokić', stat: 'points', line: 19.5,
    book: 'DraftKings', odds: -300, fair: 0.73, value: -0.02, result, units,
  });
  const rows = [row('2026-12-25', 'win', 0.3333), row('2026-12-25', 'loss', -1), row('2026-12-26'), row('2026-12-26', 'void', 0)];
  assert.deepEqual(nightlyRecord(rows), { wins: 1, losses: 1, open: 1, units: -0.7 });
  assert.deepEqual(nightlyDays(rows).map(day => [day.date, day.rows.length]), [['2026-12-26', 2], ['2026-12-25', 2]]);
  assert.equal(altTitle(rows[0]), 'Nikola Jokić 20+ points');
});

test('published picks find their own line, side and price', () => {
  const base = { sport: 'NBA', away: 'Oklahoma City Thunder', home: 'Minnesota Timberwolves' };
  const chance = (pick: object): number | undefined => {
    const side = fairForPick([game], { ...base, family: 'other', selection: '', ...pick });
    return side ? Math.round(side.chance * 1000) / 1000 : undefined;
  };
  assert.equal(chance({ family: 'moneyline', selection: 'Timberwolves ML' }), 0.615);
  assert.equal(chance({ family: 'moneyline', selection: 'Oklahoma City Thunder ML' }), 0.385);
  assert.equal(chance({ family: 'spread', selection: 'Minnesota Timberwolves -4.5' }), 0.5);
  assert.equal(chance({ family: 'spread', selection: 'Thunder (+4.5)' }), 0.5);
  assert.equal(chance({ family: 'spread', selection: 'Thunder +5.5' }), undefined, 'another number is another bet');
  assert.equal(chance({ family: 'total', selection: 'Under 226.5' }), 0.52);
  assert.equal(chance({ family: 'prop', selection: 'Shai Gilgeous Alexander Over 24.5 Points', player: 'Shai Gilgeous Alexander', stat: 'points' }), 0.81);
  assert.equal(chance({ family: 'team_total', selection: 'Thunder Over 110.5' }), undefined);
  assert.equal(fairForPick([game], { ...base, home: 'Denver Nuggets', family: 'moneyline', selection: 'Thunder ML' }), null);
});

test('search finds a player or a team and nothing else', () => {
  assert.equal(searchFair([game], 'shai').players.length, 1);
  assert.equal(searchFair([game], 'minnesota').games.length, 1);
  assert.equal(searchFair([game], 'hai').players.length, 0);
  assert.equal(searchFair([game], '').games.length, 0);
});

test('games drop off when they start', () => {
  const file = { captured_at: '2026-12-25T23:00:00Z', games: [game] };
  assert.equal(upcoming(file, Date.parse('2026-12-26T00:59:00Z')).length, 1);
  assert.equal(upcoming(file, Date.parse('2026-12-26T01:01:00Z')).length, 0);
  assert.equal(upcoming(null).length, 0);
});

test('the record adds sports together and hides thin bands', () => {
  const rows = recordRows({ groups: { 'NBA players': [[100, 55, 54], [0, 0, 0], [0, 0, 0], [40, 34, 35], [0, 0, 0]], 'NBA games': [[100, 53, 56], [0, 0, 0], [0, 0, 0], [5, 4, 4], [0, 0, 0]] } });
  assert.deepEqual(rows, [{ label: '50 to 60%', said: 0.54, happened: 0.55, count: 200 }]);
  assert.deepEqual(recordRows(null), []);
  assert.deepEqual(chargeByChance([]), []);
});

test('the price box answers in plain words', () => {
  assert.equal(checkAnswer(0.5, '-120'), 'Skip it with your own money. Costs $8.30 per $100. You’d need +100 or better. A $10 free bet that pays only the winnings is worth about $4.20 here.');
  assert.equal(checkAnswer(0.5, '+110'), 'Good price. Pays $5 more per $100 than it should. A $10 free bet that pays only the winnings is worth about $5.50 here.');
  assert.equal(checkAnswer(0.5, '+'), '');
  assert.equal(checkAnswer(0.5, '-50'), '');
});

test('the nightly lists show what is locked, what can still change, and how each one has done', async () => {
  const day = (offset: number): string => new Date(Date.now() + offset * 86_400_000).toLocaleDateString('en-CA', { timeZone: 'America/Chicago' });
  const later = new Date(Date.now() + 3_600_000).toISOString();
  const bet = { sport: 'NBA', game: 'Nuggets at Warriors', start: later, book: 'Kalshi', odds: -294, fair: 0.725 };
  const spread = { ...bet, limit: -300, sure: 0.61 };
  const files: Record<string, unknown> = {
    'latest.json': { captured_at: new Date().toISOString(), games: [game], spreads: [{ ...spread, event: 'B', team: 'Lakers', line: 9.5, limit: -310 }] },
    'record.json': {}, 'good.json': [],
    'alts.json': [{ ...bet, event: 'A', date: day(0), player: 'Nikola Jokić', stat: 'points', line: 19.5, value: -0.02 }],
    'spreads.json': [
      { ...spread, event: 'A', date: day(0), team: 'Warriors', line: 12.5 },
      { ...spread, event: 'C', date: day(-1), team: 'Bulls', line: 8.5, result: 'win', units: 0.34 },
      { ...spread, event: 'D', date: day(-1), team: 'Heat', line: 10.5, result: 'loss', units: -1 },
    ],
    'free.json': [{ ...bet, event: 'A', date: day(0), title: 'Jamal Murray 30+ points', player: 'Jamal Murray', book: 'DraftKings', odds: 370, fair: 0.2 }],
  };
  const real = globalThis.fetch;
  globalThis.fetch = (async (url: string) => {
    const body = files[String(url).split('/').at(-1) ?? ''];
    return { ok: body !== undefined, json: async () => body };
  }) as unknown as typeof fetch;
  try { await refreshFairPrices(true); } finally { globalThis.fetch = real; }
  const text = (html: string): string => html.replace(/<[^>]+>/g, ' ').replace(/&#039;/g, "'").replace(/\s+/g, ' ');
  const home = text(nightlySections(false));
  assert.match(home, /Alt spreads tonight .* 118–\u206033 \(78%\) and needed 75% to break even\. Since \w+ \d+ it’s 1–1, -0\.7 units\./);
  assert.match(home, /Warriors \+12\.5 Nuggets at Warriors, .* -300 or better These can still change\. .* Lakers \+9\.5 .* -310 or better/);
  assert.match(home, /Free bet today .* turned \$10 into about \$7\.20 on average\. A -300 favorite turned it into about \$2\.40\. .* Jamal Murray 30\+ points .* \+370 20% to hit/);
  assert.match(home, /Alt player lines tonight .* Nikola Jokić 20\+ points .* -294 73% to hit/);
  assert.doesNotMatch(home, /Bulls/, 'past nights stay on the Fair prices tab');
  const tab = text(nightlySections());
  assert.match(tab, /Past nights .* Bulls \+8\.5 .*Hit Heat \+10\.5 .*Missed/);
});
