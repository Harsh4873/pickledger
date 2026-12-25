import assert from 'node:assert/strict';
import test from 'node:test';
import {
  altDays, altRecord, altsNow, altTitle, betValue, chanceText, chargeByChance, fairForPick, fairOdds, fairSides, goodNow, priceWord, recordRows, searchFair,
  upcoming, valueText, type AltLine, type FairGame,
} from '../src/fair-prices.ts';
import { checkAnswer } from '../src/fair-page.ts';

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

test('the nightly record counts hits, misses and what is still open', () => {
  const row = (date: string, result?: 'win' | 'loss' | 'void', units?: number): AltLine => ({
    date, posted: `${date}T23:00:00Z`, sport: 'NBA', event: 'x', start: `${date}T23:30:00Z`, game: 'A at B', player: 'Nikola Jokić', stat: 'points', line: 19.5,
    book: 'DraftKings', odds: -300, fair: 0.73, value: -0.02, result, units,
  });
  const rows = [row('2026-12-25', 'win', 0.3333), row('2026-12-25', 'loss', -1), row('2026-12-26'), row('2026-12-26', 'void', 0)];
  assert.deepEqual(altRecord(rows), { wins: 1, losses: 1, open: 1, units: -0.7 });
  assert.deepEqual(altDays(rows).map(day => [day.date, day.rows.length]), [['2026-12-26', 2], ['2026-12-25', 2]]);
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
  assert.equal(checkAnswer(0.5, '-120'), 'Skip it. Costs $8.30 per $100. You’d need +100 or better.');
  assert.equal(checkAnswer(0.5, '+110'), 'Good price. Pays $5 more per $100 than it should.');
  assert.equal(checkAnswer(0.5, '+'), '');
  assert.equal(checkAnswer(0.5, '-50'), '');
});
