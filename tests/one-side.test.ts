import assert from 'node:assert/strict';
import test from 'node:test';
import { freeNow, freeWorth, type FairGame, type PickToPrice } from '../src/fair-prices.ts';
import { claimOf, leftOutText, opposite, sideBook } from '../src/one-side.ts';

const colts = { sport: 'NFL', away: 'CIN', home: 'IND' };
const claim = (pick: Partial<PickToPrice> & { selection: string }) => claimOf({ ...colts, family: 'spread', ...pick });

test('a winner and a spread are the same question, however the feed names the teams', () => {
  const simulator = claim({ selection: 'Indianapolis Colts +8.5' });
  const model = claim({ selection: 'CIN ML', family: 'moneyline' });
  const free = claimOf({ sport: 'NFL', away: 'Bengals', home: 'Colts', family: 'moneyline', selection: 'Colts to win' });
  assert.ok(simulator && model && free);
  assert.equal(opposite(simulator, model), true);
  assert.equal(opposite(free, model), true);
  assert.equal(opposite(simulator, free), false);
  assert.equal(opposite(simulator, claimOf({ sport: 'NFL', away: 'IND', home: 'CIN', family: 'moneyline', selection: 'CIN ML' })!), true, 'a feed that puts the home team first');
  assert.equal(opposite(simulator, claimOf({ sport: 'NFL', away: 'CIN', home: 'BAL', family: 'moneyline', selection: 'CIN ML' })!), false, 'another game');
});

test('totals and player lines only clash with their own opposite', () => {
  const over = claim({ selection: 'Over 53.5', family: 'total' })!;
  const under = claim({ selection: 'Under 52.5', family: 'total' })!;
  assert.equal(opposite(over, under), true);
  assert.equal(opposite(over, claim({ selection: 'CIN ML', family: 'moneyline' })!), false);
  const nba = { sport: 'NBA', away: 'Hornets', home: 'Hawks', family: 'player', player: 'Naz Reid' };
  const alt = claimOf({ ...nba, stat: 'points', selection: 'Naz Reid 15+ points' })!;
  assert.equal(opposite(alt, claimOf({ ...nba, stat: 'PTS', selection: 'Naz Reid Under 18.5 Points' })!), true);
  assert.equal(opposite(alt, claimOf({ ...nba, stat: 'rebounds', selection: 'Naz Reid Under 6.5 Rebounds' })!), false);
  assert.equal(claimOf({ ...nba, stat: 'touchdowns', selection: 'Naz Reid to score a touchdown' }), null);
});

test('a pick that names both teams or neither backs no side', () => {
  assert.equal(claim({ selection: 'CIN at IND' }), null);
  assert.equal(claim({ selection: 'Below price' }), null);
  assert.equal(claim({ selection: 'CIN team total over 24.5', family: 'team_total' }), null);
});

test('the first list to take a side keeps it', () => {
  const book = sideBook();
  assert.equal(book.take(claim({ selection: 'Indianapolis Colts +8.5' }), 'Simulator'), null);
  const by = book.take(claim({ selection: 'CIN ML', family: 'moneyline' }), 'another of our models');
  assert.equal(by?.from, 'Simulator');
  assert.equal(book.against(claim({ selection: 'IND ML', family: 'moneyline' })), null);
  assert.equal(book.take(null, 'Simulator'), null);
  assert.equal(leftOutText([{ title: 'CIN ML', by: by! }]), 'Left out CIN ML because Simulator has Indianapolis Colts +8.5. We only back one side of a game.');
  assert.equal(leftOutText([]), '');
});

test('extra free bets go to the longest underdog prices that are close to fair, one a game', () => {
  const at = (id: string, fair: number, dk: [number, number]): FairGame => ({
    id, sport: 'NBA', start: '2026-12-26T18:00:00Z', away: { code: 'A', name: `${id} away` }, home: { code: 'H', name: `${id} home` },
    lines: [{ kind: 'winner', fair, gap: 0.005, dk }, { kind: 'spread', line: 5.5, fair: 0.5, gap: 0.01, dk: [300, -400] }], players: [],
  });
  const rows = freeNow([at('long', 0.24, [290, -360]), at('dear', 0.2, [260, -340]), at('short', 0.45, [115, -135]), at('close', 0.32, [195, -235])]);
  assert.deepEqual(rows.map(side => side.title), ['long home to win', 'close home to win'], 'a price that costs too much and one that pays too little stay out');
  assert.equal(freeWorth(0.24, 290).toFixed(3), '0.696');
  assert.deepEqual(freeNow([{ ...at('long', 0.24, [290, -360]), at: '2026-12-26T10:00:00Z' }]), [], 'old prices stay out');
});
