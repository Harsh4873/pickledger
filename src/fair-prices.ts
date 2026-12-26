/**
 * Fair prices: the chance each bet really has, read from Kalshi's order books by scripts/fair_prices.py, and what a
 * sportsbook's price for the same bet costs against it. The file refreshes about every half hour without a new deploy,
 * so the page reads it from the repository first and from its own copy when that fails.
 */
import { fetchJsonWithTimeout } from './http';
import { findTeam } from './teams';

export interface FairLine {
  kind?: 'winner' | 'spread' | 'total';
  stat?: string;
  /** The home side's handicap for a spread; the number to go over for a total or a player stat. */
  line?: number;
  /** Chance of the home side, or of the over. */
  fair: number;
  /** Half the distance between the exchange's bid and ask. */
  gap: number;
  /** DraftKings' odds: the home side or over first. A "25+" price has no second side. */
  dk?: [number, number | null];
  books?: Record<string, [number, number]>;
}

export interface FairPlayer { name: string; team: string; espn?: string; lines: FairLine[] }

export interface FairGame {
  id: string;
  sport: string;
  start: string;
  event?: string;
  /** When these prices were read, if the last update couldn't reach this sport. */
  at?: string;
  away: { code: string; name: string };
  home: { code: string; name: string };
  lines: FairLine[];
  players: FairPlayer[];
}

export interface FairFile {
  captured_at: string;
  games: FairGame[];
  /** The day's alternate spreads that haven't locked yet. */
  spreads?: AltSpread[];
}
export interface FairRecord { from?: string; through?: string; groups?: Record<string, Array<[number, number, number]>> }
export interface GoodPrice {
  sport: string; start: string; game: string; pick: string; book: string; odds: number; fair: number; last_fair: number;
  result?: 'win' | 'loss' | 'void'; units?: number;
}

/** One side of one line, ready to show. */
export interface FairSide {
  game: FairGame;
  player: FairPlayer | null;
  row: FairLine;
  /** The home side or the over. */
  yes: boolean;
  title: string;
  chance: number;
  prices: Array<{ book: string; odds: number; value: number }>;
}

const SOURCES = [
  'https://raw.githubusercontent.com/Harsh4873/pickledger/main/data/fair_prices/',
  './data/fair_prices/',
];

export async function loadFairFile<T>(name: string): Promise<T | null> {
  for (const source of SOURCES) {
    const file = await fetchJsonWithTimeout<T>(`${source}${name}`, 'no-cache');
    if (file) return file;
  }
  return null;
}

/** What one unit returns at American odds, stake included. */
export function payout(odds: number): number {
  return 1 + (odds > 0 ? odds / 100 : 100 / -odds);
}

/** The return on one unit from a bet with this chance at these odds: -0.05 costs $5 for every $100 bet. */
export function betValue(chance: number, odds: number): number {
  return chance * payout(odds) - 1;
}

/** The American odds that cost nothing at this chance. */
export function fairOdds(chance: number): number {
  const odds = chance >= 0.5 ? -100 * chance / (1 - chance) : 100 * (1 - chance) / chance;
  const rounded = Math.abs(odds) >= 1000 ? Math.round(odds / 50) * 50 : Math.abs(odds) >= 300 ? Math.round(odds / 5) * 5 : Math.round(odds);
  return rounded === -100 ? 100 : rounded;
}

export function signedOdds(odds: number): string {
  return odds > 0 ? `+${odds}` : `${odds}`;
}

export const GOOD_VALUE = 0.01;
/** Longer prices that looked better than fair mostly missed: the exchange was behind, not the book. */
const LONGEST_GOOD = 300;

/** Prices this far apart are two feeds describing different bets, or one of them hasn't caught up with news. */
function mismatched(chance: number, odds: number): boolean {
  return betValue(chance, odds) >= 0.15 || Math.abs(1 / payout(odds) - chance) > 0.12;
}

export type PriceWord = 'good' | 'fair' | 'skip';

export function priceWord(value: number): PriceWord {
  return value >= GOOD_VALUE ? 'good' : value > -GOOD_VALUE ? 'fair' : 'skip';
}

/** "$12", "$5" or "$2.40". */
export function moneyText(dollars: number): string {
  return dollars >= 9.95 ? `$${Math.round(dollars)}` : `$${dollars.toFixed(1)}0`.replace('.00', '');
}

/** "Costs $5 per $100", "Pays $3 more per $100 than it should". */
export function valueText(value: number): string {
  const money = moneyText(Math.abs(value) * 100);
  if (priceWord(value) === 'fair') return 'About fair';
  return value > 0 ? `Pays ${money} more per $100 than it should` : `Costs ${money} per $100`;
}

function trimmed(value: number): string {
  return String(Math.round(value * 100) / 100);
}

export function sideTitle(game: FairGame, player: FairPlayer | null, row: FairLine, yes: boolean): string {
  const line = row.line ?? 0;
  if (player) {
    if (row.stat === 'touchdowns') return `${player.name} ${yes ? 'to score a touchdown' : 'not to score a touchdown'}`;
    return `${player.name} ${yes && line % 1 !== 0 ? `${Math.ceil(line)}+` : `${yes ? 'over' : 'under'} ${trimmed(line)}`} ${row.stat}`;
  }
  if (row.kind === 'total') return `${yes ? 'Over' : 'Under'} ${trimmed(line)} ${game.sport === 'NHL' ? 'goals' : 'points'}`;
  const team = (yes ? game.home : game.away).name;
  if (row.kind === 'winner') return `${team} to win`;
  const handicap = yes ? line : -line;
  return `${team} ${handicap > 0 ? '+' : ''}${trimmed(handicap)}`;
}

/** Whole percents that add to 100 across a line's two sides. */
export function chanceText(side: Pick<FairSide, 'row' | 'yes'>): string {
  const first = Math.round(side.row.fair * 100);
  return `${side.yes ? first : 100 - first}%`;
}

export function gameTitle(game: FairGame): string {
  return `${game.away.name} at ${game.home.name}`;
}

/** Both sides of every line in the games, with each book's price beside the fair chance. */
export function fairSides(games: readonly FairGame[]): FairSide[] {
  const sides: FairSide[] = [];
  for (const game of games) {
    const add = (player: FairPlayer | null, row: FairLine): void => {
      for (const yes of [true, false]) {
        const chance = yes ? row.fair : 1 - row.fair;
        const prices = [['DraftKings', row.dk] as const, ...Object.entries(row.books ?? {})]
          .map(([book, pair]) => ({ book, odds: pair?.[yes ? 0 : 1] }))
          .filter((price): price is { book: string; odds: number } => typeof price.odds === 'number')
          .filter(price => !mismatched(chance, price.odds))
          .map(price => ({ ...price, value: betValue(chance, price.odds) }))
          .sort((a, b) => b.value - a.value);
        sides.push({ game, player, row, yes, chance, prices, title: sideTitle(game, player, row, yes) });
      }
    };
    game.lines.forEach(row => add(null, row));
    game.players.forEach(player => player.lines.forEach(row => add(player, row)));
  }
  return sides;
}

export function upcoming(file: FairFile | null, now = Date.now()): FairGame[] {
  return (file?.games ?? []).filter(game => Date.parse(game.start) > now);
}

/** The shortest and longest prices that get a real share of a winnings-only free bet back. */
const FREE_RANGE = [150, 500] as const;
const FREE_COST = -0.12;

/** What $1 of a free bet that pays only its winnings is worth at this chance and price. */
export function freeWorth(chance: number, odds: number): number {
  return chance * (payout(odds) - 1);
}

/** The underdogs a winnings-only free bet is worth most on right now, best first. A game has one underdog, so never both teams. */
export function freeNow(games: readonly FairGame[], limit = 8): FairSide[] {
  const worth = (side: FairSide): number => freeWorth(side.chance, side.prices[0].odds);
  return fairSides(games.filter(game => !game.at).map(game => ({ ...game, lines: game.lines.filter(row => row.kind === 'winner'), players: [] })))
    .filter(({ prices: [best] }) => best && best.odds >= FREE_RANGE[0] && best.odds <= FREE_RANGE[1] && best.value >= FREE_COST)
    .sort((a, b) => worth(b) - worth(a))
    .slice(0, limit);
}

/** A book pays more than fair, even at the worse end of the exchange's own quote. */
export function goodNow(sides: readonly FairSide[]): FairSide[] {
  return sides
    .filter(side => !side.game.at && side.prices[0] && side.prices[0].odds <= LONGEST_GOOD && side.prices[0].value >= GOOD_VALUE && betValue(side.chance - side.row.gap, side.prices[0].odds) > 0)
    .sort((a, b) => b.prices[0].value - a.prices[0].value);
}

/** What DraftKings charges by how likely the bet is, as the middle cost in each group. */
export function chargeByChance(sides: readonly FairSide[]): Array<{ label: string; cost: number; count: number }> {
  const groups: Array<[string, number, number]> = [
    ['Under 20% to hit', 0, 0.2], ['20 to 40%', 0.2, 0.4], ['40 to 60%', 0.4, 0.6], ['60 to 80%', 0.6, 0.8], ['80% or more', 0.8, 1],
  ];
  return groups.flatMap(([label, from, to]) => {
    const costs = sides
      .filter(side => side.chance >= from && side.chance < to)
      .flatMap(side => side.prices.filter(price => price.book === 'DraftKings').map(price => -price.value))
      .sort((a, b) => a - b);
    return costs.length >= 8 ? [{ label, cost: costs[Math.floor(costs.length / 2)], count: costs.length }] : [];
  });
}

const RECORD_BANDS = ['50 to 60%', '60 to 70%', '70 to 80%', '80 to 90%', '90 to 97%'];

export function recordRows(record: FairRecord | null): Array<{ label: string; said: number; happened: number; count: number }> {
  return RECORD_BANDS.flatMap((label, index) => {
    const totals = [0, 0, 0];
    for (const rows of Object.values(record?.groups ?? {})) rows[index]?.forEach((value, part) => { totals[part] += value; });
    const [count, said, hits] = totals;
    return count >= 50 ? [{ label, said: said / count, happened: hits / count, count }] : [];
  });
}

export function plainName(value: unknown): string {
  return String(value ?? '').normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/-/g, ' ')
    .replace(/[^a-z0-9 ]/g, '').replace(/\b(jr|sr|ii|iii|iv)\b/g, '').replace(/\s+/g, ' ').trim();
}

/** Games and players whose names hold every typed word. */
export function searchFair(games: readonly FairGame[], query: string): { games: FairGame[]; players: Array<{ game: FairGame; player: FairPlayer }> } {
  const words = plainName(query).split(' ').filter(Boolean);
  if (!words.length) return { games: [], players: [] };
  const has = (text: string): boolean => words.every(word => ` ${plainName(text)}`.includes(` ${word}`));
  const names = (game: FairGame, side: 'away' | 'home'): string => `${findTeam(game.sport, game[side].name)?.name ?? ''} ${game[side].name} ${game[side].code}`;
  return {
    games: games.filter(game => has(names(game, 'away')) || has(names(game, 'home'))),
    players: games.flatMap(game => game.players.filter(player => has(player.name)).map(player => ({ game, player }))),
  };
}

const PICK_STATS: Record<string, string> = {
  points: 'points', pts: 'points', rebounds: 'rebounds', totalrebounds: 'rebounds', reb: 'rebounds', assists: 'assists', ast: 'assists',
  threes: 'threes', threepointersmade: 'threes', '3pointersmade': 'threes', '3pointers': 'threes', steals: 'steals', blocks: 'blocks',
  pointsreboundsassists: 'points, rebounds and assists', pra: 'points, rebounds and assists',
  passingyards: 'passing yards', rushingyards: 'rushing yards', receivingyards: 'receiving yards', receptions: 'receptions', goals: 'goals',
};

export interface PickToPrice {
  sport: string;
  away: string;
  home: string;
  /** The market as the board files it: moneyline, spread, total, or anything else. */
  family: string;
  /** The pick's own words: "Over 226.5", "Boston Celtics -4.5", "Jalen Brunson Over 27.5 Points". */
  selection: string;
  player?: string;
  stat?: string;
}

/** The stat a pick is on, in this file's words, whatever its feed calls it. */
export function statName(stat: unknown): string {
  const plain = plainName(stat);
  return PICK_STATS[plain.replace(/ /g, '')] ?? plain;
}

/** "Northwestern" and "Northwestern Wildcats" are one team, and so are "CIN" and "Bengals". */
export function sameTeam(sport: string, first: string, second: string): boolean {
  const [left, right] = [findTeam(sport, first), findTeam(sport, second)];
  if (left && right) return left.abbr === right.abbr;
  const [short, long] = [plainName(first), plainName(second)].sort((a, b) => a.length - b.length);
  return Boolean(short) && (long === short || long.startsWith(`${short} `));
}

/** The exchange's chance for a published pick, when it lists the same line. */
export function fairForPick(games: readonly FairGame[], pick: PickToPrice): FairSide | null {
  const sport = pick.sport === 'CBB' ? 'NCAAM' : pick.sport;
  const game = games.find(row => row.sport === sport && sameTeam(sport, pick.away, row.away.name) && sameTeam(sport, pick.home, row.home.name));
  if (!game) return null;
  const text = pick.selection.replace(/[()]/g, ' ');
  const over = /\bover\b/i.test(text) ? true : /\bunder\b/i.test(text) ? false : null;
  const side = (player: FairPlayer | null, row: FairLine | undefined, yes: boolean): FairSide | null => (
    row ? fairSides([{ ...game, lines: player ? [] : [row], players: player ? [{ ...player, lines: [row] }] : [] }]).find(item => item.yes === yes) ?? null : null
  );
  if (pick.player || pick.family === 'total') {
    const line = Number(/\b(?:over|under)\s+(\d+(?:\.\d+)?)/i.exec(text)?.[1] ?? NaN);
    if (over === null || !Number.isFinite(line)) return null;
    if (!pick.player) return side(null, game.lines.find(row => row.kind === 'total' && row.line === line), over);
    const player = game.players.find(row => plainName(row.name) === plainName(pick.player));
    return player ? side(player, player.lines.find(row => row.stat === statName(pick.stat) && row.line === line), over) : null;
  }
  const words = ` ${plainName(text)} `;
  const backs = (which: 'away' | 'home'): boolean => {
    const team = findTeam(sport, game[which].name);
    return [game[which].name, team?.name, team?.nickname].some(name => name && words.includes(` ${plainName(name)} `));
  };
  const home = backs('home');
  if (home === backs('away')) return null;
  if (pick.family === 'moneyline') return side(null, game.lines.find(row => row.kind === 'winner'), home);
  const handicap = Number(/[+-]\d+(?:\.\d+)?/.exec(text)?.[0] ?? NaN);
  if (pick.family !== 'spread' || !Number.isFinite(handicap)) return null;
  return side(null, game.lines.find(row => row.kind === 'spread' && row.line === (home ? handicap : -handicap)), home);
}

/** A bet from one of the nightly lists, as it was posted. */
export interface NightlyBet {
  date?: string; posted?: string; sport: string; event: string; start: string; game: string; book: string; odds: number; fair: number;
  result?: 'win' | 'loss' | 'void'; units?: number;
}

/** One of the night's alternate player lines. */
export interface AltLine extends NightlyBet { player: string; espn?: string | null; stat: string; line: number; value: number }

/** Simulator's side of a game at an easier spread. */
export interface AltSpread extends NightlyBet {
  team: string;
  line: number;
  /** The steepest odds still worth taking. */
  limit: number;
  /** Simulator's chance that this side covers the real spread. */
  sure: number;
}

/** The day's bet for a free bet that pays only its winnings. */
export interface FreeBet extends NightlyBet { title: string; player?: string; espn?: string | null; team?: string | null }

/** Where every pick behind the two tests below is listed. */
export const TEST_PICKS = 'https://github.com/Harsh4873/pickledger/blob/main/data/backtests/';
/**
 * The same rule run on 40 nights of past games, November 11 to December 23, 2026: three NBA player lines a night, one a
 * player, at the prices DraftKings had hours before tip. It was the best of 24 rules tried on those nights.
 */
export const ALT_TEST = { wins: 94, losses: 26, needed: 0.747, tried: 24, picks: 'alt_player_lines.json' } as const;
/** Simulator's surest sides on 42 nights, November 10 to December 23, 2026, at the exchange's price for the alternate spread. */
export const SPREAD_TEST = { wins: 118, losses: 33, needed: 0.746, picks: 'alt_spreads.json' } as const;
/** What $1 of a winnings-only free bet brought back over the same weeks: 1,121 ordinary player prices from +300 to +400, and 3,491 from -350 to -250. */
export const FREE_TEST = { long: 0.72, favorite: 0.24 } as const;
export const ALT_ODDS = { steepest: -350, shortest: -250 } as const;
const ALT_COUNT = 3;
const ALT_COST = -0.05;
const ALT_GAME_LIMIT = 2;
const ALT_STATS = ['points', 'rebounds', 'assists', 'threes'];

export function altTitle(row: Pick<AltLine, 'player' | 'line' | 'stat'>): string {
  return `${row.player} ${Math.ceil(row.line)}+ ${row.stat}`;
}

export function spreadTitle(row: Pick<AltSpread, 'team' | 'line'>): string {
  return `${row.team} ${row.line > 0 ? '+' : ''}${row.line}`;
}

export function nightlyRecord(rows: readonly NightlyBet[]): { wins: number; losses: number; open: number; units: number } {
  return {
    wins: rows.filter(row => row.result === 'win').length,
    losses: rows.filter(row => row.result === 'loss').length,
    open: rows.filter(row => !row.result).length,
    units: Math.round(10 * rows.reduce((sum, row) => sum + (row.units ?? 0), 0)) / 10,
  };
}

/** The posted days, newest first, each by start time. */
export function nightlyDays<T extends NightlyBet>(rows: readonly T[]): Array<{ date: string; rows: T[] }> {
  return [...new Set(rows.map(row => row.date ?? ''))].sort().reverse()
    .map(date => ({ date, rows: rows.filter(row => row.date === date).sort((a, b) => a.start.localeCompare(b.start) || b.fair - a.fair) }));
}

/** What the rule would pick right now, best priced first: one a player, and two a game on the list of three. */
export function altsNow(games: readonly FairGame[], limit = ALT_COUNT): FairSide[] {
  const seen = new Set<string>();
  const fromGame = new Map<string, number>();
  const price = (side: FairSide) => side.prices.find(item => item.book === 'DraftKings');
  return fairSides(games.filter(game => game.sport === 'NBA' && !game.at))
    .filter(side => {
      const odds = price(side)?.odds;
      return side.yes && side.player && ALT_STATS.includes(side.row.stat ?? '') && odds !== undefined && odds >= ALT_ODDS.steepest && odds <= ALT_ODDS.shortest;
    })
    .filter(side => price(side)!.value >= ALT_COST)
    .sort((a, b) => price(b)!.value - price(a)!.value || b.chance - a.chance)
    .filter(side => {
      const taken = fromGame.get(side.game.id) ?? 0;
      if (seen.has(side.player!.name) || (limit === ALT_COUNT && taken >= ALT_GAME_LIMIT)) return false;
      seen.add(side.player!.name);
      fromGame.set(side.game.id, taken + 1);
      return true;
    })
    .slice(0, limit);
}
