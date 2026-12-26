/** The Fair prices tab: look a bet up, see what it is worth, and check it against your own book's price. */
import {
  ALT_ODDS, ALT_TEST, altsNow, altTitle, betValue, chanceText, chargeByChance, fairOdds, fairSides, FREE_TEST, freeNow, freeWorth, gameTitle, goodNow, loadFairFile, moneyText,
  nightlyDays, nightlyRecord, plainName, priceWord, recordRows, searchFair, signedOdds, SPREAD_TEST, spreadTitle, TEST_PICKS, upcoming, valueText,
  type AltLine, type AltSpread, type FairFile, type FairGame, type FairLine, type FairPlayer, type FairRecord, type FairSide, type FreeBet, type GoodPrice, type NightlyBet,
  type PickToPrice,
} from './fair-prices';
import { findTeam, headshotUrl, teamInitials } from './teams';

const REFRESH_MS = 5 * 60_000;
const OLD_MINUTES = 75;
const SPORT_WORDS: Record<string, string> = { NBA: 'NBA', NFL: 'NFL', NHL: 'NHL', CFB: 'College football', NCAAM: 'College basketball' };

let file: FairFile | null = null;
let record: FairRecord | null = null;
let ledger: GoodPrice[] = [];
let alts: AltLine[] = [];
let spreads: AltSpread[] = [];
let freeBets: FreeBet[] = [];
let loadedAt = 0;
let loading: Promise<void> | null = null;
let sport = 'ALL';
let query = '';
/** The side whose price is being checked, and what has been typed for it. */
let checking = '';
let sign: '-' | '+' = '-';
let typed = '';
/** Whether a line is the other side of a pick that stands somewhere else on the site. */
let crossed: (side: FairSide) => boolean = () => false;

export function setCrossed(check: (side: FairSide) => boolean): void {
  crossed = check;
}

export function currentFairGames(): FairGame[] {
  return upcoming(file);
}

/** What a day's nightly lists back, in the words the rest of the site uses for a pick. */
export function nightlyBacking(date: string): Record<'spreads' | 'free' | 'alts', PickToPrice[]> {
  const day = <T extends NightlyBet>(rows: readonly T[]): T[] => rows.filter(row => row.date === date);
  const teams = (game: string): { away: string; home: string } => { const [away = '', home = ''] = game.split(' at '); return { away, home }; };
  const open = date === centralDate(Date.now()) ? file?.spreads ?? [] : [];
  return {
    spreads: [...day(spreads), ...open].map(row => ({ sport: row.sport, ...teams(row.game), family: 'spread', selection: spreadTitle(row) })),
    free: day(freeBets).filter(row => row.team).map(row => ({ sport: row.sport, ...teams(row.game), family: 'moneyline', selection: row.title })),
    alts: day(alts).map(row => ({ sport: row.sport, ...teams(row.game), family: 'player', selection: altTitle(row), player: row.player, stat: row.stat })),
  };
}

export async function refreshFairPrices(force = false): Promise<void> {
  if (loading) return loading;
  if (!force && Date.now() - loadedAt < REFRESH_MS) return;
  loading = (async () => {
    const [latest, record_, good, playerLines, spreadLines, free] = await Promise.all([
      loadFairFile<FairFile>('latest.json'), record ? Promise.resolve(record) : loadFairFile<FairRecord>('record.json'),
      loadFairFile<GoodPrice[]>('good.json'), loadFairFile<AltLine[]>('alts.json'), loadFairFile<AltSpread[]>('spreads.json'), loadFairFile<FreeBet[]>('free.json'),
    ]);
    if (latest) file = latest;
    record = record_;
    ledger = Array.isArray(good) ? good : ledger;
    alts = Array.isArray(playerLines) ? playerLines : alts;
    spreads = Array.isArray(spreadLines) ? spreadLines : spreads;
    freeBets = Array.isArray(free) ? free : freeBets;
    loadedAt = Date.now();
  })().finally(() => { loading = null; });
  return loading;
}

function esc(value: unknown): string {
  return String(value ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#039;');
}

function clock(value: string, zone = false): string {
  return new Date(value).toLocaleTimeString('en-US', { timeZone: 'America/Chicago', hour: 'numeric', minute: '2-digit', ...(zone ? { timeZoneName: 'short' as const } : {}) });
}

function startText(game: FairGame): string {
  const day = (value: number): string => new Date(value).toLocaleDateString('en-US', { timeZone: 'America/Chicago', weekday: 'long' });
  const start = Date.parse(game.start);
  return `${day(start) === day(Date.now()) ? '' : `${day(start)} `}${clock(game.start)}${game.at ? `, prices from ${clock(game.at)}` : ''}`;
}

function logo(game: FairGame, side: 'away' | 'home'): string {
  return teamLogo(game.sport, game[side].name);
}

function teamLogo(league: string, name: string): string {
  const team = findTeam(league, name);
  const initials = esc(team?.abbr || teamInitials(name));
  return team?.logo
    ? `<span class="team-logo is-sm"><img src="${esc(team.logo)}" alt="" loading="lazy" data-fallback="${initials}"></span>`
    : `<span class="team-logo is-sm is-initials" aria-hidden="true">${initials}</span>`;
}

function playerFace(league: string, name: string, espn?: string | null): string {
  const url = headshotUrl(league, espn);
  const initials = esc(teamInitials(name));
  return url
    ? `<span class="player-face"><img src="${esc(url)}" alt="" loading="lazy" data-fallback="${initials}"></span>`
    : `<span class="player-face is-initials" aria-hidden="true">${initials}</span>`;
}

function face(side: { game: FairGame; player: FairPlayer | null; row?: FairLine; yes?: boolean }): string {
  if (side.player) return playerFace(side.game.sport, side.player.name, side.player.espn);
  return side.row?.kind === 'total' ? '' : logo(side.game, side.yes === false ? 'away' : 'home');
}

function sideKey(side: Pick<FairSide, 'game' | 'player' | 'row' | 'yes'>): string {
  return [side.game.id, plainName(side.player?.name), side.row.kind ?? side.row.stat, side.row.line ?? '', side.yes ? 'yes' : 'no'].join('|');
}

/** The answer under the odds box: what this price costs, and the one to wait for. */
export function checkAnswer(chance: number, text: string): string {
  const odds = Number(text);
  if (!/^[+-]\d{3,5}$/.test(text) || Math.abs(odds) < 100) return '';
  const value = betValue(chance, odds);
  const fair = signedOdds(fairOdds(chance));
  const word = priceWord(value);
  const own = word === 'good' ? `Good price. ${valueText(value)}.`
    : word === 'fair' ? `About fair. You’d need better than ${fair} to come out ahead.`
      : `Skip it with your own money. ${valueText(value)}. You’d need ${fair} or better.`;
  return `${own} A $10 free bet that pays only the winnings is worth about ${moneyText(10 * freeWorth(chance, odds))} here.`;
}

function checkForm(side: FairSide): string {
  const answer = checkAnswer(side.chance, `${sign}${typed}`);
  return `<div class="fair-check">
    <p><strong>${esc(side.title)}</strong>: ${chanceText(side)} to hit, fair price ${signedOdds(fairOdds(side.chance))}.</p>
    <div class="fair-check-row"><label for="fair-odds">Your book’s price</label>
      <span class="fair-sign" role="group" aria-label="Plus or minus">${(['-', '+'] as const).map(value => `<button type="button" data-fair-sign="${value}" aria-pressed="${sign === value}">${value === '-' ? '\u2212' : '+'}</button>`).join('')}</span>
      <input id="fair-odds" data-fair-odds data-chance="${side.chance}" inputmode="numeric" autocomplete="off" maxlength="5" size="5" placeholder="110" value="${esc(typed)}"></div>
    <p class="fair-answer" role="status">${esc(answer)}</p>
  </div>`;
}

function listRow(side: FairSide, note = ''): string {
  const best = side.prices[0];
  const open = checking === sideKey(side);
  const word = best ? priceWord(best.value) : 'fair';
  return `<article class="sim-card fair-row">
    ${face(side)}
    <div class="sim-card-copy">
      <h3 class="sim-card-title">${esc(side.title)}</h3>
      <p class="sim-card-meta">${esc(gameTitle(side.game))}, ${esc(startText(side.game))}</p>
      ${note ? `<p class="sim-card-note">${esc(note)}</p>` : best ? `<p class="sim-card-note"><span class="${word === 'good' ? 'positive' : word === 'skip' ? 'negative' : 'neutral'}">${esc(best.book)} ${signedOdds(best.odds)}: ${valueText(best.value).replace(/^[A-Z]/, letter => letter.toLowerCase())}</span></p>` : ''}
      <button type="button" class="link-btn" data-fair-side="${esc(sideKey(side))}" aria-expanded="${open}">Check my book’s price</button>
      ${open ? checkForm(side) : ''}
    </div>
    <div class="sim-card-side"><strong>${signedOdds(fairOdds(side.chance))}</strong><span class="neutral">${chanceText(side)} to hit</span></div>
  </article>`;
}

function lineTable(game: FairGame, player: FairPlayer | null, title: string, rows: FairLine[]): string {
  const sides = fairSides([{ ...game, lines: player ? [] : rows, players: player ? [{ ...player, lines: rows }] : [] }]);
  const kind = rows[0]?.kind;
  const heads = kind === 'winner' || kind === 'spread' ? [game.away.name, game.home.name] : rows[0]?.stat === 'touchdowns' ? ['Scores', 'Doesn’t'] : ['Over', 'Under'];
  const cell = (side: FairSide): string => {
    const dk = side.prices.find(price => price.book === 'DraftKings');
    const handicap = side.row.kind === 'spread' ? side.title.slice((side.yes ? game.home : game.away).name.length + 1) : '';
    const key = sideKey(side);
    return `<td><button type="button" class="fair-cell" data-fair-side="${esc(key)}" aria-pressed="${checking === key}" aria-label="${esc(side.title)}, fair price ${signedOdds(fairOdds(side.chance))}">
      ${handicap ? `<span class="fair-handicap">${esc(handicap)}</span>` : ''}<strong>${signedOdds(fairOdds(side.chance))}</strong><span>${chanceText(side)}</span>${dk ? `<span class="${priceWord(dk.value) === 'good' ? 'positive' : ''}">DK ${signedOdds(dk.odds)}</span>` : ''}</button></td>`;
  };
  // A winner or spread names its side in each column, so only totals and player lines need a line column.
  const lined = kind !== 'winner' && kind !== 'spread' && rows[0]?.stat !== 'touchdowns';
  return `<table class="plain-table fair-table"><caption>${esc(title)}</caption><thead><tr>${lined ? '<th scope="col">Line</th>' : ''}${heads.map(head => `<th scope="col">${esc(head)}</th>`).join('')}</tr></thead><tbody>${rows.map(row => {
    const pair = sides.filter(side => side.row === row);
    const ordered = kind === 'winner' || kind === 'spread' ? [...pair].reverse() : pair;
    const open = pair.find(side => checking === sideKey(side));
    return `<tr>${lined ? `<th scope="row">${esc(row.line)}</th>` : ''}${ordered.map(cell).join('')}</tr>${open ? `<tr class="fair-check-line"><td colspan="${lined ? 3 : 2}">${checkForm(open)}</td></tr>` : ''}`;
  }).join('')}</tbody></table>`;
}

const capital = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

function playerTables(game: FairGame, player: FairPlayer): string {
  const stats = [...new Set(player.lines.map(row => row.stat ?? ''))];
  return stats.map(stat => lineTable(game, player, capital(stat), player.lines.filter(row => row.stat === stat))).join('');
}

function gameTables(game: FairGame): string {
  const near = (row: FairLine): boolean => row.fair >= 0.08 && row.fair <= 0.92;
  const lines = (kind: FairLine['kind']): FairLine[] => game.lines.filter(row => row.kind === kind && (kind === 'winner' || near(row)));
  const tables = ([['winner', 'Winner'], ['spread', game.sport === 'NHL' ? 'Puck line' : 'Spread'], ['total', 'Total']] as const)
    .map(([kind, title]) => { const rows = lines(kind); return rows.length ? lineTable(game, null, title, rows) : ''; }).join('');
  const players = game.players.map(player => `<details class="fair-player" data-fair-player="${esc(`${game.id}|${plainName(player.name)}`)}"><summary>${face({ game, player })}<span>${esc(player.name)}</span></summary><div class="fair-lazy"></div></details>`).join('');
  return `${tables}${players ? `<h3 class="fair-players-title">Players</h3>${players}` : ''}`;
}

function gameRow(game: FairGame): string {
  return `<details class="fair-game" data-fair-game="${esc(game.id)}"><summary><span class="game-matchup"><span class="game-side">${logo(game, 'away')}${esc(game.away.name)}</span><span class="game-at">at</span><span class="game-side">${logo(game, 'home')}${esc(game.home.name)}</span></span><span class="fair-when">${esc(startText(game))}</span></summary><div class="fair-lazy"></div></details>`;
}

function section(title: string, note: string, body: string): string {
  return `<section class="sim-strip"><div class="sim-strip-head"><h2>${esc(title)}</h2>${note ? `<p>${esc(note)}</p>` : ''}</div>${body}</section>`;
}

function searchBody(games: FairGame[]): string {
  const found = searchFair(games, query);
  if (!found.games.length && !found.players.length) return `<p class="research-empty">Nothing upcoming matches “${esc(query.trim())}”. Player prices usually open the day before a game.</p>`;
  return [
    ...found.players.slice(0, 6).map(({ game, player }) => section(player.name, `${gameTitle(game)}, ${startText(game)}`, playerTables(game, player))),
    ...found.games.slice(0, 6).map(game => section(gameTitle(game), startText(game), gameTables(game))),
  ].join('');
}

function goodRecord(): string {
  const settled = ledger.filter(row => row.result === 'win' || row.result === 'loss');
  if (settled.length < 10) return '';
  const wins = settled.filter(row => row.result === 'win').length;
  const units = settled.reduce((sum, row) => sum + (row.units ?? 0), 0);
  return ` So far they’re ${wins}\u2013${settled.length - wins}, ${units >= 0 ? '+' : ''}${units.toFixed(1)} units at one unit each.`;
}

function chargeBody(sides: FairSide[]): string {
  const rows = chargeByChance(sides);
  if (rows.length < 3) return '';
  const top = Math.max(...rows.map(row => row.cost), 0.01);
  return section('What DraftKings is charging', 'The middle cost of its prices on this page, by how likely the bet is to hit.', `<dl class="fair-bars">${rows.map(row => `<div><dt>${row.label}</dt><dd><span class="fair-bar" style="width:${Math.max(1, Math.round(100 * Math.max(0, row.cost) / top))}%"></span><span>${moneyText(100 * Math.max(0, row.cost))} per $100</span></dd></div>`).join('')}</dl>`);
}

function dayText(value?: string): string {
  return value ? new Date(`${value}T12:00:00Z`).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }) : '';
}

function recordBody(): string {
  const rows = recordRows(record);
  if (!rows.length) return '';
  return section('How often these are right', `Every line’s last price before the game, ${dayText(record?.from)} to ${dayText(record?.through)}.`, `<table class="plain-table"><thead><tr><th scope="col">Chance shown</th><th scope="col">Average</th><th scope="col">Happened</th><th scope="col">Lines</th></tr></thead><tbody>${rows.map(row => `<tr><th scope="row">${row.label}</th><td>${(100 * row.said).toFixed(1)}%</td><td>${(100 * row.happened).toFixed(1)}%</td><td>${row.count.toLocaleString('en-US')}</td></tr>`).join('')}</tbody></table>`);
}

function centralDate(value: number): string {
  return new Date(value).toLocaleDateString('en-CA', { timeZone: 'America/Chicago' });
}

function nightlyCard(row: NightlyBet, art: string, title: string, price: string, waiting: string): string {
  const outcome = row.result === 'win' ? '<span class="tone-win">Hit</span>' : row.result === 'loss' ? '<span class="tone-loss">Missed</span>'
    : row.result === 'void' ? '<span class="neutral">Didn’t play</span>' : `<span class="neutral">${esc(waiting)}</span>`;
  return `<article class="sim-card">
    ${art}
    <div class="sim-card-copy"><h3 class="sim-card-title">${esc(title)}</h3><p class="sim-card-meta">${esc(row.game)}, ${esc(clock(row.start))}</p></div>
    <div class="sim-card-side"><strong>${price}</strong>${outcome}</div>
  </article>`;
}

const altCard = (row: AltLine): string => nightlyCard(row, playerFace(row.sport, row.player, row.espn), altTitle(row), signedOdds(row.odds), `${Math.round(row.fair * 100)}% to hit`);
const spreadCard = (row: AltSpread): string => (row.result
  ? nightlyCard(row, teamLogo(row.sport, row.team), spreadTitle(row), signedOdds(row.odds), '')
  : nightlyCard(row, teamLogo(row.sport, row.team), spreadTitle(row), signedOdds(row.limit), 'or better'));
const freeCard = (row: FreeBet): string => nightlyCard(row, row.player ? playerFace(row.sport, row.player, row.espn) : row.team ? teamLogo(row.sport, row.team) : '',
  row.title, signedOdds(row.odds), `${Math.round(row.fair * 100)}% to hit`);

/** " Since Dec 25 it's 5–2, +0.4 units." once anything has been graded. */
function liveRecord(rows: readonly NightlyBet[]): string {
  const { wins, losses, units } = nightlyRecord(rows);
  return wins + losses ? ` Since ${dayText(nightlyDays(rows).at(-1)?.date)} it’s ${wins}\u2013${losses}, ${units >= 0 ? '+' : ''}${units.toFixed(1)} units.` : '';
}

type PastTest = { wins: number; losses: number; needed: number; picks: string };

/** "118–33 (78%) and needed 75% to break even", with the record kept on one line. */
function testText({ wins, losses, needed }: PastTest): string {
  return `${wins}\u2013\u2060${losses} (${Math.round(100 * wins / (wins + losses))}%) and needed ${Math.round(100 * needed)}% to break even`;
}

function testLink({ wins, losses, picks }: PastTest): string {
  return `<p class="sim-strip-more"><a class="link-btn" href="${TEST_PICKS}${picks}" target="_blank" rel="noopener">All ${wins + losses} picks from that test</a></p>`;
}

function pastNights<T extends NightlyBet>(rows: readonly T[], name: string, card: (row: T) => string): string {
  const past = nightlyDays(rows).filter(day => day.date !== centralDate(Date.now())).slice(0, 7);
  return past.length ? `<details class="research-reason sim-strip-more" data-fair-game="${name}-past"><summary>Past nights</summary>${past.map(day => `<h3 class="fair-players-title">${dayText(day.date)}</h3><div class="sim-strip-grid">${day.rows.map(card).join('')}</div>`).join('')}</details>` : '';
}

const tonight = <T extends NightlyBet>(rows: readonly T[]): T[] => nightlyDays(rows).find(day => day.date === centralDate(Date.now()))?.rows ?? [];

/** Simulator's surest sides at an easier spread: the locked ones, then the ones that can still change. */
function spreadSection(full: boolean): string {
  const locked = tonight(spreads);
  const open = (file?.spreads ?? []).filter(row => Date.parse(row.start) > Date.now() && !locked.some(item => item.event === row.event))
    .sort((a, b) => a.start.localeCompare(b.start) || b.sure - a.sure);
  if (!locked.length && !open.length && !full) return '';
  const note = `Simulator’s side of the NBA games it’s surest of, with extra points until the price is about -300. On past games from Nov 10 to Dec 23 this went ${testText(SPREAD_TEST)}.${liveRecord(spreads)}`;
  const pending = open.length ? `<p class="page-sub">${locked.length ? 'These' : 'Tonight’s so far. They'} can still change. Each one locks about an hour before its game.</p><div class="sim-strip-grid">${open.map(spreadCard).join('')}</div>` : '';
  const empty = !locked.length && !open.length ? '<p class="research-empty">None yet today. They show up once Simulator has a forecast and the spread is out.</p>' : '';
  return section(locked.length || open.length ? 'Alt spreads tonight' : 'Alt spreads', note, `${empty}${locked.length ? `<div class="sim-strip-grid">${locked.map(spreadCard).join('')}</div>` : ''}${pending}${full ? pastNights(spreads, 'spreads', spreadCard) + testLink(SPREAD_TEST) : ''}`);
}

/** Other underdogs, for anyone with more than one free bet to use. These aren't posted or graded. */
function freeMore(): string {
  const posted = tonight(freeBets).map(row => row.title);
  const rows = freeNow(currentFairGames()).filter(side => !posted.includes(side.title) && !crossed(side));
  if (!rows.length) return '';
  const note = ({ chance, prices: [best] }: FairSide): string => `${best.book} ${signedOdds(best.odds)}. A $10 free bet is worth about ${moneyText(10 * freeWorth(chance, best.odds))}.`;
  return `<details class="research-reason sim-strip-more" data-fair-game="free-more"><summary>${rows.length} more underdogs if you have extra free bets</summary>
    <p class="page-sub">The longest prices that are still close to fair. Most of them lose, so spread your free bets out. We don’t grade these.</p>
    <div class="sim-strip-grid">${rows.map(side => listRow(side, note(side))).join('')}</div></details>`;
}

function freeSection(full: boolean): string {
  const rows = tonight(freeBets);
  const more = freeMore();
  if (!rows.length && !more && !full) return '';
  const { wins, losses } = nightlyRecord(freeBets);
  const back = freeBets.reduce((sum, row) => sum + (row.units ?? 0), 0);
  const live = wins + losses >= 5 ? ` Since ${dayText(nightlyDays(freeBets).at(-1)?.date)} it’s ${wins}\u2013${losses}, and $10 a day has brought back ${moneyText(10 * back)}.` : '';
  const note = `For a free bet that pays only the winnings, take a long price. Past player lines from +300 to +400 turned $10 into about ${moneyText(10 * FREE_TEST.long)} on average. A -300 favorite turned it into about ${moneyText(10 * FREE_TEST.favorite)}.${live} If your stake comes back too, use it on an alt line instead.`;
  return section(rows.length ? 'Free bet today' : 'Free bet', note, `${rows.length ? `<div class="sim-strip-grid">${rows.map(freeCard).join('')}</div>` : '<p class="research-empty">Today’s isn’t out yet. It posts about an hour and a half before the first game.</p>'}${more}${full ? pastNights(freeBets, 'free', freeCard) : ''}`);
}

/** The night's three alternate player lines with the rule's record. */
function altSection(full: boolean): string {
  const posted = tonight(alts);
  const games = currentFairGames();
  const waiting = posted.length ? [] : altsNow(games);
  if (!posted.length && !waiting.length && !full) return '';
  const note = `Three NBA player lines a night, never steeper than ${ALT_ODDS.steepest}, picked for how little DraftKings overcharges. On past games from Nov 11 to Dec 23 this went ${testText(ALT_TEST)}. It was the best of ${ALT_TEST.tried} rules tried on them, so expect about 3 in 4, which is break-even.${liveRecord(alts)}`;
  const rows = posted.length ? posted.map(altCard).join('') : waiting.map(side => listRow(side)).join('');
  const pending = posted.length ? '' : waiting.length ? '<p class="page-sub">The best three right now. The list locks about an hour and a half before the day’s first game.</p>' : '<p class="research-empty">No NBA lines in range yet. They usually show up the morning of a game.</p>';
  const shown = new Set([...posted.map(altTitle), ...waiting.map(row => row.title)]);
  const more = full ? altsNow(games, 12).filter(side => !shown.has(side.title)).slice(0, 8) : [];
  return section(posted.length ? 'Alt player lines tonight' : 'Alt player lines', note, `${pending}<div class="sim-strip-grid">${rows}</div>
    ${more.length ? `<details class="research-reason sim-strip-more" data-fair-game="alts-more"><summary>${more.length} more in the same price range</summary><div class="sim-strip-grid">${more.map(side => listRow(side)).join('')}</div></details>` : ''}
    ${full ? pastNights(alts, 'alts', altCard) + testLink(ALT_TEST) : ''}`);
}

/** The nightly lists, for this tab and for Home. */
export function nightlySections(full = true): string {
  const body = `${spreadSection(full)}${freeSection(full)}${altSection(full)}`;
  return body && !full ? `${body}<p class="sim-strip-more"><button type="button" class="link-btn" onclick="switchTab('fair')">Past nights and fair prices for any bet</button></p>` : body;
}

function homeBody(games: FairGame[]): string {
  const sides = fairSides(games);
  const good = goodNow(sides).filter(side => !crossed(side));
  const checked = sides.reduce((sum, side) => sum + side.prices.length, 0).toLocaleString('en-US');
  return [
    sport === 'ALL' || sport === 'NBA' ? nightlySections() : '',
    section('Good prices now', `${good.length ? `${good.length} of the ${checked} sportsbook prices checked ${good.length === 1 ? 'pays' : 'pay'} more than the bet is worth.` : `None of the ${checked} sportsbook prices checked pays more than the bet is worth. Most days have few or none.`}${goodRecord()}`,
      good.length ? `<div class="sim-strip-grid">${good.slice(0, 8).map(side => listRow(side)).join('')}</div>` : ''),
    section('Games', '', `<div class="fair-games">${games.map(gameRow).join('')}</div>`),
    chargeBody(sides),
    recordBody(),
  ].join('');
}

export function renderFairPrices(): void {
  const body = document.getElementById('fair-body');
  const stamp = document.getElementById('fair-stamp');
  const sports = document.getElementById('fair-sports');
  if (!body || !stamp || !sports) return;
  if (!file) {
    stamp.textContent = loadedAt ? 'Prices didn’t load. Try Refresh.' : 'Loading prices…';
    body.innerHTML = '';
    return;
  }
  const minutes = Math.round((Date.now() - Date.parse(file.captured_at)) / 60_000);
  const old = minutes > OLD_MINUTES;
  stamp.textContent = `Prices from ${clock(file.captured_at, true)}${old ? `, ${minutes >= 120 ? `${Math.round(minutes / 60)} hours` : `${minutes} minutes`} ago. Check for injury news before you use them` : ''}.`;
  stamp.classList.toggle('is-old', old);
  const all = currentFairGames();
  const names = [...new Set(all.map(game => game.sport))];
  if (sport !== 'ALL' && !names.includes(sport)) sport = 'ALL';
  sports.innerHTML = names.length > 1 ? ['ALL', ...names].map(name => `<button type="button" class="rank-filter-btn${sport === name ? ' active' : ''}" data-fair-sport="${name}" aria-pressed="${sport === name}">${name === 'ALL' ? 'All sports' : SPORT_WORDS[name] ?? name}</button>`).join('') : '';
  const games = all.filter(game => sport === 'ALL' || game.sport === sport);
  const open = [...body.querySelectorAll<HTMLDetailsElement>('details[open]')].map(item => item.dataset.fairGame ?? item.dataset.fairPlayer ?? '');
  body.innerHTML = query.trim() ? searchBody(games) : games.length ? homeBody(games) : '<p class="research-empty">No upcoming games have prices yet.</p>';
  // Reopen what was open, games before the players inside them.
  for (const name of open) {
    const item = [...body.querySelectorAll<HTMLDetailsElement>('details')].find(row => (row.dataset.fairGame ?? row.dataset.fairPlayer) === name);
    if (item) { item.open = true; fill(item); }
  }
}

function fill(item: HTMLDetailsElement): void {
  const target = item.querySelector<HTMLElement>(':scope > .fair-lazy');
  if (!target || target.childElementCount) return;
  const [id, name] = (item.dataset.fairGame ?? item.dataset.fairPlayer ?? '').split(/\|(?=[^|]*$)/);
  const game = currentFairGames().find(row => row.id === (item.dataset.fairGame ?? id));
  if (!game) return;
  const player = item.dataset.fairPlayer ? game.players.find(row => plainName(row.name) === name) : null;
  target.innerHTML = player ? playerTables(game, player) : gameTables(game);
}

export function initFairPrices(onChange: () => void): void {
  const tab = document.getElementById('tab-fair');
  if (!tab) return;
  tab.addEventListener('toggle', event => {
    if (event.target instanceof HTMLDetailsElement && event.target.open) fill(event.target);
  }, true);
  tab.addEventListener('click', event => {
    const button = (event.target as HTMLElement).closest<HTMLButtonElement>('button');
    if (!button) return;
    if (button.dataset.fairSport) { sport = button.dataset.fairSport; renderFairPrices(); }
    if (button.dataset.fairSide) {
      checking = checking === button.dataset.fairSide ? '' : button.dataset.fairSide;
      typed = '';
      const top = button.getBoundingClientRect().top;
      const key = button.dataset.fairSide;
      renderFairPrices();
      // Keep the tapped price where it was, then type straight away.
      const again = [...tab.querySelectorAll<HTMLElement>('[data-fair-side]')].find(item => item.dataset.fairSide === key);
      if (again) window.scrollBy(0, again.getBoundingClientRect().top - top);
      if (checking) document.getElementById('fair-odds')?.focus({ preventScroll: true });
      else again?.focus({ preventScroll: true });
    }
    if (button.dataset.fairSign) {
      sign = button.dataset.fairSign === '+' ? '+' : '-';
      button.parentElement?.querySelectorAll('button').forEach(item => item.setAttribute('aria-pressed', String(item === button)));
      answer();
    }
  });
  tab.addEventListener('input', event => {
    const input = event.target as HTMLInputElement;
    if (input.id === 'fair-search') { query = input.value; checking = ''; renderFairPrices(); }
    if (input.id === 'fair-odds') {
      const text = input.value.trim();
      // A pasted or typed sign sets the buttons.
      if (/^[+-]/.test(text)) {
        sign = text[0] as '-' | '+';
        tab.querySelectorAll<HTMLElement>('[data-fair-sign]').forEach(item => item.setAttribute('aria-pressed', String(item.dataset.fairSign === sign)));
      }
      typed = text.replace(/[^\d]/g, '');
      if (input.value !== typed) input.value = typed;
      answer();
    }
  });
  const answer = (): void => {
    const input = document.getElementById('fair-odds') as HTMLInputElement | null;
    const target = tab.querySelector('.fair-answer');
    if (input && target) target.textContent = checkAnswer(Number(input.dataset.chance), `${sign}${typed}`);
  };
  window.setInterval(() => {
    if (document.visibilityState !== 'visible') return;
    void refreshFairPrices().then(() => {
      // Never redraw under someone who is typing a price.
      if (!checking && tab.classList.contains('active')) renderFairPrices();
      onChange();
    });
  }, REFRESH_MS);
}
