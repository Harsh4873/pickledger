/**
 * One side a game. The lists on this site each have their own view of the same game, so betting from two of them could
 * mean backing both teams. The strongest list's side stands, and no other list offers the opposite one.
 */
import { plainName, sameTeam, statName, type PickToPrice } from './fair-prices';
import { findTeam } from './teams';

export interface Claim {
  sport: string;
  away: string;
  home: string;
  /** What it settles on: "side" for who wins or covers, "total", or one player's stat. */
  about: string;
  /** The team it backs, or "over" or "under". */
  side: string;
  title: string;
}

/** A side that stands, and the list it came from. */
export interface Taken extends Claim { from: string }

/** The side a pick backs, or null when it isn't a side anyone could be on the other end of. */
export function claimOf(pick: PickToPrice): Claim | null {
  const text = pick.selection.replace(/[()]/g, ' ').trim();
  const row = { sport: pick.sport, away: pick.away, home: pick.home, title: pick.selection.trim() };
  if (pick.player || pick.family === 'total') {
    const side = /\bover\b/i.test(text) || (pick.player && /\d\+/.test(text)) ? 'over' : /\bunder\b/i.test(text) ? 'under' : '';
    const about = pick.player ? `${plainName(pick.player)}|${statName(pick.stat)}` : 'total';
    return side ? { ...row, about, side } : null;
  }
  if (pick.family !== 'moneyline' && pick.family !== 'spread') return null;
  const words = ` ${plainName(text)} `;
  const backs = (label: string): boolean => {
    const team = findTeam(pick.sport, label);
    return [label, team?.name, team?.nickname, team?.abbr].some(name => name && words.includes(` ${plainName(name)} `));
  };
  const home = backs(pick.home);
  return home === backs(pick.away) ? null : { ...row, about: 'side', side: home ? pick.home : pick.away };
}

function sameGame(a: Claim, b: Claim): boolean {
  const same = (left: string, right: string): boolean => sameTeam(a.sport, left, right);
  // One feed puts the home team first.
  return a.sport === b.sport && ((same(a.home, b.home) && same(a.away, b.away)) || (same(a.home, b.away) && same(a.away, b.home)));
}

function agrees(a: Claim, b: Claim): boolean {
  return a.about === 'side' ? sameTeam(a.sport, a.side, b.side) : a.side === b.side;
}

export function opposite(a: Claim, b: Claim): boolean {
  return a.about === b.about && sameGame(a, b) && !agrees(a, b);
}

export interface SideBook {
  /** The standing pick on the other side of this one, if there is one. */
  against(claim: Claim | null): Taken | null;
  /** Stands behind a side unless a stronger list already has the other one, and then returns that list's pick. */
  take(claim: Claim | null, from: string): Taken | null;
}

export function sideBook(): SideBook {
  const taken: Taken[] = [];
  const against = (claim: Claim | null): Taken | null => (claim && taken.find(row => opposite(row, claim))) || null;
  return {
    against,
    take(claim, from) {
      const other = against(claim);
      if (claim && !other && !taken.some(row => row.about === claim.about && sameGame(row, claim))) taken.push({ ...claim, from });
      return other;
    },
  };
}

/** "Left out Bengals ML because Simulator has Colts +8.5." */
export function leftOutText(rows: ReadonlyArray<{ title: string; by: Taken }>): string {
  if (!rows.length) return '';
  const text = rows.map(({ title, by }) => `${title} because ${by.from} has ${by.title}`);
  return `Left out ${text.join(', and ')}. We only back one side of a game.`;
}
