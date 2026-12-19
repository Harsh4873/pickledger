import review from '../data/backtests/sport_prices.json' with { type: 'json' };
import type { Pick } from './data';

export const priceReview = review;
export type MarketReview = typeof review.markets[number];

// The frozen review admitted these two new markets. NFL sides already have
// their own panel. A future replay alone cannot enable another market.
const winnerModels = new Map([['CFB ML', 'cfb'], ['MLB ML', 'mlb_new']]);

function observedWinner(row: Pick, start: number, now?: number) {
  const { odds, probability } = row;
  const quote = String(row.market_updated_at || row.market_retrieved_at || row.market_odds_captured_at || '');
  const timestamp = Date.parse(quote);
  const timing = row.certification_timing as { trusted?: boolean; published_at?: string } | undefined;
  const published = Date.parse(timing?.published_at || '');
  if (!['h2h', 'moneyline'].includes(row.market || String(row.market_type))) return null;
  const provenance = [row.pricing_type, row.odds_source, row.price_source, row.line_source].join(' ');
  // Closing-line captures can update the current sportsbook quote without
  // changing the certified forecast clock. The first offer stays immutable.
  const refreshed = now != null && row.market_updated_at === row.market_odds_captured_at
    && row.market_updated_at === quote && row.selected_odds === odds
    && row.price_source === row.market_odds_provider && /^espn_scoreboard:./.test(String(row.price_source));
  if (row.market_priced !== true || !timing?.trusted || !(published < start && timestamp < start)
      || (now != null && published > now + 300_000)
      || published - timestamp > 86_400_000 || (timestamp - published > 300_000 && !refreshed)
      || (row.market_odds_captured_at && Date.parse(String(row.market_odds_captured_at)) !== timestamp)
      || !row.odds_source || /assumed|synthetic|proxy|default|unknown|fallback|estimated/i.test(provenance)
      || !Number.isInteger(odds) || Math.abs(odds) < 100 || (row.selected_odds != null && row.selected_odds !== odds)
      || typeof probability !== 'number' || !(probability > .5 && probability < 1)
      || !row.team || !row.pick?.startsWith(row.team + ' ML')
      || (row.side && row.team !== (row.side === 'home' ? row.home_team : row.away_team))) return null;
  const required = odds > 0 ? 100 / (100 + odds) : -odds / (100 - odds);
  if (probability - required <= 1e-12) return null;
  // Strictly above break-even, even when the exact fair price is an integer.
  const limit = -(Math.ceil(100 * probability / (1 - probability) - 1e-9) - 1);
  return { probability, odds, required, quote, timestamp, limit, ev: probability / required - 1 };
}

export function reviewedWinner(pick: Pick, now: number) {
  const model = winnerModels.get(pick.source);
  if (!model || pick.scraped || pick.sport !== pick.source.split(' ')[0] || pick.result !== 'pending'
      || !pick.price_verified
      || /^(pre|preseason|exhibition)$/i.test(String(pick.season_type))) return null;
  const history = review.markets.find(m => m.model === model && m.market === 'h2h' && m.passes);
  const start = Date.parse(pick.start_time || '');
  if (!history || !(start > now)) return null;
  const current = observedWinner(pick, start, now);
  if (!current || now - current.timestamp > 86_400_000 || current.timestamp - now > 300_000) return null;
  // A price move cannot create a retrospective winner or resurrect a switched team.
  const first = pick.pregame_snapshot as Pick | undefined;
  if (!first || first.team !== pick.team || first.pick !== pick.pick || first.date !== pick.date
      || first.game_id !== pick.game_id || first.sport !== pick.sport || first.side !== pick.side) return null;
  const initial = observedWinner(first, start);
  if (!initial || initial.timestamp > current.timestamp) return null;
  return { pick, history, ...current };
}

const labels: Record<string, string> = {
  h2h: 'Moneyline', moneyline: 'Moneyline', tennis_moneyline: 'Moneyline', spread: 'Spread',
  total: 'Game total', totals: 'Game total', team_total: 'Team total', f5_side: 'First five side',
  f5_total: 'First five total', no_run_inning: 'Scoreless inning', rbis: 'RBIs',
  hits_runs_rbis: 'Hits + runs + RBIs', points_rebounds: 'Points + rebounds', points_assists: 'Points + assists',
};

export function marketLabel(row: MarketReview): string {
  const prefix = row.model === 'nba_playoffs' ? 'Playoffs · ' : row.model === 'nba_summer' ? 'Summer · '
    : row.model.endsWith('_player_props') || row.model === 'nhl' ? 'Player · ' : '';
  return prefix + (labels[row.market] || row.market.replaceAll('_', ' ').replace(/^./, c => c.toUpperCase()));
}

export function reviewStatus(m: MarketReview): string {
  if (!m.settled) return 'No verified sample';
  if (!m.selected) return 'No qualifying prices';
  if (m.passes) return 'Research shortlist';
  if (m.net <= 0) return 'No profit';
  if (m.selected < 30 || m.days < 8) return 'Small sample';
  if (m.early <= 0 || m.late <= 0) return 'Uneven results';
  if (m.worse <= 0) return 'Price sensitive';
  return 'One day drove profit';
}
