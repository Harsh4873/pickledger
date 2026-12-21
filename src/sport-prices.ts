import cfbReview from '../data/backtests/cfb_retrain.json' with { type: 'json' };
import wnbaReview from '../data/backtests/wnba_retrain.json' with { type: 'json' };
import mlbReview from '../data/backtests/mlb_retrain.json' with { type: 'json' };
import review from '../data/backtests/sport_prices.json' with { type: 'json' };
import type { Pick } from './data';

export const priceReview = review;
export type MarketReview = typeof review.markets[number];

// The frozen review admitted these two new markets. NFL sides already have
// their own panel. A future replay alone cannot enable another market.
const winnerModels = new Map([['CFB ML', 'cfb'], ['MLB ML', 'mlb_new']]);

function observedPrice(row: Pick, start: number, now?: number) {
  const { odds, probability } = row;
  const quote = String(row.market_updated_at || row.market_retrieved_at || row.market_odds_captured_at || '');
  const timestamp = Date.parse(quote);
  const timing = row.certification_timing as { trusted?: boolean; published_at?: string } | undefined;
  const published = Date.parse(timing?.published_at || '');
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
      || typeof probability !== 'number' || !(probability >= .5 && probability < 1)) return null;
  const required = odds > 0 ? 100 / (100 + odds) : -odds / (100 - odds);
  return { probability, odds, required, quote, timestamp };
}

function observedWnbaSpread(row: Pick, start: number, now?: number) {
  const price = observedPrice(row, start, now);
  const { line, side, push_probability: push, opposite_odds: opposite } = row;
  const fit = row.wnba_form as { mode: string; version: string; history_current: boolean; first: number; push: number } | undefined;
  if (!price || fit?.mode !== 'retrained' || fit.version !== 'wnba_team_form_v1' || !fit.history_current
      || row.market !== 'spread' || !row.game_id || row.game_id !== row.espn_event_id
      || row.market_updated_at !== row.market_odds_captured_at || row.price_source !== row.market_odds_provider
      || !/^espn_scoreboard:Draft ?Kings$/.test(String(row.market_odds_provider))
      || row.line_source !== 'posted_market' || row.odds_source !== 'posted_market'
      || typeof line !== 'number' || !Number.isFinite(line) || line % .5 || row.market_line !== line
      || !row.team || (side !== 'home' && side !== 'away') || row.team !== (side === 'home' ? row.home_team : row.away_team)
      || !row.pick.startsWith(row.team + ' ' + (line >= 0 ? '+' : '') + line.toFixed(1) + ' (')
      || row.selected_odds !== price.odds || typeof opposite !== 'number' || !Number.isInteger(opposite) || Math.abs(opposite) < 100
      || typeof push !== 'number' || !(push >= 0 && push < 1) || (line % 1 && push !== 0)
      || !Number.isFinite(fit.first) || !Number.isFinite(fit.push) || Math.abs(push - fit.push) > .000001
      || Math.abs(price.probability - (side === 'home' ? fit.first : 1 - fit.first)) > .000051) return null;
  const hold = price.required + (opposite > 0 ? 100 / (100 + opposite) : -opposite / (100 - opposite));
  const ev = (price.probability / price.required - 1) * (1 - push);
  if (hold < .99 || hold > 1.25 || ev <= 1e-12) return null;
  const limit = price.probability === .5 ? 101 : -(Math.ceil(100 * price.probability / (1 - price.probability) - 1e-9) - 1);
  return { ...price, ev, limit };
}

export function reviewedWnbaSpread(pick: Pick, now: number) {
  const history = wnbaReview.markets.spread.retrained;
  const start = Date.parse(pick.start_time || '');
  if (!history.passes || !wnbaReview.additional.spread.retrained.passes || pick.source !== 'WNBA Spread'
      || pick.sport !== 'WNBA' || pick.scraped || !pick.price_verified || pick.result !== 'pending'
      || !(start > now) || !['regular', 'postseason'].includes(String(pick.season_type))) return null;
  const current = observedWnbaSpread(pick, start, now);
  const first = pick.pregame_snapshot as Pick | undefined;
  if (!current || now - current.timestamp > 86_400_000 || current.timestamp > now + 300_000
      || !first || first.game_id !== pick.game_id || first.date !== pick.date || first.pick !== pick.pick
      || first.team !== pick.team || first.side !== pick.side || first.line !== pick.line || first.start_time !== pick.start_time) return null;
  const initial = observedWnbaSpread(first, start);
  if (!initial || initial.timestamp > current.timestamp) return null;
  return { pick, history, ...current };
}

function observedTotal(row: Pick, start: number, now?: number) {
  const price = observedPrice(row, start, now);
  const { line, direction, push_probability: push, opposite_odds: opposite } = row;
  const over = direction === 'over';
  if (!price || (row.mlb_form as { mode?: string })?.mode !== 'blend' || row.market !== 'totals'
      || !row.game_id || row.line_source !== 'posted_market' || row.odds_source !== 'posted_market'
      || !/^espn_scoreboard:Draft ?Kings$/.test(String(row.market_odds_provider))
      || row.market_updated_at !== row.market_odds_captured_at || row.price_source !== row.market_odds_provider
      || typeof line !== 'number' || line <= 0 || line % .5 || row.market_line !== line
      || (!over && direction !== 'under') || !row.pick.startsWith((over ? 'Over ' : 'Under ') + line + ' (')
      || row.selected_odds !== price.odds || price.odds !== (over ? row.market_over_odds : row.market_under_odds)
      || typeof opposite !== 'number' || !Number.isInteger(opposite) || Math.abs(opposite) < 100
      || opposite !== (over ? row.market_under_odds : row.market_over_odds)
      || typeof push !== 'number' || !(push >= 0 && push < 1) || (line % 1 && push !== 0)) return null;
  const hold = price.required + (opposite > 0 ? 100 / (100 + opposite) : -opposite / (100 - opposite));
  const ev = (price.probability / price.required - 1) * (1 - push);
  if (hold < .99 || hold > 1.25 || price.odds < -125 || ev < .05 - 1e-12) return null;
  const maxCost = price.probability / (1 + .05 / (1 - push));
  const limit = maxCost >= .5 ? -Math.min(125, Math.floor(100 * maxCost / (1 - maxCost) + 1e-9))
    : Math.ceil(100 * (1 - maxCost) / maxCost - 1e-9);
  return { ...price, limit, ev };
}

export function reviewedMlbTotal(pick: Pick, now: number) {
  const history = mlbReview.markets.totals.blend;
  const start = Date.parse(pick.start_time || '');
  if (!history.passes || pick.source !== 'MLB Total' || pick.sport !== 'MLB' || pick.scraped
      || !pick.price_verified || pick.result !== 'pending' || !(start > now) || pick.season_type !== 'regular') return null;
  const current = observedTotal(pick, start, now);
  const first = pick.pregame_snapshot as Pick | undefined;
  if (!current || now - current.timestamp > 86_400_000 || current.timestamp > now + 300_000
      || !first || first.game_id !== pick.game_id || first.date !== pick.date || first.pick !== pick.pick
      || first.line !== pick.line || first.direction !== pick.direction || first.start_time !== pick.start_time) return null;
  const initial = observedTotal(first, start);
  if (!initial || initial.timestamp > current.timestamp) return null;
  return { pick, history, ...current };
}

function observedWinner(row: Pick, start: number, now?: number) {
  const price = observedPrice(row, start, now);
  if (row.cfb_form) {
    const fit = row.cfb_form as { version: string; mode: string; previous: number; history_current: boolean };
    const opposite = row.opposite_odds;
    if (!price || fit.version !== 'cfb_form_v3' || fit.mode !== 'previous' || !fit.history_current
        || !row.game_id || row.game_id !== row.espn_event_id || !['home', 'away'].includes(String(row.side))
        || !/^espn_scoreboard:Draft ?Kings$/.test(String(row.market_odds_provider))
        || row.price_source !== row.market_odds_provider || row.market_updated_at !== row.market_odds_captured_at
        || row.selected_odds !== price.odds || typeof opposite !== 'number' || !Number.isInteger(opposite) || Math.abs(opposite) < 100
        || !Number.isFinite(fit.previous) || Math.abs(price.probability - (row.side === 'home' ? fit.previous : 1 - fit.previous)) > .000001) return null;
    const hold = price.required + (opposite > 0 ? 100 / (100 + opposite) : -opposite / (100 - opposite));
    if (hold < .99 || hold > 1.25) return null;
  }
  if (!price || price.probability <= .5 || !['h2h', 'moneyline'].includes(row.market || String(row.market_type))
      || (row.mlb_form && (row.mlb_form as { mode?: string }).mode !== 'previous')
      || !row.team || !row.pick?.startsWith(row.team + ' ML')
      || (row.side && row.team !== (row.side === 'home' ? row.home_team : row.away_team))) return null;
  const { probability, required } = price;
  if (probability - required <= 1e-12) return null;
  // Strictly above break-even, even when the exact fair price is an integer.
  const limit = -(Math.ceil(100 * probability / (1 - probability) - 1e-9) - 1);
  return { ...price, limit, ev: probability / required - 1 };
}

export function reviewedWinner(pick: Pick, now: number) {
  const model = winnerModels.get(pick.source);
  if (!model || pick.scraped || pick.sport !== pick.source.split(' ')[0] || pick.result !== 'pending'
      || !pick.price_verified
      || /^(pre|preseason|exhibition)$/i.test(String(pick.season_type))) return null;
  const history = pick.cfb_form ? cfbReview.markets.h2h.anchored.previous : pick.mlb_form ? mlbReview.markets.h2h.previous : review.markets.find(m => m.model === model && m.market === 'h2h' && m.passes);
  const start = Date.parse(pick.start_time || '');
  if (!history?.passes || !(start > now)) return null;
  const current = observedWinner(pick, start, now);
  if (!current || now - current.timestamp > 86_400_000 || current.timestamp - now > 300_000) return null;
  // A price move cannot create a retrospective winner or resurrect a switched team.
  const first = pick.pregame_snapshot as Pick | undefined;
  if (!first || Boolean(first.cfb_form) !== Boolean(pick.cfb_form)
      || (pick.cfb_form && first.start_time !== pick.start_time) || first.team !== pick.team || first.pick !== pick.pick || first.date !== pick.date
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
