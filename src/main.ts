import cfbFitReview from '../data/backtests/cfb_retrain.json' with { type: 'json' };
import wnbaFitReview from '../data/backtests/wnba_retrain.json' with { type: 'json' };
import { fetchJsonWithTimeout } from './http';
import { isSimulatorProp, simulatorGradeNote, simulatorRecord, simulatorSport, type SimulatorLedger, type SimulatorPick } from './simulator-research';
import { accentColor, findTeam, gameTeams, headshotUrl, pickedTeam, teamInitials, type TeamInfo } from './teams';
import mlbFitReview from '../data/backtests/mlb_retrain.json' with { type: 'json' };
import nhlFitReview from '../data/backtests/nhl_retrain.json' with { type: 'json' };
import nflFitReview from '../data/backtests/nfl_retrain.json' with { type: 'json' };
import nbaFitReview from '../data/backtests/nba_margin.json' with { type: 'json' };
import { marketLabel, priceReview, reviewedMlbTotal, reviewedWinner, reviewedWnbaSpread, reviewStatus, type MarketReview } from './sport-prices';
import { initModelBacktests } from './backtests';
import { betValue, fairForPick, fairOdds, fairSides, gameTitle, goodNow, priceWord, signedOdds, valueText, type FairSide, type PickToPrice } from './fair-prices';
import { currentFairGames, initFairPrices, nightlyBacking, nightlySections, refreshFairPrices, renderFairPrices, setCrossed } from './fair-page';
import { claimOf, leftOutText, sideBook, type Claim, type Taken } from './one-side';
import { gradeablePickText } from './grading';
import { initMobileMode, initPickMode, initSettingsUI, initTheme, type PickMode } from './settings';
import {
  getAllPicks,
  getTeamPicks,
  getPickRevision,
  getResearchPicks,
  getSourceStatuses,
  getHideScrapedPicks,
  setHideScrapedPicks,
  initHideScrapedPicks,
  getHideTennisPicks,
  setHideTennisPicks,
  initHideTennisPicks,
  getCacheStatus,
  didLatestCacheLoad,
  getPlayerSourceStatuses,
  isPickHistoryLoading,
  isPickHistoryIncomplete,
  getParlayCardsPayload,
  getParlayCardPayloads,
  getProfitDeskPayload,
  loadAllData,
  setPickMode as setDataPickMode,
  setLocalGameTime,
  setLocalResult,
  type ParlayCard,
  type ParlayCardsPayload,
  type ParlayRanking,
  type TrackResearchBlock,
  type TrackResearchCard,
  type TrackResearchLeg,
  type TrackResearchShapeId,
  type Pick,
  type PickResult,
  type ProfitDeskBlocker,
  type ProfitDeskCandidate,
  type ProfitDeskModeSummary,
  type ProfitDeskPayload,
  type ProfitDeskResearchRow,
} from './data';
import {
  LEGACY_RECORD_SOURCES,
  MLB_INNING_RANKING_START_DATE,
  MLB_TEAM_CONSENSUS_SOURCES,
  PLAYER_PROP_RANKING_START_DATE,
  TEAM_RANKING_START_DATE,
  WNBA_RESET_SOURCES,
  dailyResearchPool,
  isTeamRankingWindowPick,
  rankingDecisionMatches,
  rankingScopedPicks as applyRankingScope,
  rankingSportName,
  type RankingDecisionFilter as SharedRankingDecisionFilter,
} from './rankings';

type Stats = {
  total: number;
  wins: number;
  losses: number;
  pushes: number;
  pending: number;
  net: number;
  risk: number;
  priced: number;
  winRate: number | null;
  roi: number | null;
};

type HomeScoreInfo = {
  eventId: string;
  sport: string;
  tone: 'pregame' | 'live' | 'final' | 'delayed';
  text: string;
  startTime: string;
};

type TrendSignalGroup = {
  key: string;
  label: string;
  picks: Pick[];
  matching: boolean;
  pass: boolean;
};

type DailySourceForm = {
  source: string;
  recentStats: Stats;
  lastStats: Stats;
  recentDates: string[];
  todayCalls: Pick[];
  score: number;
};

type WeekdaySourceForm = {
  source: string;
  stats: Stats;
  decided: number;
  todayCalls: Pick[];
  score: number;
};

type DailyView = 'featured' | 'picks' | 'consensus' | 'sources' | 'research' | 'dayform' | 'fade';
type ProfitView = 'card' | 'watchlist' | 'research' | 'method';
type ParlayView = string;
type DailySort = 'time' | 'percentage';
type ResultMode = 'pending' | 'all' | 'settled';
type ViewOption<Key extends string> = {
  key: Key;
  label: string;
  count: number;
  description: string;
};
type DailyViewOption = ViewOption<DailyView>;
type ParlayViewOption = ViewOption<ParlayView>;

type DailyPickGroup = {
  key: string;
  picks: Pick[];
  primary: Pick;
  tags: string[];
  score: number;
};

type DailyFilterKey = DailyView;
type DailyFilterLedgerRow = {
  key: DailyFilterKey;
  label: string;
  wins: number;
  losses: number;
  pushes: number;
  pending: number;
  decided: number;
  winRate: number | null;
  dates: number;
};

type DailyFilterBuckets = Record<DailyFilterKey, Pick[]>;
type DailyCache = {
  signature: string;
  index: ReturnType<typeof indexDailyPicks>;
  buckets?: DailyFilterBuckets;
  running?: boolean;
};

const DAILY_FILTER_LEDGER_KEY = 'pickledger_bestbets_filter_ledger_v4';
// How many in-house sit-outs the Research board surfaces per slate.
const RESEARCH_PASS_LEADERS = 8;

const ESPN_ENDPOINTS: Record<string, [string, string]> = {
  MLB: ['baseball', 'mlb'],
  NBA: ['basketball', 'nba'],
  'NBA SUMMER': ['basketball', 'nba-summer'],
  WNBA: ['basketball', 'wnba'],
  NFL: ['football', 'nfl'],
  CFB: ['football', 'college-football'],
  'FIFA WC': ['soccer', 'fifa.world'],
  'MLS': ['soccer', 'usa.1'],
  NHL: ['hockey', 'nhl'],
};

const activeFilters = new Set<string>();
// Rankings carries its own scope, independent of the Home board filters: the
// two views answer different questions and sharing one Set made every Home
// tag silently rewrite the leaderboard.
const rankingSportFilters = new Set<string>();
const rankingSourceFilters = new Set<string>();
type HomeDecisionFilter = 'ALL' | 'BET' | 'LEAN' | 'PASS';
type RankingDecisionFilter = SharedRankingDecisionFilter;
type DailyDecisionFilter = 'ALL' | RankingDecisionFilter;
const HOME_DECISION_FILTERS: HomeDecisionFilter[] = ['ALL', 'BET', 'LEAN', 'PASS'];
const RANKING_DECISION_FILTERS: RankingDecisionFilter[] = ['STAKED', 'BET', 'LEAN', 'PASS'];
const DAILY_DECISION_FILTERS: DailyDecisionFilter[] = ['ALL', 'STAKED', 'BET', 'LEAN', 'PASS'];
const RESEARCH_DECISION_FILTERS: RankingDecisionFilter[] = ['STAKED', 'BET', 'LEAN', 'PASS'];
let homeDecisionFilter: HomeDecisionFilter = 'ALL';
let rankingDecisionFilter: RankingDecisionFilter = 'STAKED';
let researchDecisionFilter: RankingDecisionFilter = 'STAKED';
let dailyDecisionFilter: DailyDecisionFilter = 'ALL';
let activePickMode: PickMode = 'team';
let homeMode: ResultMode = 'pending';
let dailyView: DailyView = 'featured';
let filterLedgerCache: DailyCache | null = null;
let profitView: ProfitView = 'card';
let profitDeskSport = 'ALL';
let parlayView: ParlayView = 'all';
let parlayResultMode: ResultMode = 'pending';
let dailySort: DailySort = 'time';
let selectedDate = '';
let followCentralToday = true;
let calendarMonth = '';
let calendarOpen = false;
let dailyCalendarOpen = false;
let profitCalendarOpen = false;
let parlayCalendarOpen = false;
let filterMoreOpen = false;
let sourceStatusOpen = false;
let refreshInFlight = false;
const homeScores = new Map<string, HomeScoreInfo>();
const homeScoreFetches = new Map<string, number>();
const expandedSourceKeys = new Set<string>();
const expandedResearchPickKeys = new Set<string>();
let homeScoreRefreshKey = '';
let latestPicksUpdatedAt = '';
const HOME_SCORE_TTL_MS = 45_000;
const DISPLAY_TIME_ZONE = 'America/Chicago';
const AUTO_REFRESH_MS = 5 * 60_000;
const PRIMARY_FILTERS = ['ALL', 'NFL', 'CFB', 'MLB', 'NBA', 'WNBA', 'MLS', 'NHL', 'TENNIS'];
let lastCentralDate = '';

function escapeHtml(value: unknown): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function calendarDateKey(date: Date): string {
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`;
}

function centralDateKey(date = new Date()): string {
  const parts = new Intl.DateTimeFormat('en-US', {
    timeZone: DISPLAY_TIME_ZONE,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).formatToParts(date);
  const values = Object.fromEntries(parts.map(part => [part.type, part.value]));
  return `${values.year}-${values.month}-${values.day}`;
}

function parseDateKey(value: string): Date | null {
  const match = String(value || '').match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!match) return null;
  const date = new Date(Number(match[1]), Number(match[2]) - 1, Number(match[3]));
  return Number.isNaN(date.getTime()) ? null : date;
}

function pickDateKey(pick: Pick): string {
  const raw = String(pick.date || '').trim();
  if (/^\d{4}-\d{2}-\d{2}$/.test(raw)) return raw;
  const parsed = new Date(raw);
  return Number.isNaN(parsed.getTime()) ? '' : centralDateKey(parsed);
}

function dateLabel(key: string, long = false): string {
  const date = parseDateKey(key);
  if (!date) return key;
  return date.toLocaleDateString('en-US', long
    ? { weekday: 'long', month: 'long', day: 'numeric' }
    : { month: 'short', day: 'numeric' });
}

function formatStart(value: unknown): string {
  const date = new Date(String(value || ''));
  if (Number.isNaN(date.getTime())) return 'TBD';
  return date.toLocaleTimeString('en-US', {
    timeZone: DISPLAY_TIME_ZONE,
    hour: 'numeric',
    minute: '2-digit',
    timeZoneName: 'short',
  });
}

function formatOdds(pick: Pick): string {
  if ((pick.cfb_form || pick.mlb_form || pick.wnba_form) && pick.line_source === 'reference') return 'Reference line';
  if (pick.odds != null) return pick.odds > 0 ? `+${pick.odds}` : String(pick.odds);
  const probability = Number(pick.probability);
  return Number.isFinite(probability)
    ? `${Math.round((probability <= 1 ? probability * 100 : probability))}%`
    : '';
}

function detailValues(value: unknown): string[] {
  if (Array.isArray(value)) return value.flatMap(detailValues);
  if (value == null || value === '') return [];
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>;
    return detailValues(record.reason || record.factor || record.label || record.name);
  }
  return [String(value).trim()].filter(Boolean);
}

function consensusModelLabels(pick: Pick): string[] {
  const raw = pick.consensus_models;
  if (Array.isArray(raw)) {
    return raw.map(value => String(value || '').trim()).filter(Boolean);
  }
  const count = Number(pick.consensus_model_count);
  return Number.isFinite(count) && count > 0 ? [`${count} model consensus`] : [];
}

function consensusApplicableModelLabels(pick: Pick): string[] {
  for (const field of ['consensus_applicable_models', 'consensus_record_models']) {
    const raw = pick[field];
    if (Array.isArray(raw)) {
      const labels = raw.map(value => String(value || '').trim()).filter(Boolean);
      if (labels.length) return labels;
    }
  }
  const sportPrefix = String(pick.sport || '').trim().toLowerCase();
  const labels = consensusModelLabels(pick);
  if (!sportPrefix) return labels;
  const applicable = labels.filter(label => label.toLowerCase().startsWith(`${sportPrefix}_`));
  return applicable.length ? applicable : labels;
}

function consensusModelName(label: string): string {
  return label.split(':', 1)[0].replace(/_/g, ' ').trim().toUpperCase();
}

function playerRankingNames(pick: Pick): string[] {
  return [sourceName(pick)];
}

function rankingBucketNames(pick: Pick): string[] {
  return activePickMode === 'player' ? playerRankingNames(pick) : [sourceName(pick)];
}

function picksForRankingBucket(picks: Pick[], bucketName: string): Pick[] {
  return uniquePlayerRankingPicks(picks.filter(pick => rankingBucketNames(pick).includes(bucketName)));
}

function addPickToRankingBuckets(buckets: Map<string, Pick[]>, pick: Pick): void {
  rankingBucketNames(pick).forEach(name => {
    const bucket = buckets.get(name);
    if (bucket) bucket.push(pick);
    else buckets.set(name, [pick]);
  });
}

function consensusModelPanelHtml(pick: Pick): string {
  const models = consensusModelLabels(pick);
  if (!models.length) return '';
  return `<p><strong>${countOf(models.length, 'models')} agree.</strong> ${escapeHtml(listWords(models.map(consensusModelName)))}.</p>`;
}

function formatPlayerMeasure(value: unknown, percent = false): string {
  if (value == null || value === '') return '';
  const number = Number(value);
  if (!Number.isFinite(number)) return String(value);
  if (percent) {
    const percentage = Math.abs(number) <= 1 ? number * 100 : number;
    return `${Number(percentage.toFixed(1))}%`;
  }
  return String(Number(number.toFixed(2)));
}

function pickExpandableDetails(pick: Pick): { reason: string; factors: string[] } {
  const factors = detailValues(pick.key_factors);
  const probability = pickProbability(pick);
  const isSpread = pick.sport === 'NFL' && pick.market === 'spread';
  if (isSpread && typeof pick.model_margin_residual === 'number') {
    factors.push(`Projected cover margin ${Math.abs(pick.model_margin_residual).toFixed(1)} points`);
  }
  if (pick.sport === 'NBA' && typeof pick.margin_probability === 'number') {
    const fit = pick.nba_margin_fit as { games: number; through: string; rest: number; home_margin: number } | undefined;
    if (fit && Number.isFinite(fit.home_margin) && Number.isFinite(fit.rest)) {
      factors.push(`Team ratings trained on ${fit.games} games through ${dateLabel(fit.through)}`,
        `Home margin before Simulator ${fit.home_margin.toFixed(1)} points`,
        `Back-to-back adjustment for home team ${fit.rest.toFixed(1)} points`);
    }
    factors.push(`Margin alone ${formatProbabilityValue(pick.margin_probability)}`);
    if (typeof pick.predicted_spread === 'number') factors.push(`Projected win margin ${pick.predicted_spread.toFixed(1)} points`);
  }
  if (pick.sport === 'CFB' && pick.cfb_form) {
    const fit = pick.cfb_form as { first: number; previous: number | null; mode: string; push: number; history_current: boolean };
    const first = pick.market === 'totals' ? pick.direction === 'over' : pick.side === 'home';
    const selected = (p: number) => formatProbabilityValue(first ? p : 1 - p);
    factors.push(`Retrained estimate for this pick · ${selected(fit.first)}`,
      `Home margin ${formatPlayerMeasure(pick.model_margin)} · Projected total ${formatPlayerMeasure(pick.model_total)}`);
    if (fit.previous != null) factors.push(`Previous model shown · ${selected(fit.previous)}`);
    if (fit.mode === 'blend') factors.push('Equal weight on the retrained forecast and the market after removing the bookmaker margin');
    if (fit.push > 0) factors.push(`Push ${formatProbabilityValue(fit.push)} · Win percentages exclude pushes`);
    if (pick.line_source === 'reference') factors.push('Reference line for grading only · No sportsbook price');
    if (!fit.history_current) factors.push('Recent scores unavailable · Tracking only');
  }
  if (pick.sport === 'WNBA' && pick.wnba_form) {
    const fit = pick.wnba_form as { first: number; previous: number | null; mode: string; push: number; home_margin: number; history_current: boolean };
    const first = pick.market === 'totals' ? pick.direction === 'over' : pick.side === 'home';
    const selected = (p: number) => formatProbabilityValue(first ? p : 1 - p);
    factors.push(`Retrained estimate for this pick · ${selected(fit.first)}`,
      `Home margin ${fit.home_margin.toFixed(1)} · Projected total ${formatPlayerMeasure(pick.projected_total)}`);
    if (fit.previous != null) factors.push(`Previous unadjusted estimate · ${selected(fit.previous)}`);
    if (fit.mode === 'previous') factors.push('Previous winner shown');
    if (fit.mode === 'blend') factors.push('Equal weight on the new forecast and market probability after removing the bookmaker margin');
    if (fit.push > 0) factors.push(`Push ${formatProbabilityValue(fit.push)} · Win percentages exclude pushes`);
    if (!fit.history_current) factors.push('Recent scores unavailable · Tracking only');
  }
  if (pick.sport === 'MLB' && pick.mlb_form) {
    const fit = pick.mlb_form as { first: number; previous: number | null; previous_first: boolean; push: number; mode: string };
    const first = pick.direction ? pick.direction === 'over' : pick.side === 'home';
    const previous = fit.previous == null ? '' : 'Previous ' + formatProbabilityValue(first === fit.previous_first ? fit.previous : 1 - fit.previous) + ' · ';
    factors.push(`This selection · ${previous}Retrained ${formatProbabilityValue(first ? fit.first : 1 - fit.first)}`,
      fit.mode === 'blend' ? 'Equal blend at this line' : fit.mode === 'previous' ? 'Previous model shown' : 'Retrained model shown');
    if (fit.push > 0) factors.push(`Push ${formatProbabilityValue(fit.push)} · Win percentages exclude pushes`);
  }
  if (pick.sport === 'NHL' && pick.nhl_forecasts) {
    const comparison = pick.nhl_forecasts as { previous: number[]; retrained: number[] };
    const first = pick.direction ? pick.direction === 'over' : pick.side === 'home';
    const selected = ([p, push]: number[]) => formatProbabilityValue(first ? p : 1 - p - push);
    if (Array.isArray(comparison.previous) && Array.isArray(comparison.retrained)) {
      factors.push(`This selection · Previous ${selected(comparison.previous)} · Retrained ${selected(comparison.retrained)}`,
        pick.market === 'team_total' ? 'Retrained forecast · Tracking only' : 'Previous forecast shown · Retrained model in testing');
    }
  }
  const isPuckLine = pick.source === 'NHL Spread' && pick.puck_line_price != null;
  if (isPuckLine && typeof pick.poisson_probability === 'number') {
    factors.push(`Team ratings alone ${formatProbabilityValue(pick.poisson_probability)}`);
  }
  if (pick.sport === 'NHL' && pick.total_price) {
    const offer = nhlTotalOffer(pick);
    if (offer) factors.push(
      `Win${offer.push ? ' excluding pushes' : ''} ${formatProbabilityValue(offer.probability)}`,
      `Break-even ${formatProbabilityValue(offer.required)}`,
      `Estimated EV ${formatEvValue(offer.ev)}${pick.market === 'team_total' ? ' · Tracking only' : ''}`,
    );
  }
  const isNhlWinner = pick.source === 'NHL ML' && pick.moneyline_price != null;
  if ((isSpread || isPuckLine || isNhlWinner || typeof pick.margin_probability === 'number') && probability != null) {
    const fair = pick.market_no_vig_selected_probability ?? pick.market_probability;
    if (typeof fair === 'number') factors.push(`Market without vig ${formatProbabilityValue(fair)}`);
    if (pick.price_verified && pick.odds && Math.abs(pick.odds) >= 100) {
      const required = pick.odds > 0 ? 100 / (pick.odds + 100) : pick.odds / (pick.odds - 100);
      const difference = 100 * (probability - required);
      factors.push(`Break-even ${formatProbabilityValue(required)}`,
        `${difference > 0 ? '+' : ''}${difference.toFixed(1)} percentage points vs price`);
    }
  }
  return {
    reason: detailValues(pick.reason ?? pick.rationale)[0] || '',
    factors,
  };
}

function researchDetailsHtml(pick: Pick, expanded: boolean): string {
  const kellyUnits = pick.kelly_units ?? pick.recommended_units;
  const fullKelly = formatPlayerMeasure(pick.full_kelly, true);
  const quarterKelly = formatPlayerMeasure(pick.quarter_kelly, true);
  const kellyText = kellyUnits != null
    ? `${formatPlayerMeasure(kellyUnits)}u`
    : formatPlayerMeasure(pick.kelly, true);
  const confidence = formatPlayerMeasure(pick.confidence, true);
  const { reason, factors } = pickExpandableDetails(pick);
  const isPlayer = activePickMode === 'player';
  const modelPanel = isPlayer ? consensusModelPanelHtml(pick) : '';
  if (!reason && !factors.length && !modelPanel) return '';
  // Kelly is a stake-sizing formula; quarter Kelly is the cautious version.
  const sizing = isPlayer ? [
    quarterKelly ? `Quarter Kelly stake ${quarterKelly}` : '',
    fullKelly ? `full Kelly ${fullKelly}` : '',
    !quarterKelly && !fullKelly && kellyText ? `Kelly stake ${kellyText}` : '',
    confidence ? `confidence ${confidence}` : '',
  ].filter(Boolean).join(', ') : '';
  return `<div class="home-player-details">
    <div class="home-player-expand-control"><span data-player-expand-label>${expanded ? 'Hide details' : 'Details'}</span></div>
    <div class="home-player-extra">
      ${reason ? `<p class="home-player-reason">${escapeHtml(reason)}</p>` : ''}
      ${modelPanel}
      ${factors.length ? `<ul class="home-player-factors">${factors.map(factor => `<li>${escapeHtml(factor)}</li>`).join('')}</ul>` : ''}
      ${sizing ? `<p>${escapeHtml(sizing)}.</p>` : ''}
    </div>
  </div>`;
}

function sourceName(pick: Pick): string {
  return String(pick.source || 'Unknown').trim();
}

function playerRankingEpoch(pick: Pick): string {
  return String(pick.ml_rank_epoch || pick.ranking_epoch || pick.model_epoch || '').trim();
}

function playerRankingPickIdentity(pick: Pick): string {
  return [
    // External prop feeds rank per-source; without this, two external
    // sources (or an external source vs an in-house ml_rank'd pick) on the
    // same market would erase each other from rankings.
    pick.external_player_feed === true ? sourceName(pick) : '',
    pick.sport,
    pickDateKey(pick),
    pick.game_id || pick.event_id || gameName(pick),
    pick.player_id || pick.market_athlete_id || pick.player_name || pick.player,
    pick.stat_key || pick.market_type || pick.market,
    pick.selection || pick.pick,
    pick.line ?? pick.market_line ?? '',
  ].map(value => String(value ?? '').trim().toLowerCase()).join('::');
}

function uniquePlayerRankingPicks(picks: Pick[]): Pick[] {
  if (activePickMode !== 'player') return picks;
  const byMarket = new Map<string, Pick>();
  picks.forEach(pick => {
    const key = playerRankingPickIdentity(pick);
    const current = byMarket.get(key);
    if (!current || (playerModelRank(pick) ?? 9999) < (playerModelRank(current) ?? 9999)) {
      byMarket.set(key, pick);
    }
  });
  return [...byMarket.values()];
}

function isSettledPick(pick: Pick): boolean {
  return pick.result !== 'pending';
}

function isDecidedPick(pick: Pick): boolean {
  return pick.result === 'win' || pick.result === 'loss';
}

function isUnsupportedPendingPick(pick: Pick): boolean {
  return pick.result === 'pending' && pick.grade_supported === false;
}

function isOpenPick(pick: Pick): boolean {
  return pick.result === 'pending' && !isUnsupportedPendingPick(pick) && isPostedDecision(pick);
}

function isBestBetsWindowPick(pick: Pick): boolean {
  if (activePickMode === 'player') return pickDateKey(pick) >= PLAYER_PROP_RANKING_START_DATE;
  return isTeamRankingWindowPick(pick);
}

// Source calls view: every BET or LEAN a model or feed actually called,
// including the ones the staking gate held at 0u, re-scored at one unit at
// the listed price. Display only; the posted decision and stake never change.
let rankingCallsView = true;

function americanPayout(odds: number): number {
  return odds > 0 ? odds / 100 : 100 / Math.abs(odds);
}

function originalCallDecision(pick: Pick): string {
  const posted = dailyDecision(pick);
  if (posted === 'BET' || posted === 'LEAN') return posted;
  const held = String(pick.source_decision || pick.shadow_decision || '').trim().toUpperCase();
  return held === 'BET' || held === 'LEAN' ? held : '';
}

function paperCall(pick: Pick): Pick | null {
  const decision = originalCallDecision(pick);
  if (!decision) return null;
  const odds = Number(pick.odds);
  const priced = Number.isFinite(odds) && odds !== 0;
  const pl = !priced ? 0
    : pick.result === 'win' ? Number(americanPayout(odds).toFixed(4))
      : pick.result === 'loss' ? -1 : 0;
  return { ...pick, decision, units: 1, pl, price_verified: priced, paper_call: true };
}

function rankingViewPicks(picks: Pick[]): Pick[] {
  if (!rankingCallsView) return rankingComparablePicks(picks);
  const pool = activePickMode === 'team' ? [...picks, ...getResearchPicks()] : picks;
  const seen = new Set<string>();
  return rankingComparablePicks(pool)
    .filter(pick => (seen.has(pick.id) ? false : (seen.add(pick.id), true)))
    .map(paperCall)
    .filter((pick): pick is Pick => pick !== null);
}

function setRankingCallsView(on: boolean): void {
  rankingCallsView = on;
  renderRankings();
}

function rankingComparablePicks(picks: Pick[]): Pick[] {
  if (activePickMode !== 'player') {
    return picks.filter(isTeamRankingWindowPick);
  }
  return uniquePlayerRankingPicks(picks.filter(pick => {
    const date = pickDateKey(pick);
    return date >= PLAYER_PROP_RANKING_START_DATE;
  }));
}

// The pool each mode ranks on. Both modes keep the open slate: a source that
// has picks but nothing decided yet still belongs on the board with an empty
// record, otherwise a newly added feed stays invisible — and unfilterable —
// until its first game finishes. Records themselves stay settled-only.
function rankingPoolPicks(comparablePicks: Pick[]): Pick[] {
  return comparablePicks;
}

function matchesRankingSports(pick: Pick): boolean {
  return rankingSportFilters.size === 0 || rankingSportFilters.has(rankingSportName(pick));
}

function matchesRankingSources(pick: Pick): boolean {
  return rankingSourceFilters.size === 0 || rankingBucketNames(pick).some(name => rankingSourceFilters.has(name));
}

function rankingScopedPicks(comparablePicks: Pick[]): Pick[] {
  return applyRankingScope(comparablePicks, {
    sports: rankingSportFilters,
    sources: rankingSourceFilters,
    decision: rankingDecisionFilter,
  }, rankingBucketNames);
}

function matchesRankingDecision(pick: Pick): boolean {
  return rankingDecisionMatches(pick, rankingDecisionFilter);
}

function rankingDecisionCounts(pool: Pick[]): Record<RankingDecisionFilter, number> {
  let bet = 0;
  let lean = 0;
  let pass = 0;
  pool.forEach(pick => {
    const decision = dailyDecision(pick);
    if (decision === 'BET') bet += 1;
    else if (decision === 'LEAN') lean += 1;
    else if (decision === 'PASS') pass += 1;
  });
  return { STAKED: bet + lean, BET: bet, LEAN: lean, PASS: pass };
}

function matchesDailyDecisionFilter(pick: Pick): boolean {
  if (dailyDecisionFilter === 'ALL') return true;
  return rankingDecisionMatches(pick, dailyDecisionFilter);
}

function dailyDecisionFilterCounts(pool: Pick[]): Record<DailyDecisionFilter, number> {
  const counts = rankingDecisionCounts(pool);
  return { ALL: pool.length, STAKED: counts.STAKED, BET: counts.BET, LEAN: counts.LEAN, PASS: counts.PASS };
}

function dailyDecisionFilterLabel(filter: DailyDecisionFilter): string {
  if (filter === 'ALL') return 'All';
  if (filter === 'STAKED') return 'Bets and leans';
  return callWord(filter);
}

function dailyDecisionFilterEmptySub(viewLabel: string, fallback: string): string {
  if (dailyDecisionFilter === 'ALL') return fallback;
  return `Nothing under ${viewLabel} is marked “${dailyDecisionFilterLabel(dailyDecisionFilter)}”.`;
}

function filterDailyGroups(groups: DailyPickGroup[]): DailyPickGroup[] {
  return groups.filter(group => matchesDailyDecisionFilter(group.primary));
}

function filterDailyCallForms<T extends { todayCalls: Pick[] }>(forms: T[]): T[] {
  if (dailyDecisionFilter === 'ALL') return forms;
  return forms
    .map(form => ({ ...form, todayCalls: form.todayCalls.filter(matchesDailyDecisionFilter) }))
    .filter(form => form.todayCalls.length);
}

function setRankingDecisionFilter(value: string): void {
  if (value === 'STAKED' || value === 'BET' || value === 'LEAN' || value === 'PASS') {
    rankingDecisionFilter = value;
    renderRankings();
  }
}

// Faceted counts: each row is counted with the *other* row's selection applied
// but not its own, so the numbers on a pill always describe what clicking it
// would produce instead of collapsing to the current selection.
function rankingFacetCounts(pool: Pick[]): { sports: Map<string, number>; sources: Map<string, number> } {
  const sports = new Map<string, number>();
  const sources = new Map<string, number>();
  pool.forEach(pick => {
    if (matchesRankingSources(pick)) {
      const sport = rankingSportName(pick);
      sports.set(sport, (sports.get(sport) || 0) + 1);
    }
    if (matchesRankingSports(pick)) {
      rankingBucketNames(pick).forEach(name => sources.set(name, (sources.get(name) || 0) + 1));
    }
  });
  return { sports, sources };
}

function pruneRankingSourceFilters(): void {
  if (!rankingSourceFilters.size) return;
  const available = new Set<string>();
  rankingPoolPicks(rankingViewPicks(getAllPicks()))
    .filter(matchesRankingSports)
    .forEach(pick => rankingBucketNames(pick).forEach(name => available.add(name)));
  [...rankingSourceFilters].forEach(name => {
    if (!available.has(name)) rankingSourceFilters.delete(name);
  });
}

function toggleRankingSport(value: string): void {
  if (value === 'ALL') rankingSportFilters.clear();
  else if (rankingSportFilters.has(value)) rankingSportFilters.delete(value);
  else rankingSportFilters.add(value);
  // A source that no longer exists inside the new sport scope would leave every
  // board empty with nothing on screen explaining why, so drop it instead.
  pruneRankingSourceFilters();
}

function toggleRankingSource(value: string): void {
  if (value === 'ALL') rankingSourceFilters.clear();
  else if (rankingSourceFilters.has(value)) rankingSourceFilters.delete(value);
  else rankingSourceFilters.add(value);
}

function latestAvailableDateKey(picks = getAllPicks()): string {
  return [...new Set(picks.map(pickDateKey).filter(Boolean))].sort().at(-1) || centralDateKey();
}

function playerModelRank(pick: Pick): number | null {
  const rank = Number(pick.ml_rank ?? pick.model_rank ?? pick.rank);
  return Number.isFinite(rank) && rank > 0 ? rank : null;
}

function rankingWindowLabel(): string {
  return activePickMode === 'player'
    ? `SINCE ${dateLabel(PLAYER_PROP_RANKING_START_DATE).toUpperCase()}`
    : 'ALL TIME';
}

function rankingBucketScopeLabel(bucketName: string): string {
  if (activePickMode === 'player') return rankingWindowLabel();
  if (bucketName === 'MLB Inning') return `Since ${dateLabel(MLB_INNING_RANKING_START_DATE)}`;
  if (LEGACY_RECORD_SOURCES.has(bucketName)) return 'All time, first version of the model';
  if (MLB_TEAM_CONSENSUS_SOURCES.has(bucketName) || WNBA_RESET_SOURCES.has(bucketName)) return `Since ${dateLabel(TEAM_RANKING_START_DATE)}`;
  return 'All time';
}

function gameName(pick: Pick): string {
  const explicit = String(pick.matchup || pick.game || '').trim();
  if (explicit) return explicit;
  if (pick.away_team && pick.home_team) return `${pick.away_team} vs ${pick.home_team}`;
  if (pick.team) return String(pick.team);
  if (pick.player) return String(pick.player);
  const parenthetical = pick.pick.match(/\(([^)]+(?:vs|@)[^)]+)\)/i);
  return parenthetical?.[1] || pick.pick;
}

function gameKey(pick: Pick): string {
  const teams = teamsForPick(pick);
  const matchup = teams
    ? teams.map(canonicalTeamToken).sort().join('|')
    : normalizeTeam(gameName(pick));
  return `${pick.sport}::${pickDateKey(pick)}::${matchup}`;
}

function statsFor(picks: Pick[]): Stats {
  const wins = picks.filter(pick => pick.result === 'win').length;
  const losses = picks.filter(pick => pick.result === 'loss').length;
  const pushes = picks.filter(pick => pick.result === 'push').length;
  const pending = picks.filter(isOpenPick).length;
  const decided = wins + losses;
  const pricedPicks = picks.filter(pick => pick.price_verified === true && pick.odds != null && pick.odds !== 0);
  const net = Number(pricedPicks.reduce((sum, pick) => sum + pick.pl, 0).toFixed(2));
  const risk = Number(pricedPicks.filter(pick => pick.result !== 'pending' && pick.result !== 'push')
    .reduce((sum, pick) => sum + pick.units, 0).toFixed(2));
  return {
    total: picks.length,
    wins,
    losses,
    pushes,
    pending,
    net,
    risk,
    priced: pricedPicks.filter(isSettledPick).length,
    winRate: decided ? wins / decided : null,
    roi: risk ? net / risk : null,
  };
}

function signedUnits(value: number): string {
  return `${value >= 0 ? '+' : ''}${Number(value.toFixed(2))}u`;
}

// P/L only counts picks settled at verified sportsbook prices. When a bucket
// has none, "+0u" would read as break-even, so show an untracked marker instead.
function trackedUnits(stats: Stats): string {
  return stats.priced ? signedUnits(stats.net) : '—';
}

function trackedUnitsClass(stats: Stats): string {
  if (!stats.priced || stats.net === 0) return 'neutral';
  return stats.net > 0 ? 'positive' : 'negative';
}

function shiftedDateKey(key: string, days: number): string {
  const date = parseDateKey(key);
  if (!date) return key;
  date.setDate(date.getDate() + days);
  return calendarDateKey(date);
}

function sourceRecordText(picks: Pick[]): string {
  const stats = statsFor(picks);
  return [
    `${stats.wins}\u2013${stats.losses}${stats.pushes ? `\u2013${stats.pushes}` : ''}`,
    stats.winRate == null ? '' : `${(stats.winRate * 100).toFixed(1)}%`,
    stats.priced ? signedUnits(stats.net) : '',
    stats.pending ? `${stats.pending} open` : '',
  ].filter(Boolean).join(', ');
}

function sourceRecordLines(picks: Pick[], anchorDate = centralDateKey()): Array<{ label: string; text: string }> {
  const today = anchorDate || centralDateKey();
  const yesterday = shiftedDateKey(today, -1);
  const lastSevenStart = shiftedDateKey(today, -6);
  const forDate = (key: string): Pick[] => picks.filter(pick => pickDateKey(pick) === key);
  return [
    { label: 'Today', text: sourceRecordText(forDate(today)) },
    { label: 'Yesterday', text: sourceRecordText(forDate(yesterday)) },
    {
      label: 'Last 7 days',
      text: sourceRecordText(picks.filter(pick => {
        const key = pickDateKey(pick);
        return key >= lastSevenStart && key <= today;
      })),
    },
    { label: 'All time', text: sourceRecordText(picks) },
  ];
}

const RESULT_WORDS: Record<string, string> = { pending: 'Open', win: 'Won', loss: 'Lost', push: 'Push', void: 'Void' };
// The feeds publish BET, LEAN and PASS. Visitors read these.
const CALL_WORDS: Record<string, string> = { BET: 'Bet', LEAN: 'Lean', PASS: 'No bet', WATCH: 'Watching' };

function callWord(decision: string): string {
  return CALL_WORDS[decision] ?? decision;
}

/** "a", "a and b", "a, b and c" */
function listWords(items: string[]): string {
  return items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

function statusClass(picks: Pick[]): string {
  if (picks.some(isOpenPick)) return 'live';
  const results = new Set(picks.map(pick => pick.result));
  if (results.size > 1) return 'mixed';
  return picks[0]?.result || 'live';
}

function pickStartTimestamp(pick: Pick): number | null {
  const value = String(pick.start_time || pick.game_start_time || '').trim();
  if (!value) return null;
  const timestamp = new Date(value).getTime();
  return Number.isFinite(timestamp) ? timestamp : null;
}

function gameStartTimestamp(picks: Pick[]): number | null {
  const timestamps = picks.map(pickStartTimestamp).filter((value): value is number => value != null);
  return timestamps.length ? Math.min(...timestamps) : null;
}

function compareStartAsc(left: number | null, right: number | null): number {
  if (left == null && right == null) return 0;
  if (left == null) return 1;
  if (right == null) return -1;
  return left - right;
}

function startBucket(timestamp: number | null, now = Date.now()): number {
  if (timestamp == null) return 1;
  return timestamp > now ? 0 : 2;
}

function compareActionableStart(left: number | null, right: number | null, now = Date.now()): number {
  const leftBucket = startBucket(left, now);
  const rightBucket = startBucket(right, now);
  if (leftBucket !== rightBucket) return leftBucket - rightBucket;
  if (left == null && right == null) return 0;
  if (left == null) return 1;
  if (right == null) return -1;
  return leftBucket === 2 ? right - left : left - right;
}

function compareGameStartAsc(left: Pick[], right: Pick[]): number {
  return compareStartAsc(gameStartTimestamp(left), gameStartTimestamp(right))
    || (left[0] ? gameName(left[0]) : '').localeCompare(right[0] ? gameName(right[0]) : '');
}

function comparePickActionableStart(left: Pick, right: Pick): number {
  return compareActionableStart(pickStartTimestamp(left), pickStartTimestamp(right))
    || gameName(left).localeCompare(gameName(right))
    || left.pick.localeCompare(right.pick);
}

function homeDecisionRank(pick: Pick): number {
  const decision = dailyDecision(pick);
  if (decision === 'BET') return 0;
  if (decision === 'LEAN') return 1;
  if (decision === 'PASS') return 2;
  return 3;
}

function compareHomePickRows(left: Pick, right: Pick): number {
  if (activePickMode === 'player') {
    const leftRank = playerModelRank(left) ?? 9999;
    const rightRank = playerModelRank(right) ?? 9999;
    if (leftRank !== rightRank) return leftRank - rightRank;
  }
  return homeDecisionRank(left) - homeDecisionRank(right)
    || (pickProbability(right) || 0) - (pickProbability(left) || 0)
    || (pickEdgePercent(right) || 0) - (pickEdgePercent(left) || 0)
    || sourceName(left).localeCompare(sourceName(right))
    || left.pick.localeCompare(right.pick);
}

function filterLabel(filter: string): string {
  if (filter === 'ALL') return 'All';
  if (filter === 'TENNIS') return 'Tennis';
  if (filter === 'NBA SUMMER') return 'Summer League';
  if (filter === 'FIFA WC') return 'World Cup';
  return sourceLabel(filter);
}

/** "SportsGamblerMLB" reads, and wraps, as "SportsGambler MLB". */
function sourceLabel(source: string): string {
  const props = source.match(/^(NBA|WNBA|MLB|NFL|NHL|CFB)(PlayerProps|Walks|3PM)$/);
  if (props) return `${props[1]} ${{ PlayerProps: 'player props', Walks: 'walks', '3PM': 'threes' }[props[2]]}`;
  return source.replace(/([a-z0-9])(NBA|WNBA|NFL|NHL|MLB|MLS|CFB|CBB|Tennis)$/, '$1 $2');
}

function filterActive(filter: string): boolean {
  return filter === 'ALL' ? activeFilters.size === 0 : activeFilters.has(filter);
}

function toggleHomeFilter(filter: string): void {
  if (filter === 'ALL') {
    activeFilters.clear();
    return;
  }
  if (activeFilters.has(filter)) activeFilters.delete(filter);
  else activeFilters.add(filter);
}

function activeFilterSummary(): string {
  const labels = [...activeFilters].map(filter => filterLabel(filter).toUpperCase());
  if (!labels.length) return 'ALL SOURCES';
  if (labels.length <= 2) return labels.join(' + ');
  return `${labels[0]} + ${labels.length - 1} MORE`;
}

function ensureSelection(): void {
  const today = centralDateKey();
  // Stay pinned to Central "today" while following the live slate — even when the
  // active mode is empty (e.g. no player props on All-Star day). Falling back to a
  // prior date made Team Home look like Monday while Summer/WNBA/FIFA lived on today.
  if (followCentralToday) selectedDate = today;
  else if (!selectedDate) selectedDate = today;
  if (!calendarMonth) calendarMonth = selectedDate.slice(0, 7);
}

function filteredPicks(): Pick[] {
  return getAllPicks().filter(pick => (
    activeFilters.size === 0 ||
    activeFilters.has(pick.sport) ||
    activeFilters.has(sourceName(pick))
  ));
}

function filteredResearchPicks(): Pick[] {
  if (activePickMode !== 'team') return [];
  return getResearchPicks().filter(pick => (
    (activeFilters.size === 0 || activeFilters.has(pick.sport) || activeFilters.has(sourceName(pick)))
    && rankingDecisionMatches(pick, researchDecisionFilter)
  ));
}

function researchDecisionCounts(picks: Pick[]): Record<RankingDecisionFilter, number> {
  let bet = 0;
  let lean = 0;
  let pass = 0;
  picks.forEach(pick => {
    const decision = dailyDecision(pick);
    if (decision === 'BET') bet += 1;
    else if (decision === 'LEAN') lean += 1;
    else if (decision === 'PASS') pass += 1;
  });
  return { STAKED: bet + lean, BET: bet, LEAN: lean, PASS: pass };
}

function setResearchDecisionFilter(value: string): void {
  if (value === 'STAKED' || value === 'BET' || value === 'LEAN' || value === 'PASS') {
    researchDecisionFilter = value;
    renderHome();
  }
}

function researchBoardPool(): Pick[] {
  if (activePickMode !== 'team') return [];
  return getResearchPicks().filter(pick => (
    pickDateKey(pick) === selectedDate
    && (activeFilters.size === 0 || activeFilters.has(pick.sport) || activeFilters.has(sourceName(pick)))
  ));
}

function researchHistoryPicks(): Pick[] {
  if (activePickMode !== 'team') return [];
  return getResearchPicks().filter(pick => (
    (activeFilters.size === 0 || activeFilters.has(pick.sport) || activeFilters.has(sourceName(pick)))
    && rankingDecisionMatches(pick, researchDecisionFilter)
  ));
}

function datedModePicks(): Pick[] {
  return filteredPicks().filter(pick => {
    if (pickDateKey(pick) !== selectedDate) return false;
    if (homeMode === 'pending') return isOpenPick(pick);
    if (homeMode === 'settled') return pick.result !== 'pending';
    return true;
  });
}

/** The sides that already stand for the day, and the leans on the other side of one. */
let homeSides = sideBook();
let overruled = new Map<string, Taken>();
let nightlyStanding = '';

/** Strongest list first: money, the alt spread, Simulator, the free bet, the alt player lines, then our own leans. */
function settleHomeSides(date = selectedDate): void {
  homeSides = sideBook();
  overruled = new Map();
  const nightly = nightlyBacking(date);
  nightlyStanding = JSON.stringify(nightly);
  if (date < centralDateKey()) return;
  const open = [...getTeamPicks(), ...(activePickMode === 'player' ? getAllPicks() : [])].filter(pick => pickDateKey(pick) === date && isOpenPick(pick));
  open.filter(pick => dailyDecision(pick) === 'BET' && Number(pick.units) > 0).forEach(pick => homeSides.take(pickClaim(pick), 'our bet list'));
  nightly.spreads.forEach(row => homeSides.take(claimOf(row), 'the alt spread list'));
  (simulatorLedger?.picks ?? []).filter(pick => pick.date === date && !pick.result && !isSimulatorProp(pick))
    .forEach(pick => homeSides.take(rowClaim({ sport: simulatorSport(pick), matchup: pick.matchup, pick: pick.title, market: 'spread' }), 'Simulator'));
  nightly.free.forEach(row => homeSides.take(claimOf(row), 'the free bet'));
  nightly.alts.forEach(row => homeSides.take(claimOf(row), 'the alt player list'));
  open.filter(pick => dailyDecision(pick) === 'LEAN' || (dailyDecision(pick) === 'BET' && !(Number(pick.units) > 0))).forEach(pick => {
    const other = homeSides.take(pickClaim(pick), 'another of our models');
    if (other) overruled.set(pick.id, other);
  });
}

/** The board's call: a lean on the other side of a pick that stands is only a prediction. */
function boardDecision(pick: Pick): string {
  return overruled.has(pick.id) ? 'PASS' : dailyDecision(pick);
}

/** Drops the rows on the other side of a pick that stands, and says which ones went. */
function oneSide<T>(rows: readonly T[], claim: (row: T) => Claim | null, from: string): { rows: T[]; note: string } {
  const left: Array<{ title: string; by: Taken }> = [];
  const kept = rows.filter(row => {
    const mine = claim(row);
    const by = homeSides.take(mine, from);
    if (by && mine) left.push({ title: mine.title, by });
    return !by;
  });
  return { rows: kept, note: left.length ? `<p class="strip-none">${escapeHtml(leftOutText(left))}</p>` : '' };
}

function fairSideClaim(side: FairSide): Claim | null {
  const family = side.player ? 'player' : side.row.kind === 'winner' ? 'moneyline' : side.row.kind ?? '';
  return claimOf({ sport: side.game.sport, away: side.game.away.name, home: side.game.home.name, family, selection: side.title, player: side.player?.name, stat: side.row.stat });
}

function matchesHomeDecision(pick: Pick): boolean {
  if (homeDecisionFilter === 'ALL') return isPostedDecision(pick);
  return boardDecision(pick) === homeDecisionFilter;
}

function boardPicks(): Pick[] {
  return datedModePicks().filter(matchesHomeDecision);
}

function setHomeDecisionFilter(value: string): void {
  if (value === 'ALL' || value === 'BET' || value === 'LEAN' || value === 'PASS') {
    homeDecisionFilter = value;
    renderHome();
  }
}

function homeDecisionCounts(picks: Pick[]): Record<HomeDecisionFilter, number> {
  let bet = 0;
  let lean = 0;
  let pass = 0;
  picks.forEach(pick => {
    const decision = boardDecision(pick);
    if (decision === 'BET') bet += 1;
    else if (decision === 'LEAN') lean += 1;
    else if (decision === 'PASS') pass += 1;
  });
  return { ALL: picks.length, BET: bet, LEAN: lean, PASS: pass };
}

function renderDecisionFilters(datedPicks: Pick[]): void {
  const container = document.getElementById('decision-filter-bar');
  if (!container) return;
  const counts = homeDecisionCounts(datedPicks);
  // With one kind of call there is nothing to choose between.
  const kinds = HOME_DECISION_FILTERS.filter(filter => filter !== 'ALL' && counts[filter] > 0).length;
  container.hidden = kinds < 2 && homeDecisionFilter === 'ALL';
  container.innerHTML = HOME_DECISION_FILTERS.map(filter => (
    `<button type="button" class="filter-btn ${homeDecisionFilter === filter ? 'active' : ''}" data-home-decision="${escapeHtml(filter)}" aria-pressed="${homeDecisionFilter === filter}" onclick="setHomeDecisionFilter('${filter}')">${filter === 'ALL' ? 'All calls' : callWord(filter)}<span class="board-filter-count">${counts[filter]}</span></button>`
  )).join('');
}

function groupBoardGames(picks: Pick[]): Array<[string, Pick[]]> {
  const groups = new Map<string, Pick[]>();
  picks.forEach(pick => groups.set(gameKey(pick), [...(groups.get(gameKey(pick)) || []), pick]));
  return [...groups.entries()].sort((left, right) => compareGameStartAsc(left[1], right[1]));
}

function renderSportFeedHtml(picks: Pick[], itemLabel: string): string {
  const bySport = new Map<string, Array<[string, Pick[]]>>();
  groupBoardGames(picks).forEach(entry => {
    const sport = entry[1][0]?.sport || 'Other';
    bySport.set(sport, [...(bySport.get(sport) || []), entry]);
  });
  return [...bySport.entries()]
    .sort((left, right) => compareGameStartAsc(left[1][0]?.[1] || [], right[1][0]?.[1] || []))
    .map(([sport, games]) => `
    <section class="home-feed-section">
      <h3 class="home-feed-section-title">${escapeHtml(sportName(sport))}<span>${countOf(games.reduce((sum, game) => sum + game[1].length, 0), itemLabel)}</span></h3>
      <div class="home-feed-grid">${games.map(([, gamePicks]) => renderGameCard(gamePicks)).join('')}</div>
    </section>`).join('');
}

const SPORT_NAMES: Record<string, string> = { CFB: 'College football', CBB: 'College basketball', TENNIS: 'Tennis', 'NBA SUMMER': 'NBA Summer League' };

function sportName(sport: string): string {
  return SPORT_NAMES[sport] ?? sport;
}

function countOf(count: number, word: string): string {
  if (count === 1) return `1 ${word.replace(/s$/, '')}`;
  return `${count.toLocaleString('en-US')} ${word}`;
}

function homeDecisionSectionMeta(decision: string, count: number, itemLabel: string): string {
  if (decision === 'PASS') return `${countOf(count, itemLabel)}. No money on these.`;
  return `${countOf(count, itemLabel)}.${decision === 'LEAN' ? ' No money on these.' : ''}`;
}

let passBoardOpen = true;

function renderDecisionBoardHtml(picks: Pick[], itemLabel: string): string {
  const tiers: Array<'BET' | 'LEAN' | 'PASS'> = homeDecisionFilter === 'ALL'
    ? (['BET', 'LEAN', 'PASS'] as const).filter(decision => picks.some(pick => boardDecision(pick) === decision))
    : homeDecisionFilter === 'BET' || homeDecisionFilter === 'LEAN' || homeDecisionFilter === 'PASS'
      ? [homeDecisionFilter]
      : [];
  const titles = { BET: 'Bets', LEAN: 'Leans', PASS: 'Model predictions' };
  return tiers.map(decision => {
    const sectionPicks = picks.filter(pick => boardDecision(pick) === decision);
    if (!sectionPicks.length) return '';
    const record = activePickMode === 'player' && decision === 'PASS' && sectionPicks.some(pick => pick.sport === 'NBA') ? ` ${LEAN_RECORDS.NBA_PROPS}` : '';
    const meta = escapeHtml(homeDecisionSectionMeta(decision, sectionPicks.length, itemLabel) + record);
    // Keep research forecasts visible even on a mixed slate.
    if (decision === 'PASS' && tiers.length > 1) {
      return `<details class="home-decision-board home-decision-pass home-pass-fold" data-home-decision="PASS"${passBoardOpen ? ' open' : ''}>
      <summary class="home-decision-head"><h2 class="home-decision-title">${titles.PASS}</h2><p class="home-decision-meta">${meta}</p></summary>
      ${renderSportFeedHtml(sectionPicks, itemLabel)}
    </details>`;
    }
    return `<section class="home-decision-board home-decision-${decision.toLowerCase()}" data-home-decision="${decision}">
      <div class="home-decision-head"><h2 class="home-decision-title">${titles[decision]}</h2><p class="home-decision-meta">${meta}</p></div>
      ${renderSportFeedHtml(sectionPicks, itemLabel)}
    </section>`;
  }).join('');
}

function setRefreshStatus(message: string, state = ''): void {
  const status = document.getElementById('sync-status');
  if (status) {
    status.textContent = message;
    status.classList.toggle('ok', state === 'ok');
    status.classList.toggle('error', state === 'error');
  }
}

function renderFilters(): void {
  const container = document.getElementById('filter-bar');
  if (!container) return;
  const picks = [...getAllPicks(), ...(activePickMode === 'team' ? getResearchPicks() : [])];
  const simulator = simulatorModePicks();
  const available = [...new Set([
    ...(simulator.length ? ['Simulator'] : []),
    ...simulator.map(simulatorSport),
    ...picks.map(pick => pick.sport),
    ...picks.map(sourceName),
  ])];
  const extraFilters = available.filter(filter => !PRIMARY_FILTERS.includes(filter)).sort((a, b) => a.localeCompare(b));
  const countFor = (filter: string): number => (
    picks.filter(pick => pickDateKey(pick) === selectedDate && (filter === 'ALL' || pick.sport === filter || sourceName(pick) === filter)).length
    + simulator.filter(pick => pick.date === selectedDate && (filter === 'ALL' || filter === 'Simulator' || simulatorSport(pick) === filter)).length
  );
  const filterButton = (filter: string): string => (
    `<button type="button" class="filter-btn ${filterActive(filter) ? 'active' : ''}" data-filter="${escapeHtml(filter)}" aria-pressed="${filterActive(filter)}"${filter === 'CFB' ? ' title="College football"' : ''}>${escapeHtml(filterLabel(filter))}<span class="board-filter-count">${countFor(filter)}</span></button>`
  );
  const extraSelected = extraFilters.some(filterActive);
  // A sport with nothing on this day only gets a button while it is selected.
  const primaryFilters = PRIMARY_FILTERS.filter(filter => (
    filter === 'ALL' || filterActive(filter) || (countFor(filter) > 0 && !(filter === 'TENNIS' && getHideTennisPicks()))
  ));
  container.innerHTML = `${primaryFilters.map(filterButton).join('')}
    <div class="filter-more-wrap" id="filter-more-wrap">
      <button type="button" class="filter-more-btn ${extraSelected ? 'has-selection' : ''}" id="filter-more-btn" aria-expanded="${filterMoreOpen}">More</button>
      <div class="filter-dropdown ${filterMoreOpen ? 'open' : ''}" id="filter-dropdown">
        ${extraFilters.length ? extraFilters.map(filterButton).join('') : '<div class="filter-dropdown-empty">Nothing else to filter by today</div>'}
      </div>
    </div>`;
  container.querySelectorAll<HTMLButtonElement>('[data-filter]').forEach(button => {
    button.addEventListener('click', event => {
      event.stopPropagation();
      toggleHomeFilter(button.dataset.filter || 'ALL');
      render();
    });
  });
  document.getElementById('filter-more-btn')?.addEventListener('click', event => {
    event.stopPropagation();
    filterMoreOpen = !filterMoreOpen;
    renderFilters();
  });
}

function calendarHtml(): string {
  const monthDate = parseDateKey(`${calendarMonth}-01`) || parseDateKey(selectedDate) || new Date();
  const gridStart = new Date(monthDate.getFullYear(), monthDate.getMonth(), 1 - monthDate.getDay());
  const counts = new Map<string, number>();
  [...filteredPicks(), ...filteredResearchPicks()].forEach(pick => counts.set(pickDateKey(pick), (counts.get(pickDateKey(pick)) || 0) + 1));
  const days = Array.from({ length: 42 }, (_, index) => {
    const date = new Date(gridStart.getFullYear(), gridStart.getMonth(), gridStart.getDate() + index);
    const key = calendarDateKey(date);
    const count = counts.get(key) || 0;
    return `<button class="home-calendar-day ${date.getMonth() !== monthDate.getMonth() ? 'is-outside' : ''} ${key === centralDateKey() ? 'is-today' : ''} ${key === selectedDate ? 'is-selected' : ''} ${count ? 'has-picks' : ''}" data-date="${key}" aria-label="${escapeHtml(dateLabel(key, true))}, ${count} picks" aria-pressed="${key === selectedDate}">
      <span class="home-calendar-day-num">${date.getDate()}</span>
      <span class="home-calendar-day-count">${count || '&middot;'}</span>
    </button>`;
  }).join('');
  return `<div class="home-date-popover-top">
    <div><div class="home-date-popover-month">${monthDate.toLocaleDateString('en-US', { month: 'long', year: 'numeric' })}</div></div>
    <div class="home-date-nav-wrap"><button class="home-date-nav" data-month-shift="-1" aria-label="Previous month">&#8249;</button><button class="home-date-nav" data-month-shift="1" aria-label="Next month">&#8250;</button></div>
  </div>
  <div class="home-date-weekdays">${['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'].map(day => `<div class="home-date-weekday">${day}</div>`).join('')}</div>
  <div class="home-calendar-grid">${days}</div>`;
}

function bindCalendar(): void {
  const popover = document.getElementById('home-date-popover');
  if (!popover) return;
  popover.querySelectorAll<HTMLButtonElement>('[data-date]').forEach(button => {
    button.addEventListener('click', () => {
      selectedDate = button.dataset.date || selectedDate;
      followCentralToday = selectedDate === centralDateKey();
      calendarMonth = selectedDate.slice(0, 7);
      calendarOpen = false;
      render();
    });
  });
  popover.querySelectorAll<HTMLButtonElement>('[data-month-shift]').forEach(button => {
    button.addEventListener('click', event => {
      event.stopPropagation();
      const current = parseDateKey(`${calendarMonth}-01`) || new Date();
      current.setMonth(current.getMonth() + Number(button.dataset.monthShift || 0));
      calendarMonth = calendarDateKey(current).slice(0, 7);
      render();
    });
  });
}

function inlineDatePickerHtml(prefix: 'daily' | 'parlay' | 'profit', open: boolean, label: string): string {
  const toggle = prefix === 'daily' ? 'toggleDailyDatePicker' : prefix === 'profit' ? 'toggleProfitDatePicker' : 'toggleParlayDatePicker';
  return `<div class="home-date-wrap inline-date-wrap" id="${prefix}-date-wrap">
    <button
      id="${prefix}-date-trigger"
      class="home-date-trigger"
      type="button"
      onclick="${toggle}(event)"
      aria-haspopup="dialog"
      aria-expanded="${open}"
      aria-label="${escapeHtml(label)}: ${escapeHtml(dateLabel(selectedDate, true))}. Change day"
    >Change day</button>
    <div id="${prefix}-date-popover" class="home-date-popover ${open ? 'open' : ''}" role="dialog" aria-label="Pick a day">${open ? calendarHtml() : ''}</div>
  </div>`;
}

function bindInlineDatePicker(prefix: 'daily' | 'parlay' | 'profit'): void {
  const popover = document.getElementById(`${prefix}-date-popover`);
  if (!popover) return;
  popover.querySelectorAll<HTMLButtonElement>('[data-date]').forEach(button => {
    button.addEventListener('click', () => {
      selectedDate = button.dataset.date || selectedDate;
      followCentralToday = selectedDate === centralDateKey();
      calendarMonth = selectedDate.slice(0, 7);
      calendarOpen = false;
      dailyCalendarOpen = false;
      profitCalendarOpen = false;
      parlayCalendarOpen = false;
      render();
    });
  });
  popover.querySelectorAll<HTMLButtonElement>('[data-month-shift]').forEach(button => {
    button.addEventListener('click', event => {
      event.stopPropagation();
      const current = parseDateKey(`${calendarMonth}-01`) || new Date();
      current.setMonth(current.getMonth() + Number(button.dataset.monthShift || 0));
      calendarMonth = calendarDateKey(current).slice(0, 7);
      render();
    });
  });
}

function renderHome(): void {
  ensureSelection();
  renderFilters();
  renderSourceStatus();
  renderResearchBoard();
  settleHomeSides();
  renderSimulatorResearch();
  renderHomeSportPrices();
  renderHomeNflPrices();
  renderHomeNhlPrices();
  renderHomeProfitDesk();
  renderHomeFair();
  const datedPicks = datedModePicks();
  renderDecisionFilters(datedPicks);
  const picks = boardPicks();
  const stats = statsFor(picks);
  const selectedAll = filteredPicks().filter(pick => pickDateKey(pick) === selectedDate);
  const decisionCounts = homeDecisionCounts(datedPicks);
  const groups = new Map<string, Pick[]>();
  picks.forEach(pick => groups.set(gameKey(pick), [...(groups.get(gameKey(pick)) || []), pick]));

  const title = document.getElementById('home-title');
  const sub = document.getElementById('home-sub');
  const itemLabel = activePickMode === 'player' ? 'props' : 'picks';
  if (title) title.textContent = dateLabel(selectedDate, true);
  const researchCount = filteredResearchPicks().filter(pick => pickDateKey(pick) === selectedDate).length;
  if (sub) {
    const sources = new Set(selectedAll.map(sourceName)).size;
    const calls = [
      decisionCounts.BET ? countOf(decisionCounts.BET, 'bets') : '',
      decisionCounts.LEAN ? countOf(decisionCounts.LEAN, 'leans') : '',
      decisionCounts.PASS ? `${decisionCounts.PASS} with no bet` : '',
    ].filter(Boolean);
    sub.textContent = !selectedAll.length ? ''
      : `${countOf(selectedAll.length, itemLabel)} from ${countOf(sources, 'sources')}. ${decisionCounts.BET || decisionCounts.LEAN ? `${listWords(calls)}.` : homeMode === 'settled' ? '' : 'Nothing worth betting so far, so these are predictions only.'}`.trim();
  }
  document.querySelectorAll<HTMLElement>('[data-home-mode]').forEach(button => {
    button.classList.toggle('active', button.dataset.homeMode === homeMode);
    button.setAttribute('aria-pressed', String(button.dataset.homeMode === homeMode));
  });

  const summary = document.getElementById('home-summary-grid');
  if (summary) {
    const decided = stats.wins + stats.losses + stats.pushes;
    summary.textContent = homeMode === 'pending' || !decided ? ''
      : `${stats.wins}\u2013${stats.losses}${stats.pushes ? `\u2013${stats.pushes}` : ''}${stats.priced && picks.some(pick => Number(pick.units) > 0) ? `, ${trackedUnits(stats)}` : ''}`;
  }

  const popover = document.getElementById('home-date-popover');
  if (popover) {
    popover.innerHTML = calendarOpen ? calendarHtml() : '';
    popover.classList.toggle('open', calendarOpen);
  }
  document.getElementById('home-date-trigger')?.setAttribute('aria-expanded', String(calendarOpen));
  bindCalendar();
  void refreshHomeScores(selectedDate, [...picks, ...filteredResearchPicks().filter(pick => pickDateKey(pick) === selectedDate)]);

  const feed = document.getElementById('pick-feed');
  if (!feed) return;
  if (!picks.length) {
    const finished = selectedAll.length > 0 && homeMode === 'pending';
    const held = activePickMode === 'player' && homeMode !== 'settled' && !selectedAll.length
      && getPlayerSourceStatuses(selectedDate).some(source => source.held && (!activeFilters.size || activeFilters.has(source.sport)));
    const heading = homeMode === 'settled' ? 'No results yet' : finished ? 'Every game has finished'
      : held ? 'No props from our model' : `No ${itemLabel} here`;
    const explanation = held
      ? 'It only posts one when its rule has made money on days it wasn’t picked from, and right now none has. The alt player lines are picked by price instead.'
      : finished
      ? 'Open Results to see how they did.'
      : homeDecisionFilter !== 'ALL' && datedPicks.length
        ? `Nothing for this day is marked “${callWord(homeDecisionFilter)}”.`
        : researchCount
          ? 'Other sites have tips for this day. They are further down the page.'
          : homeMode === 'settled' ? 'Results appear here once games finish and are graded.' : 'Try another sport or another day.';
    feed.innerHTML = `<div class="pick-feed-empty"><h2>${heading}</h2><p>${escapeHtml(explanation)}</p><div class="board-empty-actions">${finished ? '<button type="button" onclick="setHomeResultMode(\'settled\')">Results</button>' : ''}${homeDecisionFilter !== 'ALL' ? '<button type="button" onclick="setHomeDecisionFilter(\'ALL\')">Show all calls</button>' : ''}${activeFilters.size ? '<button type="button" onclick="clearBoardFilters()">Clear filters</button>' : ''}${researchCount ? '<a href="#research-board">Tips from other sites</a>' : ''}</div></div>`;
    return;
  }
  feed.innerHTML = renderDecisionBoardHtml(picks, itemLabel);
  feed.querySelector<HTMLDetailsElement>('.home-pass-fold')?.addEventListener('toggle', event => {
    const fold = event.currentTarget as HTMLDetailsElement;
    passBoardOpen = fold.open;
  });
  bindPickCards(feed);
}

function clearBoardFilters(): void {
  activeFilters.clear();
  render();
}

function renderSourceStatus(): void {
  const container = document.getElementById('source-status');
  if (!container) return;
  const statuses = (activePickMode === 'player'
    ? getPlayerSourceStatuses(selectedDate) : getSourceStatuses(selectedDate)).filter(source => (
    !activeFilters.size || activeFilters.has(source.sport)
    || source.filterLabels.some(label => activeFilters.has(label))
  ));
  const issues = statuses.filter(source => ['error', 'stale', 'missing'].includes(source.state));
  const published = statuses.filter(source => source.pickCount + source.researchCount > 0 && source.date === selectedDate);
  const stateLabels = { ready: 'In', empty: 'Nothing posted', stale: 'Old', error: 'Failed to load', missing: 'Not in yet' };
  const hidden = activePickMode === 'team' && getHideScrapedPicks();
  container.innerHTML = `${hidden ? '<div class="board-feed-notice"><span>Tips from other sites are turned off.</span><button type="button" onclick="toggleScrapedPicks()">Show them</button></div>' : ''}
    <details class="source-health" ${sourceStatusOpen ? 'open' : ''}>
      <summary>Which sources are in: ${published.length}${issues.length ? `, ${issues.length} still missing` : ''}</summary>
      <table class="source-health-table"><tbody>${statuses.map(source => `<tr class="state-${source.state}"><th scope="row">${escapeHtml(source.label)}<span>${escapeHtml(source.detail)}</span></th><td>${stateLabels[source.state]}<span>${source.pickCount + source.researchCount ? countOf(source.pickCount + source.researchCount, 'picks') : ''}${source.updatedAt ? `${source.pickCount + source.researchCount ? ', ' : ''}${escapeHtml(updatedAgoLabel(source.updatedAt))}` : ''}${source.date && source.date !== selectedDate ? ` for ${escapeHtml(dateLabel(source.date))}` : ''}</span></td></tr>`).join('') || '<tr><td>No source has posted for this day.</td></tr>'}</tbody></table>
    </details>`;
  container.querySelector('details')?.addEventListener('toggle', event => {
    sourceStatusOpen = (event.currentTarget as HTMLDetailsElement).open;
  });
}

function cfbModelReview(): string {
  const { markets, training, launch, through, season } = cfbFitReview;
  const anchored = markets.h2h.anchored;
  const labels = { spread: 'spreads', h2h: 'moneylines', totals: 'game totals' };
  const choices = {
    spread: 'The new model called more covers correctly, but its screened picks lost money. All spreads stay on the board.',
    h2h: `Home uses the previous spread-based winner at qualifying prices. On the ${anchored.previous.offers} prices with that version,
      the previous model went ${anchored.previous.wins}–${anchored.previous.losses} (${signedUnits(anchored.previous.net)})
      versus ${signedUnits(anchored.retrained.net)} for the new model. The new model also fills gaps.`,
    totals: 'Priced totals use the average of the new forecast and the no-vig market. The blend qualified at zero prices.',
  };
  return (['spread', 'h2h', 'totals'] as const).map(key => {
    const { previous, retrained, market, blend } = markets[key];
    const record = (r: typeof retrained) => `${r.wins}–${r.losses}–${r.pushes} · ${signedUnits(r.net)}`;
    return `<details class="price-market">
      <summary><span>Retrained CFB ${labels[key]}</span>
        <strong>${retrained.selected} · ${signedUnits(retrained.net)}</strong>
        <span>Tracking only</span></summary>
      <div class="sim-card-meta">
        ${escapeHtml(dateLabel(retrained.first))} – ${escapeHtml(dateLabel(retrained.last))} · ${retrained.offers} matched pregame prices<br>
        Screened · Previous ${record(previous)} · Retrained ${record(retrained)} · Blend ${record(blend)}<br>
        Correct excluding pushes · Previous ${previous.correct}/${previous.decisions} · Retrained ${retrained.correct}/${retrained.decisions}
        · Blend ${blend.correct}/${blend.decisions} · Market ${market.correct}/${market.decisions}<br>
        Brier score, lower is better · Previous ${previous.brier.toFixed(4)} · Retrained ${retrained.brier.toFixed(4)}
        · Blend ${blend.brier.toFixed(4)} · No-vig market ${market.brier.toFixed(4)}<br>
        Retrained · All prices ${signedUnits(retrained.allNet)} · Screened first half ${signedUnits(retrained.early)}
        · Second half ${signedUnits(retrained.late)} · Five cents worse ${signedUnits(retrained.worse)}
        · Best day removed ${signedUnits(retrained.withoutBest)}<br>
        95% ROI range by date · Previous ${formatEvValue(previous.low)} to ${formatEvValue(previous.high)}
        · Retrained ${formatEvValue(retrained.low)} to ${formatEvValue(retrained.high)}<br>
        From Oct 4 · Previous ${previous.sinceOctober.selected} picks ${signedUnits(previous.sinceOctober.net)}
        · Retrained ${retrained.sinceOctober.selected} picks ${signedUnits(retrained.sinceOctober.net)}<br>
        ${choices[key]} No consistent profit established.<br>
        Training pool of ${training} games through 2025 · ${season.games} games in 2026 before matching prices
        · Refit on ${launch} games through ${through}.
      </div>
    </details>`;
  }).join('');
}

function wnbaModelReview(): string {
  const { markets, additional, training, launch, through, season } = wnbaFitReview;
  const labels = { spread: 'spreads', h2h: 'moneylines', totals: 'game totals' };
  const choices = {
    spread: 'The new model estimates cover probabilities more accurately. The previous screen earned more on fewer picks.',
    h2h: 'The previous winner stays first choice. The new model fills any gaps.',
    totals: 'The board averages the new probability with the no-vig market when priced. Neither model beat the price consistently.',
  };
  return (['spread', 'h2h', 'totals'] as const).map(key => {
    const { previous, retrained, market, blend } = markets[key];
    const extra = additional[key].retrained;
    const record = (r: typeof retrained) => `${r.wins}–${r.losses}–${r.pushes} · ${signedUnits(r.net)}`;
    return `<details class="price-market">
      <summary><span>Retrained WNBA ${labels[key]}</span>
        <strong>${retrained.selected} · ${signedUnits(retrained.net)}</strong>
        <span>${key === 'spread' && retrained.passes && extra.passes ? 'Research shortlist' : 'Tracking only'}</span></summary>
      <div class="sim-card-meta">
        ${escapeHtml(dateLabel(retrained.first))} – ${escapeHtml(dateLabel(retrained.last))} · ${retrained.offers} matched pregame prices<br>
        Previous ${record(previous)} · Retrained ${record(retrained)} · Half model, half market ${record(blend)}<br>
        Correct · Previous ${previous.correct}/${previous.decisions} · Retrained ${retrained.correct}/${retrained.decisions}<br>
        Brier score, lower is better · Previous ${previous.brier.toFixed(4)} · Retrained ${retrained.brier.toFixed(4)}
        · Blend ${blend.brier.toFixed(4)} · No-vig market ${market.brier.toFixed(4)}<br>
        Retrained · All prices ${signedUnits(retrained.allNet)} · Screened first half ${signedUnits(retrained.early)}
        · Second half ${signedUnits(retrained.late)} · Five cents worse ${signedUnits(retrained.worse)}<br>
        95% ROI range by date ${formatEvValue(retrained.low)} to ${formatEvValue(retrained.high)}<br>
        Separate test on ${extra.offers} other archived price pairs · Retrained ${record(extra)}
        · First half ${signedUnits(extra.early)} · Second half ${signedUnits(extra.late)}.
        Only the quotes were used from those games.<br>
        ${choices[key]} These results do not establish a reliable profit.<br>
        Trained on ${training} earlier games. Across ${season.games} games in 2026,
        ${key === 'h2h' ? season.correct + ' winners were correct' : 'average absolute error was ' + (key === 'spread' ? season.margin_mae : season.total_mae).toFixed(1) + ' points'}.
        The new fit uses ${launch} games through ${escapeHtml(dateLabel(through))}.
      </div>
    </details>`;
  }).join('');
}

function mlbModelReview(): string {
  const { markets, training, launch, through } = mlbFitReview;
  const labels = { spread: 'run lines', h2h: 'moneylines', totals: 'game totals', team_total: 'team totals',
    f5_side: 'first five winners', f5_total: 'first five totals' };
  return (['spread', 'h2h', 'totals', 'team_total', 'f5_side', 'f5_total'] as const).map(key => {
    const group = markets[key];
    const { retrained, market } = group;
    const old = 'previous' in group ? group.previous : null;
    const blend = key === 'totals' ? markets.totals.blend : null;
    const shown = blend ?? retrained;
    const record = (r: typeof retrained) => `${r.wins}–${r.losses}–${r.pushes} · ${signedUnits(r.net)}`;
    return `<details class="price-market">
      <summary><span>Retrained MLB ${labels[key]}</span>
        <strong>${shown.selected} · ${signedUnits(shown.net)}</strong>
        <span>${blend ? '50/50 blend' : key === 'h2h' ? 'Testing only' : 'Tracking only'}</span></summary>
      <div class="sim-card-meta">
        ${escapeHtml(dateLabel(shown.first))} – ${escapeHtml(dateLabel(shown.last))} · ${shown.offers} paired pregame prices.
        ${key === 'spread' ? 'Only games with archived scoreboard odds on external run-line picks are included.' : ''}<br>
        ${old ? 'Previous ' + record(old) + ' · ' : ''}Retrained ${record(retrained)}
        ${blend ? ' · Blend ' + record(blend) : ''}<br>
        Correct excluding pushes · ${old ? 'Previous ' + old.correct + '/' + old.decisions + ' · ' : ''}
        Retrained ${retrained.correct}/${retrained.decisions}${blend ? ' · Blend ' + blend.correct + '/' + blend.decisions : ''}<br>
        Brier score, lower is better · ${old ? 'Previous ' + old.brier.toFixed(4) + ' · ' : ''}
        Retrained ${retrained.brier.toFixed(4)}${blend ? ' · Blend ' + blend.brier.toFixed(4) : ''} · No-vig market ${market.brier.toFixed(4)}<br>
        ${blend ? 'Blend' : 'Retrained'} · All prices ${signedUnits(shown.allNet)} · Screened first half ${signedUnits(shown.early)}
        · Second half ${signedUnits(shown.late)} · Five cents worse ${signedUnits(shown.worse)}<br>
        95% ROI range by date ${formatEvValue(shown.low)} to ${formatEvValue(shown.high)}.
        Trained on ${training} earlier games. The next regular season uses ${launch} games through ${escapeHtml(dateLabel(through))}.<br>
        ${key === 'h2h' ? 'The previous model remains first choice.' : blend ? 'Average both models at the same line. The blend was chosen after this replay.' : ''}
        Reference lines never count as prices. No reliable profit established.
      </div>
    </details>`;
  }).join('');
}

function nhlModelReview(): string {
  const { markets, training, launch, through } = nhlFitReview;
  const labels = { spread: 'puck lines', h2h: 'moneylines', totals: 'game totals', team_total: 'team totals' };
  return (['spread', 'h2h', 'totals', 'team_total'] as const).map(key => {
    const { previous, previous_matched, retrained, market_brier, ensemble, conflicts } = markets[key];
    const teams = key === 'team_total';
    const record = (row: typeof previous) => `${row.wins}–${row.losses} · ${signedUnits(row.net)}`;
    return `<details class="price-market">
      <summary><span>Retrained NHL ${labels[key]}</span>
        <strong>${retrained.selected} · ${signedUnits(retrained.net)}</strong>
        <span>${teams ? 'Tracking only' : 'Testing only'}</span></summary>
      <div class="sim-card-meta">
        ${escapeHtml(dateLabel(previous.first))} – ${escapeHtml(dateLabel(previous.last))} · ${retrained.forecasts} forecasts.
        Trained on ${training} earlier games.<br>
        ${teams ? `Only the original side’s price was saved. Both models picked that side on ${retrained.settled} forecasts.
          The other ${previous.forecasts - retrained.settled} count toward accuracy only.<br>` : ''}
        Same available prices · Previous ${record(previous_matched)} · Retrained ${record(retrained)}<br>
        Correct · Previous ${previous.correct}/${previous.decisions} · Retrained ${retrained.correct}/${retrained.decisions}<br>
        Brier score, lower is better · Previous ${previous.brier.toFixed(4)} · Retrained ${retrained.brier.toFixed(4)}
        ${market_brier == null ? '' : ` · No-vig market ${market_brier.toFixed(4)}`}<br>
        Five cents worse ${signedUnits(retrained.worse)} · December ${signedUnits(retrained.december)} ·
        95% ROI range by date ${formatEvValue(retrained.low)} to ${formatEvValue(retrained.high)}<br>
        ${teams ? 'Team totals use the retrained probability. The price screen lost money and stays off the shortlist.'
          : `The previous forecast stays on the board. A 50/50 blend returned ${signedUnits(ensemble.net)} on ${ensemble.selected} signals.`}
        ${key === 'spread' ? 'The price check considers both sides of the puck line.' : ''}
        ${conflicts ? `Official final scores replaced ${conflicts} conflicting historical grade${conflicts === 1 ? '' : 's'} in this replay.` : ''}<br>
        The new fit uses ${launch} games through ${escapeHtml(through)}. Future prices will test it independently.
      </div>
    </details>`;
  }).join('');
}

function nflModelReview(): string {
  const { archived, closing, training_games, launch_games, through } = nflFitReview;
  return (['spread', 'h2h', 'totals'] as const).map(key => {
    const { previous, points, direct, market } = archived[key];
    const labels = { spread: 'spreads', h2h: 'moneylines', totals: 'totals' };
    const record = (row: typeof points) => `${row.wins}–${row.losses}–${row.pushes} · ${signedUnits(row.net)}`;
    const historical = closing[key].points;
    return `<details class="price-market">
      <summary><span>Retrained NFL ${labels[key]}</span>
        <strong>${points.selected} · ${signedUnits(points.net)}</strong>
        <span>${key === 'totals' ? 'Testing only' : 'Replay only'}</span></summary>
      <div class="sim-card-meta">
        ${escapeHtml(dateLabel(points.first))} – ${escapeHtml(dateLabel(points.last))} · ${points.settled} paired pregame prices.
        Trained on ${training_games} games through the 2025 season.<br>
        Price screen · Previous ${record(previous)} · Retrained ${record(points)}<br>
        All predictions excluding pushes · Previous ${previous.correct}/${previous.decisions} · Retrained ${points.correct}/${points.decisions}<br>
        Brier score, lower is better · Previous ${previous.brier.toFixed(4)} · Retrained ${points.brier.toFixed(4)} · No-vig market ${market.brier.toFixed(4)}<br>
        Five cents worse ${signedUnits(points.worse)} · 95% ROI range by date ${formatEvValue(points.low)} to ${formatEvValue(points.high)}<br>
        Separate 2018–25 closing prices · ${historical.selected} screened · ${signedUnits(historical.net)}<br>
        A second model trained directly on outcomes produced ${direct.selected ? record(direct) : 'no qualifying prices'}.
        We compared both models on this sample. Future results will test whether the gains hold up.<br>
        ${key === 'totals' ? 'The previous totals forecast stays on the board while both new models run alongside it.'
          : `The new forecast uses ${launch_games} games through ${escapeHtml(through)}.`}
        The archived records below cover the original picks.
      </div>
    </details>`;
  }).join('');
}

function nbaModelReview(): string {
  const { previous, retrained, market_brier, launch } = nbaFitReview;
  const record = (row: typeof retrained) => `${row.correct}/${row.forecasts} winners · ${row.margin_rmse.toFixed(2)} points RMSE`;
  return `<details class="price-market">
    <summary><span>Retrained moneylines</span>
      <strong>${retrained.signals} · ${signedUnits(retrained.flat_units)}</strong>
      <span>Replay only</span></summary>
    <div class="sim-card-meta">
      Nov 1 – Dec 18, 2026 · Each month used earlier scores only.<br>
      Previous · ${record(previous)}<br>Retrained · ${record(retrained)}<br>
      Win probability error on ${retrained.priced} games with paired odds (Brier score, lower is better)<br>
      Previous ${previous.priced_brier.toFixed(4)} · Retrained ${retrained.priced_brier.toFixed(4)} · Market without vig ${market_brier.toFixed(4)}<br>
      The existing NBA price checks flagged ${retrained.wins} wins and ${retrained.signals - retrained.wins} losses.
      At prices five cents worse the result was ${signedUnits(retrained.worse_five_cents)}.
      Too few signals to establish an edge.<br>
      The launch model used ${launch.games} final scores through ${escapeHtml(launch.through)}.
      The archived results below cover the previously published picks.
    </div>
  </details>`;
}

function renderPriceReview(): void {
  const report = document.getElementById('home-price-report');
  if (!report || report.innerHTML) return;
  const sports = new Map<string, MarketReview[]>();
  for (const m of priceReview.markets) {
    const sport = m.model === 'fifa_world_cup' ? 'FIFA World Cup'
      : m.model === 'tennis' ? 'Tennis' : m.model.split('_')[0].toUpperCase();
    if (!sports.has(sport)) sports.set(sport, []);
    sports.get(sport).push(m);
  }
  const sample = (count: number, net: number) => count ? `${count} · ${signedUnits(net)}` : '—';
  const shortlist = (sport: string, markets: MarketReview[]) => {
    if (sport === 'CFB') return cfbFitReview.markets.h2h.anchored.previous.passes ? 'Previous moneyline' : 'Tracking only';
    const labels = markets.filter(m => m.passes).map(marketLabel);
    if (sport === 'MLB' && mlbFitReview.markets.totals.blend.passes) labels.push('Blended game total');
    if (sport === 'WNBA' && wnbaFitReview.markets.spread.retrained.passes && wnbaFitReview.additional.spread.retrained.passes) labels.push('Retrained spread');
    return labels.map(escapeHtml).join(' · ') || 'Tracking only';
  };
  const rows = (markets: MarketReview[]) => markets.map(m => `
    <details class="price-market">
      <summary><span>${escapeHtml(marketLabel(m))}</span>
        <strong>${sample(m.selected, m.net)}</strong>
        <span class="${m.passes ? 'price-qualified' : ''}">${reviewStatus(m)}</span></summary>
      <div class="sim-card-meta">${m.settled ? `
        ${escapeHtml(dateLabel(m.first))} – ${escapeHtml(dateLabel(m.last))} · All priced results ${sample(m.settled, m.allNet)}<br>
        Any positive EV ${sample(m.positive, m.positiveNet)} · 5% EV at -125 or better ${sample(m.strict, m.strictNet)}
        ${m.selected ? `<br>Screened ${m.wins}–${m.losses}–${m.pushes} over ${m.days} dates · ${formatEvValue(m.net / m.selected)} ROI
          ${m.low == null ? '' : ` · 95% interval ${formatEvValue(m.low)} to ${formatEvValue(m.high)}`}<br>
          Before ${escapeHtml(dateLabel(m.split))} ${signedUnits(m.early)} · Since then ${signedUnits(m.late)}<br>
          Five cents worse ${signedUnits(m.worse)} · Best day removed ${signedUnits(m.withoutBest)}` : ''}
        ${m.settled > m.pricedEV ? `<br>${m.settled - m.pricedEV} lacked a usable probability for screening.` : ''}
        ${m.offers > m.settled ? `<br>${m.offers - m.settled} offers without a final grade excluded.` : ''}`
        : 'No settled forecast with a verified pregame price was available for this market.'}
      </div>
    </details>`).join('');
  report.innerHTML = `
    <p>Through ${escapeHtml(priceReview.through)} · First verified pregame prices · Flat 1u per result. Pushes return the stake.
      Counts and returns below use the screened picks. Open a market for the full comparison.</p>
    <p>Moneylines and spreads need positive estimated EV. Two-way moneylines also require a projected winner.
      Totals and props need at least 5% EV at -125 or better. The shortlist requires 30 results on 8 dates,
      profit in both halves by date, and profit after each stress test.</p>
    ${[...sports].map(([sport, markets]) => `<details class="price-sport">
      <summary>${escapeHtml(sport)} <span>${shortlist(sport, markets)}</span></summary>
      ${sport === 'NBA' ? nbaModelReview() : sport === 'NFL' ? nflModelReview() : sport === 'NHL' ? nhlModelReview() : sport === 'MLB' ? mlbModelReview() : sport === 'WNBA' ? wnbaModelReview() : sport === 'CFB' ? cfbModelReview() : ''}
      ${sport === 'CFB' ? '' : rows(markets)}
    </details>`).join('')}
    <p>Historical results span model versions. The 95% ranges resample dates and do not account for testing multiple markets.
      NFL and NHL have separate price cards. Retrained results are historical simulations.</p>`;
}

/** One line in a list of picks: who, when, the price, and what happened. */
function stripRow(row: { visual?: string; title: string; meta: string; note?: string; price: string; status?: string; tone?: string; more?: string; fair?: string }): string {
  return `<article class="sim-card">
    ${row.visual ?? ''}
    <div class="sim-card-copy">
      <h3 class="sim-card-title">${escapeHtml(row.title)}</h3>
      <p class="sim-card-meta">${escapeHtml(row.meta)}</p>
      ${row.note ? `<p class="sim-card-note">${escapeHtml(row.note)}</p>` : ''}
      ${row.fair ?? ''}
      ${row.more ? `<details class="research-reason"><summary>Details</summary>${row.more}</details>` : ''}
    </div>
    <div class="sim-card-side"><strong>${escapeHtml(row.price)}</strong>${row.status ? `<span class="tone-${row.tone ?? 'open'}">${escapeHtml(row.status)}</span>` : ''}</div>
  </article>`;
}

function stripHead(title: string, note: string, id = ''): string {
  return `<div class="sim-strip-head"><h2${id ? ` id="${id}"` : ''}>${escapeHtml(title)}</h2><p>${escapeHtml(note)}</p></div>`;
}

function gameAndTime(matchup: unknown, start: unknown): string {
  return [String(matchup || '').replace(' @ ', ' at '), start ? formatStart(start) : ''].filter(Boolean).join(', ');
}

const pct = (value: number): string => `${(100 * value).toFixed(1)}%`;

/** What each model's Bet and Lean picks did at real pregame prices, one unit each, from the start of its season through December 25, 2026. */
const LEAN_RECORDS = {
  CFB: 'Through Dec 25, our college football leans went 43\u201348 and lost 9.9 units.',
  NFL: 'Through Dec 25, this model’s leans went 13\u201319 and lost 7.6 units, so leave these alone.',
  NHL: 'Through Dec 25, this model’s leans went 251\u2013307 and lost 9.7 units, so leave these alone.',
  // The 25 projections listed a day, not leans: Oct 20 to Dec 25, listed before the game. Leaves out "X+" rebound prices
  // from before Dec 3, when ESPN's feed carried another market's price. At one unit each they lost 5.3.
  NBA_PROPS: 'Through Dec 25, NBA ones like these went 303\u2013180 (63%). The model said 67%, and their prices needed 63%, so there’s no profit in them.',
} as const;

function renderHomeSportPrices(): void {
  const audit = document.getElementById('home-price-audit');
  if (audit && !audit.dataset.bound) {
    audit.dataset.bound = 'true';
    audit.addEventListener('toggle', renderPriceReview, { once: true });
  }
  const section = document.getElementById('home-sport-prices');
  const winners = document.getElementById('home-reviewed-winners');
  if (!section || !winners) return;
  const now = Date.now();
  const { rows: cards, note } = oneSide(activePickMode === 'team' && homeMode !== 'settled' ? getTeamPicks().filter(p => p.date === selectedDate && isOpenPick(p))
    .map(p => reviewedWinner(p, now) ?? reviewedMlbTotal(p, now) ?? reviewedWnbaSpread(p, now)).filter(card => card != null).sort((a, b) => b.ev - a.ev) : [],
  card => pickClaim(card.pick), 'our price list');
  section.hidden = !cards.length && !note;
  winners.innerHTML = cards.length ? `${stripHead('Prices our models like', `College football, MLB and WNBA picks where the model gives a better chance than the price needs. No money on these. ${LEAN_RECORDS.CFB}`)}
    <div class="sim-strip-grid">${cards.map(({ pick, history, odds, probability, required, quote, limit, ev }) => {
      const day = centralDateKey(new Date(quote));
      const book = bookLabel(String(pick.market_odds_provider || pick.price_source || 'Odds').replace(/^espn_scoreboard:/, ''));
      return stripRow({
        visual: teamLogoHtml(pickedTeam(pick), pick.team, 'md'),
        title: pickSelectionText(pick),
        meta: `${sportName(pick.sport)}, ${gameAndTime(pick.matchup, pick.start_time)}`,
        note: `${pct(probability)} to win. Good down to ${formatAmericanOddsValue(limit)}.`,
        price: formatAmericanOddsValue(odds),
        more: `<p>At ${formatAmericanOddsValue(odds)} this needs to win ${pct(required)} of the time to break even, so the model expects ${ev < .001 ? 'under 0.1%' : formatEvValue(ev)} on the bet.</p>
          <p>${escapeHtml(book)} price from ${day === selectedDate ? '' : `${escapeHtml(dateLabel(day))}, `}${escapeHtml(formatStart(quote))}. It was also good when the price first came out.</p>
          <p>Run over past prices, picks like this went ${history.wins}\u2013${history.losses}, ${signedUnits(history.net)} at one unit each. That doesn’t prove it will keep working.</p>`,
      });
    }).join('')}</div>${note}` : note;
}

function renderHomeNflPrices(): void {
  const section = document.getElementById('home-nfl-prices');
  if (!section) return;
  const now = Date.now();
  const sides = activePickMode === 'team' && homeMode !== 'settled' ? getTeamPicks().filter(pick =>
    pick.date === selectedDate && pick.sport === 'NFL' && pick.decision_basis === 'nfl_side_price'
    && (pick.source === 'NFL Spread' || pick.source === 'NFL ML')
    && isOpenPick(pick) && Date.parse(pick.start_time || '') > now) : [];
  section.hidden = !sides.length;
  if (section.hidden) {
    section.innerHTML = '';
    return;
  }

  const { rows: cards, note } = oneSide(sides.flatMap(pick => {
    const { odds, probability } = pick;
    if (dailyDecision(pick) !== 'LEAN' || !pick.price_verified || odds == null || Math.abs(odds) < 100
      || probability == null || pick.market_priced !== true) return [];
    const quote = String(pick.market_updated_at || pick.market_retrieved_at || '');
    const age = now - Date.parse(quote);
    if (!Number.isFinite(age) || age < -300_000 || age > 86_400_000) return [];
    // Check the displayed odds too, so a mismatched cache row cannot advertise an old edge.
    const required = odds > 0 ? 100 / (100 + odds) : -odds / (100 - odds);
    if (probability <= required || required !== pick.market_break_even_probability) return [];
    const book = String(pick.market_odds_provider || '').replace(/^espn_scoreboard:/, '');
    const provider = book && book !== 'unknown' ? bookLabel(book) : pick.odds_source === 'nflverse_posted_lines' ? 'nflverse' : 'Odds';
    const quoteDate = centralDateKey(new Date(quote));
    const stamp = (quoteDate === selectedDate ? '' : `${dateLabel(quoteDate)}, `) + formatStart(quote);
    return [{ pick, odds, probability, required, provider, stamp, gap: 100 * (probability - required) }];
  }).sort((a, b) => b.gap - a.gap), card => pickClaim(card.pick), 'our NFL model');
  section.innerHTML = cards.length ? `${stripHead('NFL sides our model likes', `The model gives these a better chance than the price needs. No money on these. ${LEAN_RECORDS.NFL}`, 'home-nfl-title')}
    <div class="sim-strip-grid">${cards.map(({ pick, odds, probability, required, provider, stamp }) => {
      const team = pickedTeam(pick);
      return stripRow({
        visual: teamLogoHtml(team, team?.name || pick.pick, 'md'),
        title: pickSelectionText(pick),
        meta: gameAndTime(pick.matchup, pick.start_time),
        note: `${pct(probability)} to ${pick.source === 'NFL ML' ? 'win' : 'cover'}. The price needs ${pct(required)}.`,
        fair: fairNoteHtml(pick),
        price: formatAmericanOddsValue(odds),
        more: `<p>${escapeHtml(provider)} price from ${escapeHtml(stamp)}.</p><p>In past seasons this model made money at pregame prices and lost at closing prices, so we only track it.</p>`,
      });
    }).join('')}</div>${note}`
    : note || `<p class="strip-none" id="home-nfl-title"><strong>NFL</strong> No side today has a better chance than its price needs.</p>`;
}

function nhlQuoteStamp(pick: Pick, now: number): string | null {
  const quote = String(pick.market_retrieved_at || '');
  const age = now - Date.parse(quote);
  if (!Number.isFinite(age) || age < -300_000 || age > 86_400_000 ||
      quote !== pick.market_odds_captured_at || Date.parse(quote) >= Date.parse(pick.start_time || '')) return null;
  const quoteDate = centralDateKey(new Date(quote));
  return (quoteDate === selectedDate ? '' : `${dateLabel(quoteDate)}, `) + formatStart(quote);
}

function nhlTotalOffer(pick: Pick) {
  const price = pick.total_price as Record<string, unknown> | undefined;
  const { probability, odds, line, direction, push_probability: push } = pick;
  if (price?.rule !== 'nhl_totals_ev5_cap125_v1' || pick.season_type !== 'REG' ||
      !pick.price_verified || pick.market_priced !== true || pick.odds_source !== 'draftkings' ||
      price.quoted_at !== pick.market_retrieved_at || price.quoted_at !== pick.market_odds_captured_at ||
      price.market !== pick.market || line !== pick.market_line || line !== price.line || !(line > 0) ||
      direction !== price.direction || (direction !== 'over' && direction !== 'under') ||
      price.odds !== odds || !Number.isInteger(odds) || Math.abs(odds) < 100 ||
      price.probability !== probability || price.push_probability !== push ||
      typeof push !== 'number' || !(push >= 0 && probability > 0 && probability + push < 1) ||
      typeof price.worst_odds !== 'number' || !Number.isInteger(price.worst_odds)) return null;
  if (pick.market === 'team_total') {
    if (!pick.team || price.team !== pick.team || price.side !== pick.side) return null;
  } else if (pick.market !== 'totals' || price.opposite_odds !== pick.opposite_odds ||
      typeof pick.opposite_odds !== 'number' || Math.abs(pick.opposite_odds) < 100) return null;
  const required = odds > 0 ? 100 / (100 + odds) : -odds / (100 - odds);
  const ev = probability / required + push - 1;
  return { probability: probability / (1 - push), push, required, ev, limit: price.worst_odds,
    shortlisted: pick.market === 'totals' && price.shortlisted === true && odds >= -125 &&
      odds >= price.worst_odds && ev >= .05 - 1e-12 };
}

function renderHomeNhlTotals(upcoming: Pick[], now: number): void {
  const section = document.getElementById('home-nhl-totals-prices');
  if (!section) return;
  const games = upcoming.filter(p => p.source === 'NHL Total');
  section.hidden = !games.length;
  if (section.hidden) {
    section.innerHTML = '';
    return;
  }
  const { rows: cards, note } = oneSide(games.flatMap(pick => {
    const offer = nhlTotalOffer(pick);
    const stamp = nhlQuoteStamp(pick, now);
    return offer?.shortlisted && stamp ? [{ pick, stamp, ...offer }] : [];
  }).sort((a, b) => b.ev - a.ev), card => pickClaim(card.pick), 'our NHL model');
  section.innerHTML = cards.length ? `${stripHead('NHL totals our model likes', `At least 5% expected return at -125 or better. No money on these. ${LEAN_RECORDS.NHL}`, 'home-nhl-totals-title')}
    <div class="sim-strip-grid">${cards.map(({ pick, stamp, ev, probability, required, push, limit }) => stripRow({
      title: `${pick.direction === 'over' ? 'Over' : 'Under'} ${pick.line}`,
      meta: gameAndTime(pick.matchup, pick.start_time),
      note: `${pct(probability)} to win${push ? ', pushes left out' : ''}. Good down to ${formatAmericanOddsValue(limit)}.`,
      price: formatOdds(pick),
      more: `<p>At this price it needs ${pct(required)} to break even, so the model expects ${formatEvValue(ev)} on the bet.</p><p>DraftKings price from ${escapeHtml(stamp)}.</p>`,
    })).join('')}</div>${note}`
    : note || '<p class="strip-none" id="home-nhl-totals-title"><strong>NHL totals</strong> None today clears the price check.</p>';
}

function nhlPriceCard(pick: Pick, now: number) {
  const moneyline = pick.source === 'NHL ML';
  if (!pick.price_verified || pick.market_priced !== true || pick.probability == null ||
      (!moneyline && (pick.line !== pick.market_line || Math.abs(pick.line ?? 0) !== 1.5)) ||
      typeof pick.odds !== 'number' || Math.abs(pick.odds) < 100 ||
      typeof pick.opposite_odds !== 'number' || Math.abs(pick.opposite_odds) < 100) return null;
  const stamp = nhlQuoteStamp(pick, now);
  if (!stamp) return null;
  const price = (moneyline ? pick.moneyline_price : pick.puck_line_price) as Record<string, unknown> | undefined;
  if (!price?.above_price || (price.side !== 'home' && price.side !== 'away')) return null;
  const opposite = price.side !== pick.side;
  const team = price.side === 'home' ? pick.home_team : pick.away_team;
  if (moneyline && (opposite || pick.team !== team || pick.probability <= 0.5 ||
      price.rule !== 'nhl_ml_winner_above_price_v1' || price.opposite_odds !== pick.opposite_odds ||
      pick.odds_source !== 'draftkings' || pick.season_type !== 'REG')) return null;
  const line = moneyline ? undefined : Number(pick.line) * (opposite ? -1 : 1);
  const odds = opposite ? pick.opposite_odds : pick.odds;
  const probability = opposite ? Number((1 - pick.probability).toFixed(4)) : pick.probability;
  const required = odds > 0 ? 100 / (100 + odds) : -odds / (100 - odds);
  // A retained first offer or a later change of side cannot price this card.
  if (!team || team !== price.team || line !== price.line || odds !== price.odds ||
      probability !== price.probability || !(probability > required && probability < 1)) return null;
  const label = line == null ? 'ML' : (line > 0 ? '+' : '') + line;
  const limit = moneyline && typeof price.worst_odds === 'number' ? price.worst_odds : null;
  return { pick, team, label, limit, odds, probability, required, stamp, opposite, ev: probability / required - 1 };
}

function renderHomeNhlPrices(): void {
  const now = Date.now();
  const upcoming = activePickMode === 'team' && homeMode !== 'settled' ? getTeamPicks().filter(pick =>
    pick.date === selectedDate && pick.sport === 'NHL' && isOpenPick(pick)
    && Date.parse(pick.start_time || '') > now) : [];
  renderNhlMarket('home-nhl', upcoming.filter(p => p.source === 'NHL Spread' && p.puck_line_price), now);
  renderNhlMarket('home-nhl-ml', upcoming.filter(p => p.source === 'NHL ML' && p.moneyline_price), now);
  renderHomeNhlTotals(upcoming, now);
}

function renderNhlMarket(id: 'home-nhl' | 'home-nhl-ml', picks: Pick[], now: number): void {
  const section = document.getElementById(`${id}-prices`);
  if (!section) return;
  const moneyline = id === 'home-nhl-ml';
  section.hidden = !picks.length;
  if (section.hidden) {
    section.innerHTML = '';
    return;
  }
  const { rows: cards, note } = oneSide(picks.map(pick => nhlPriceCard(pick, now))
    .filter(card => card != null).sort((a, b) => b.ev - a.ev),
  card => rowClaim({ sport: 'NHL', matchup: card.pick.matchup, pick: `${card.team} ${card.label}`, market: moneyline ? 'moneyline' : 'spread' }), 'our NHL model');
  const name = moneyline ? 'NHL moneylines' : 'NHL puck lines';
  section.innerHTML = cards.length ? `${stripHead(`${name} our model likes`, `The model gives these a better chance than the price needs. No money on these. ${LEAN_RECORDS.NHL}`, `${id}-title`)}
    <div class="sim-strip-grid">${cards.map(({pick, team, label, limit, odds, probability, required, stamp, opposite, ev}) => stripRow({
      visual: teamLogoHtml(findTeam('NHL', team), team, 'md'),
      title: `${team} ${label}`,
      meta: gameAndTime(pick.matchup, pick.start_time),
      note: `${pct(probability)} to ${moneyline ? 'win' : 'cover'}. ${limit == null ? `The price needs ${pct(required)}.` : `Good down to ${formatAmericanOddsValue(limit)}.`}`,
      price: formatAmericanOddsValue(odds),
      more: `<p>${opposite ? 'The model thinks the other side is likelier, but this price pays enough to make up for it. ' : ''}At this price it needs ${pct(required)} to break even, so the model expects ${ev < 0.001 ? 'under 0.1%' : formatEvValue(ev)} on the bet.</p><p>${pick.odds_source === 'draftkings' ? 'DraftKings' : 'Odds'} price from ${escapeHtml(stamp)}. This model has a short track record.</p>`,
    })).join('')}</div>${note}`
    : note || `<p class="strip-none" id="${id}-title"><strong>${name}</strong> None today has a better chance than its price needs.</p>`;
}

let simulatorLedger: SimulatorLedger | null = null;
let simulatorFetchFailed = false;

async function refreshSimulatorResearch(): Promise<void> {
  const data = await fetchJsonWithTimeout<SimulatorLedger>('./data/simulator_research/ledger.json', 'no-cache');
  simulatorFetchFailed = !Array.isArray(data?.picks);
  if (!simulatorFetchFailed) simulatorLedger = data;
  // Its sides decide which leans can show, so the whole tab follows it.
  if (homeTabActive()) renderHome();
  else {
    renderSimulatorResearch();
    renderFilters();
  }
}

function simulatorModePicks(): SimulatorPick[] {
  return (simulatorLedger?.picks ?? []).filter(pick => isSimulatorProp(pick) === (activePickMode === 'player'));
}

function simulatorPickVisual(pick: SimulatorPick): string {
  const sport = simulatorSport(pick);
  if (isSimulatorProp(pick)) {
    const name = pick.title.replace(/\s+(?:Over|Under)\b.*$/i, '').trim() || pick.title;
    return playerFaceHtml(headshotUrl(sport, pick.settle?.athlete_id), name);
  }
  const team = pickedTeam({ sport, pick: pick.title, matchup: pick.matchup });
  return teamLogoHtml(team, team?.name || pick.title, 'md');
}

function simulatorStatus(pick: SimulatorPick): { label: string; tone: string } {
  const outcome = pick.result?.outcome;
  const units = pick.result?.units ?? 0;
  if (outcome === 'win') return { label: `Won +${units.toFixed(2)}u`, tone: 'win' };
  if (outcome === 'loss') return { label: `Lost ${units.toFixed(2)}u`, tone: 'loss' };
  if (outcome === 'push') return { label: 'Push', tone: 'push' };
  if (outcome === 'void') return { label: 'Void', tone: 'push' };
  const tip = new Date(pick.tip).getTime();
  return Number.isFinite(tip) && tip <= Date.now()
    ? { label: 'Waiting on the final', tone: 'live' }
    : { label: '', tone: 'open' };
}

/** The last day Simulator posted player props. They were graded to the end and hadn’t beaten their prices. */
const SIMULATOR_PROPS_ENDED = '2026-12-25';

function renderSimulatorResearch(): void {
  const section = document.getElementById('simulator-research');
  if (!section) return;
  const filtered = simulatorModePicks().filter(pick =>
    !activeFilters.size || activeFilters.has('Simulator') || activeFilters.has(simulatorSport(pick)));
  section.hidden = Boolean(activeFilters.size && !activeFilters.has('Simulator') && !filtered.length);
  if (section.hidden) return;
  // The selected date's card, or the most recent card before it so the
  // strip never sits empty while Simulator has yet to post today.
  const ended = activePickMode === 'player' && selectedDate >= SIMULATOR_PROPS_ENDED && !filtered.some(pick => pick.date === selectedDate);
  const cardDate = filtered.some(pick => pick.date === selectedDate)
    ? selectedDate
    : ended ? '' : filtered.map(pick => pick.date).filter(date => date <= selectedDate).sort().at(-1) || '';
  const dated = filtered.filter(pick => pick.date === cardDate)
    .sort((left, right) => left.tip.localeCompare(right.tip) || left.title.localeCompare(right.title));
  const records = [
    ['Posted before the game', filtered.filter(pick => pick.source_origin === 'pregame')],
    ['Saved here before the game', filtered.filter(pick => pick.ingestion === 'pregame')],
    ['Added afterwards from Simulator’s history', filtered.filter(pick => pick.source_origin === 'retrospective')],
  ] as const;
  const heading = ended ? 'Simulator props' : activePickMode === 'player' ? 'Simulator props of the day' : 'Simulator bets of the day';
  const message = simulatorFetchFailed ? 'Couldn’t load the Simulator picks.' : '';
  const empty = !simulatorLedger && !simulatorFetchFailed ? 'Loading Simulator picks…' : message || ended ? '' : 'No Simulator picks yet.';
  const dateNote = ended ? `It stopped posting player props on ${dateLabel(SIMULATOR_PROPS_ENDED)} because they weren’t beating their prices. `
    : !cardDate || cardDate === selectedDate ? '' : `From ${dateLabel(cardDate)}, the latest it has posted. `;
  section.innerHTML = `${stripHead(heading, `${dateNote}${simulatorLedger ? `Record: ${simulatorRecord(records[0][1])}.` : ''}`)}
    ${message ? `<p class="research-board-note">${message}</p>` : ''}
    <div class="sim-strip-grid">${dated.length ? dated.map(pick => {
      const status = simulatorStatus(pick);
      const saved = pick.source_origin === 'retrospective' ? 'Added afterwards from Simulator’s history.'
        : pick.ingestion === 'pregame' ? '' : 'Saved here after the game had started.';
      return stripRow({
        visual: simulatorPickVisual(pick),
        title: pick.title,
        meta: `${sportName(simulatorSport(pick))}, ${gameAndTime(pick.matchup, pick.tip)}`,
        price: pick.odds > 0 ? `+${pick.odds}` : String(pick.odds),
        fair: pick.result || isSimulatorProp(pick) ? '' : fairNoteFor({ sport: simulatorSport(pick), matchup: pick.matchup, pick: pick.title, odds: pick.odds, market: 'spread' }),
        status: status.label,
        tone: status.tone,
        more: `<p>${escapeHtml(pick.projectionLabel)}. ${(pick.modelProbability * 100).toFixed(1)}% to ${isSimulatorProp(pick) ? 'hit' : 'cover'}. ${escapeHtml(simulatorGradeNote(pick.grade, simulatorLedger?.picks ?? []))}</p>${pick.evidence ? `<p>${escapeHtml(pick.evidence)}</p>` : ''}<p>${escapeHtml(bookLabel(pick.book))} price, posted ${escapeHtml(formatStart(pick.posted_at))}. ${saved}</p>`,
      });
    }).join('') : empty ? `<p class="research-empty">${empty}</p>` : ''}</div>
    ${simulatorLedger ? `<details class="research-reason sim-strip-more"><summary>How these are graded</summary><p>Each pick counts as one unit at the price it was posted with. PickLedger tracks them; it doesn’t bet them.</p><dl class="record-list">${records.map(([label, picks]) =>
      `<div><dt>${label}</dt><dd>${simulatorRecord(picks)}</dd></div>`).join('')}</dl></details>` : ''}`;
}

function renderResearchBoard(): void {
  const container = document.getElementById('research-board');
  if (!container) return;
  const pool = researchBoardPool();
  const history = researchHistoryPicks();
  const picks = filteredResearchPicks().filter(pick => pickDateKey(pick) === selectedDate).sort(compareHomePickRows);
  container.hidden = activePickMode !== 'team';
  if (activePickMode !== 'team') return;
  const facetPool = getResearchPicks().filter(pick => (
    activeFilters.size === 0 || activeFilters.has(pick.sport) || activeFilters.has(sourceName(pick))
  ));
  const decisionCounts = researchDecisionCounts(facetPool);
  const settled = history.filter(isSettledPick);
  const stats = statsFor(settled);
  const record = stats.total
    ? `${stats.wins}–${stats.losses}${stats.pushes ? `–${stats.pushes}` : ''}`
    : history.some(isOpenPick) ? 'None of these have finished yet' : 'No finished tips yet';
  const records = sourceRecordLines(history, selectedDate || centralDateKey());
  const groups = new Map<string, Pick[]>();
  picks.forEach(pick => groups.set(gameKey(pick), [...(groups.get(gameKey(pick)) || []), pick]));
  const kinds = RESEARCH_DECISION_FILTERS.filter(filter => filter !== 'STAKED' && decisionCounts[filter] > 0).length;
  container.innerHTML = `${stripHead('Tips from other sites', 'Scores24, Forebet and others. We grade every tip, but none of them count as our bets.')}
    ${kinds > 1 || researchDecisionFilter !== 'STAKED' ? `<div class="research-filter-row" role="group" aria-label="Which tips to show">
      ${RESEARCH_DECISION_FILTERS.map(filter => (
        `<button type="button" class="rank-filter-btn ${researchDecisionFilter === filter ? 'active' : ''}" data-research-decision="${escapeHtml(filter)}" aria-pressed="${researchDecisionFilter === filter}"><span class="rank-filter-label">${escapeHtml(filter === 'STAKED' ? 'Bets and leans' : callWord(filter))}</span><span class="rank-filter-count">${decisionCounts[filter]}</span></button>`
      )).join('')}
    </div>` : ''}
    ${stats.total ? `<dl class="record-list">${records.map(item => `<div><dt>${item.label}</dt><dd>${escapeHtml(item.text)}</dd></div>`).join('')}</dl>` : `<p class="research-board-note">${escapeHtml(record)}.</p>`}
    <div class="research-grid">${[...groups.values()].sort(compareGameStartAsc).map(gamePicks => `<article class="home-game-card"><header class="home-game-top">${gameMatchupHtml(gamePicks[0])}<div class="home-game-side">${homeScoreChipHtml(homeScores.get(gameKey(gamePicks[0])), gamePicks[0].start_time, gameName(gamePicks[0]))}</div></header>${gamePicks.map(pick => {
      const decision = dailyDecision(pick);
      const settled = pick.result !== 'pending';
      const tone = pick.result === 'win' ? 'positive' : pick.result === 'loss' ? 'negative' : 'neutral';
      const why = pick.reason || pick.rationale;
      return `<div class="home-feed-row result-${escapeHtml(pick.result)}"><div class="home-feed-row-body"><div class="home-feed-row-pick">${escapeHtml(pickSelectionText(pick))}</div><div class="home-feed-row-meta">${escapeHtml(sourceLabel(sourceName(pick)))}</div>${why ? `<details class="research-reason"><summary>Details</summary><p>${escapeHtml(why)}</p></details>` : ''}</div><div class="home-feed-row-side"><span class="home-feed-row-price">${escapeHtml(pick.odds == null ? '' : formatOdds(pick))}</span>${settled || decision !== 'BET' ? `<span class="home-feed-row-pl ${tone}">${escapeHtml(settled ? RESULT_WORDS[pick.result] ?? pick.result : callWord(decision))}</span>` : ''}</div></div>`;
    }).join('')}</article>`).join('') || `<p class="research-empty">${getHideScrapedPicks() ? 'Tips from other sites are turned off in Options.' : researchDecisionFilter !== 'STAKED' || pool.length ? 'None match this filter.' : 'None for this day yet.'}</p>`}</div>`;
  container.querySelectorAll<HTMLButtonElement>('[data-research-decision]').forEach(button => {
    button.addEventListener('click', () => {
      setResearchDecisionFilter(button.dataset.researchDecision || 'STAKED');
    });
  });
}

// --- Market lanes ---------------------------------------------------------
// A game card used to be one flat column of rows: ten picks from six sources
// with nothing saying which ones were even betting the same thing. Lanes group
// a card's picks by the market they bet and then by the side each source takes,
// so a card answers "what do they like, and where do they disagree" without
// reading every row. Everything is derived from the pick itself — the stamped
// market type when an in-house model publishes one, the selection text when a
// scraper feed does not — so a new league or an unorthodox market lands in a
// labelled lane instead of distorting the layout.

type LaneTone = 'consensus' | 'split' | 'stack' | 'solo';

interface MarketFamily {
  key: string;
  label: string;
  order: number;
  // Exclusive markets have mutually exclusive sides: two sources on opposite
  // sides genuinely contradict each other. Non-exclusive lanes (innings, props,
  // leftovers) just stack unrelated bets, so multiple sides are not a conflict.
  exclusive: boolean;
}

interface MarketSide {
  key: string;
  label: string;
  picks: Pick[];
}

interface MarketGroup {
  key: string;
  label: string;
  exclusive: boolean;
  sides: MarketSide[];
  sourceCount: number;
  pickCount: number;
  showSides: boolean;
  tone: LaneTone;
  badge: string;
}

interface MarketLane {
  key: string;
  label: string;
  order: number;
  groups: MarketGroup[];
  sourceCount: number;
  pickCount: number;
  tone: LaneTone;
  badge: string;
  mix: string;
  wide: boolean;
}

interface MarketSlot {
  laneKey: string;
  laneLabel: string;
  laneOrder: number;
  groupKey: string;
  groupLabel: string;
  exclusive: boolean;
  sideKey: string;
  sideLabel: string;
}

const MARKET_FAMILIES: Record<string, MarketFamily> = {
  moneyline: { key: 'moneyline', label: 'Moneyline', order: 1, exclusive: true },
  spread: { key: 'spread', label: 'Spread', order: 2, exclusive: true },
  total: { key: 'total', label: 'Total', order: 3, exclusive: true },
  team_total: { key: 'team_total', label: 'Team total', order: 4, exclusive: true },
  f5_side: { key: 'f5_side', label: 'First 5 winner', order: 5, exclusive: true },
  f5_total: { key: 'f5_total', label: 'First 5 total', order: 6, exclusive: true },
  inning: { key: 'inning', label: 'Innings', order: 7, exclusive: false },
  prop: { key: 'prop', label: 'Props', order: 8, exclusive: false },
  other: { key: 'other', label: 'Other', order: 9, exclusive: false },
};

const MARKET_TYPE_FAMILIES: Record<string, string> = {
  h2h: 'moneyline', moneyline: 'moneyline', ml: 'moneyline', '1x2': 'moneyline', money_line: 'moneyline',
  spread: 'spread', spreads: 'spread', handicap: 'spread', run_line: 'spread', runline: 'spread', puck_line: 'spread',
  total: 'total', totals: 'total', over_under: 'total', game_total: 'total',
  team_total: 'team_total', team_totals: 'team_total',
  f5_side: 'f5_side', f5_total: 'f5_total',
  no_run_inning: 'inning', inning: 'inning',
  player_props: 'prop', player_prop: 'prop',
  external_player_prop: 'prop',
  // "Brewers to win and over 7.5 runs" is two markets in one ticket; it belongs
  // beside the other oddities rather than pretending to be a team total.
  compound: 'other',
};

// Stat nouns that turn a "total" into a prop — "Mets Total Hits - Under 5.5"
// is a team prop, not the game total. Runs, points and goals stay off the list
// on purpose: those are the units a game or team total is quoted in, so
// matching them would swallow every legitimate total.
const PROP_STAT_PATTERN = /(?:^| )(hits?|strikeouts?|walks?|home runs?|rbis?|bases|rebounds?|assists?|threes?|3pm|corners?|cards?|saves?|steals?|blocks?|touchdowns?|yards?|shots?)(?: |$)/;

const MARKET_TOKEN_CASING: Record<string, string> = {
  rbi: 'RBI', rbis: 'RBIs', ml: 'ML', hr: 'HR', pra: 'PRA', f5: 'F5', '3pm': '3PM', ks: 'Ks',
};

function humanizeMarketToken(value: unknown): string {
  return String(value ?? '')
    .trim()
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .split(' ')
    .filter(Boolean)
    .map(word => MARKET_TOKEN_CASING[word.toLowerCase()] || word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ');
}

function truncateLabel(value: string, max: number): string {
  const text = String(value || '').trim();
  return text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text;
}

// The matchup is already the card's title, so it only adds noise inside a lane.
function pickSelectionText(pick: Pick): string {
  return rawSelectionText(pick).replace(/\(([+-]?\d+)[.,](\d+)\)/g, '$1.$2'); // some feeds write "(49,5)"
}

/** Drops a trailing "(Away @ Home)"; the game is always shown next to the pick. */
function withoutMatchup(value: string): string {
  const text = value.trim();
  return text.replace(/\s*\([^()]*(?:\([^()]*\)[^()]*)*(?:\bvs\.?\b|@)[^()]*(?:\([^()]*\)[^()]*)*\)\s*$/i, '').trim() || text;
}

function rawSelectionText(pick: Pick): string {
  const stripped = withoutMatchup(String(pick.pick || ''));
  const player = String(pick.player || pick.player_name || '').trim();
  if (!player) return stripped;
  const escaped = player.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return stripped.replace(new RegExp(`^(${escaped}\\s+)\\1`, 'i'), '$1');
}

function textNamesTeam(normalizedText: string, team: string): boolean {
  const token = canonicalTeamToken(team);
  if (!token) return false;
  return new RegExp(`(?:^| )${token.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?: |$)`).test(normalizedText);
}

// Scraper feeds ship no market type, so the selection text is the only signal:
// "Aces -11.5", "Total Under (9,5)", "Seattle Mariners to Win" all arrive bare.
function marketFamilyFromSelection(selection: string, teams: [string, string] | null): string {
  // "Over 11.5 runs to hit" is SportyTrader's phrasing for a game total; left in
  // place the trailing "hit" reads as a hits prop and hides the pick from the
  // total lane it belongs to.
  const text = normalizeTeam(selection).replace(/(?:^| )to hit(?= |$)/, '');
  const named = Boolean(teams && teams.some(team => textNamesTeam(text, team)));
  // Only the no-run-inning market and bare "Inning N" selections: a specialty
  // like "Both Teams To Score 3+ Runs in 1st 7 Innings" is not that market.
  if (/(?:^| )no run(?: |$)/.test(text) || /^inning \d/.test(text)) return 'inning';
  if (/(?:^| )(?:f5|first five|1st 5)(?: |$)/.test(text)) {
    return /(?:^| )(?:over|under|total)(?: |$)/.test(text) ? 'f5_total' : 'f5_side';
  }
  if (PROP_STAT_PATTERN.test(text)) return 'prop';
  if (/(?:^| )(?:handicap|spread|run line|puck line)(?: |$)/.test(text)) return 'spread';
  if (/(?:^| )(?:over|under|total)(?: |$)/.test(text)) return named ? 'team_total' : 'total';
  if (/(?:^| )(?:ml|moneyline|money line|to win|win the match|draw|tie)(?: |$)/.test(text)) return 'moneyline';
  // Runs last so an explicit market word always wins: normalizeTeam strips the
  // sign, so this one test reads the raw selection.
  if (/[+-]\s?\d/.test(selection)) return 'spread';
  return named ? 'moneyline' : 'other';
}

function marketFamilyFor(pick: Pick, selection: string): MarketFamily {
  const stamped = String(pick.market || pick.market_type || '').trim().toLowerCase();
  const mapped = MARKET_TYPE_FAMILIES[stamped];
  if (mapped) return MARKET_FAMILIES[mapped];
  return MARKET_FAMILIES[marketFamilyFromSelection(selection, teamsForPick(pick))] || MARKET_FAMILIES.other;
}

// The side is what two sources actually agree or disagree about. "Aces -11.5"
// and "Tempo +11.5" are opposite sides of one spread; "Under 173.5" and
// "Under 176.5" are the same side at different lines.
function marketSideFor(pick: Pick, family: MarketFamily, selection: string): { key: string; label: string } {
  const text = normalizeTeam(selection);
  const teams = teamsForPick(pick);
  const named = teams?.find(team => textNamesTeam(text, team)) || '';
  const overUnder = /(?:^| )over(?: |$)/.test(text) ? 'Over' : /(?:^| )under(?: |$)/.test(text) ? 'Under' : '';
  if ((family.key === 'total' || family.key === 'f5_total') && overUnder) {
    return { key: overUnder.toLowerCase(), label: overUnder };
  }
  if (family.key === 'team_total') {
    const team = named || String(pick.team || '').trim();
    if (team) return { key: `${canonicalTeamToken(team)}:${overUnder}`.toLowerCase(), label: `${team} ${overUnder}`.trim() };
  }
  if (family.key === 'moneyline' || family.key === 'spread' || family.key === 'f5_side') {
    if (named) return { key: canonicalTeamToken(named), label: named };
    // The soccer feeds call the same outcome "Draw" and "Tie"; one side key
    // keeps a three-way market from looking like a four-way split.
    if (/(?:^| )(?:draw|tie)(?: |$)/.test(text)) return { key: 'draw', label: 'Draw' };
  }
  const label = truncateLabel(selection, 34);
  return { key: text || label.toLowerCase(), label };
}

function teamMarketSlot(pick: Pick): MarketSlot {
  const selection = pickSelectionText(pick);
  const family = marketFamilyFor(pick, selection);
  const side = marketSideFor(pick, family, selection);
  return {
    laneKey: family.key,
    laneLabel: family.label,
    laneOrder: family.order,
    groupKey: '',
    groupLabel: '',
    exclusive: family.exclusive,
    sideKey: side.key,
    sideLabel: side.label,
  };
}

const STAT_NAMES: Record<string, string> = {
  points: 'Points', totalRebounds: 'Rebounds', assists: 'Assists', three_pointers_made: 'Threes', steals: 'Steals', blocks: 'Blocks',
  points_rebounds: 'Points + rebounds', points_assists: 'Points + assists', points_rebounds_assists: 'Points + rebounds + assists',
  rebounds_assists: 'Rebounds + assists', steals_blocks: 'Steals + blocks',
};

function playerStatLabel(pick: Pick): string {
  const named = STAT_NAMES[String(pick.stat_key || '')];
  if (named) return named;
  const fromKey = humanizeMarketToken(pick.stat_key);
  if (fromKey && !/^player props?$/i.test(fromKey)) return fromKey;
  const player = String(pick.player || pick.player_name || '').trim();
  let raw = String(pick.stat || pick.stat_label || '').trim();
  if (player && raw.toLowerCase().startsWith(player.toLowerCase())) {
    raw = raw.slice(player.length).replace(/^[:\-|]+/, '').trim();
  }
  raw = raw.replace(/\s*o\/u\s*$/i, '').trim();
  const fromStat = humanizeMarketToken(raw);
  if (fromStat && !/^player props?$/i.test(fromStat)) return fromStat;
  const stamped = humanizeMarketToken(pick.market_type ?? pick.market);
  if (stamped && !/^player props?$/i.test(stamped)) return stamped;
  const trailing = pickSelectionText(pick).replace(/^.*?\b(?:over|under)\b\s*[\d.]*\s*/i, '').trim();
  return truncateLabel(trailing || 'Prop', 28);
}

// Player props compare within one player's stat line: two sources on Soto's
// walks contradict each other, Soto's walks and Judge's bases do not.
function playerMarketSlot(pick: Pick): MarketSlot {
  const stat = playerStatLabel(pick);
  const selection = pickSelectionText(pick);
  // An unnamed prop still needs a group label, or the sub-header renders blank.
  const player = String(pick.player || pick.player_name || '').trim() || truncateLabel(selection, 28);
  const text = normalizeTeam(selection);
  const side = /(?:^| )over(?: |$)/.test(text) ? 'Over' : /(?:^| )under(?: |$)/.test(text) ? 'Under' : '';
  return {
    laneKey: stat.toLowerCase(),
    laneLabel: stat,
    laneOrder: playerModelRank(pick) ?? 9999,
    groupKey: player.toLowerCase(),
    groupLabel: player,
    exclusive: true,
    sideKey: side.toLowerCase() || truncateLabel(text, 34),
    sideLabel: side || truncateLabel(selection, 34),
  };
}

function distinctSources(picks: Pick[]): number {
  return new Set(picks.map(sourceName)).size;
}

function marketGroupTone(sides: MarketSide[], exclusive: boolean, picks: Pick[]): { tone: LaneTone; badge: string } {
  const sources = distinctSources(picks);
  if (sides.length <= 1) {
    if (sources > 1) return { tone: 'consensus', badge: `${sources} sources agree` };
    // One source quoting the same side at several lines is a ladder, not agreement.
    return { tone: 'solo', badge: '' };
  }
  // Two no-run-inning bets are two bets, never two "sides", so non-exclusive
  // lanes are settled before any talk of splits.
  if (!exclusive) return { tone: 'stack', badge: '' };
  // A model that grades both sides of a market (mlb_new publishes an
  // evaluation for each moneyline) is showing its board, not disagreeing with
  // anyone. A split needs two sources actually taking opposite sides.
  if (sources < 2) return { tone: 'solo', badge: '' };
  const counts = sides.map(side => distinctSources(side.picks)).sort((left, right) => right - left);
  return { tone: 'split', badge: `Split ${counts.join('\u2013')}` };
}

function rollupTone(tones: LaneTone[]): LaneTone {
  if (tones.includes('split')) return 'split';
  if (tones.includes('consensus')) return 'consensus';
  if (tones.includes('stack')) return 'stack';
  return 'solo';
}

function buildMarketLanes(picks: Pick[]): MarketLane[] {
  const slotFor = activePickMode === 'player' ? playerMarketSlot : teamMarketSlot;
  const lanes = new Map<string, {
    label: string;
    order: number;
    groups: Map<string, { label: string; exclusive: boolean; sides: Map<string, MarketSide> }>;
  }>();

  picks.forEach(pick => {
    const slot = slotFor(pick);
    const lane = lanes.get(slot.laneKey) || { label: slot.laneLabel, order: slot.laneOrder, groups: new Map() };
    lane.order = Math.min(lane.order, slot.laneOrder);
    const group = lane.groups.get(slot.groupKey)
      || { label: slot.groupLabel, exclusive: slot.exclusive, sides: new Map() };
    const side = group.sides.get(slot.sideKey) || { key: slot.sideKey, label: slot.sideLabel, picks: [] };
    side.picks.push(pick);
    group.sides.set(slot.sideKey, side);
    lane.groups.set(slot.groupKey, group);
    lanes.set(slot.laneKey, lane);
  });

  return [...lanes.entries()].map(([key, lane]) => {
    const groups: MarketGroup[] = [...lane.groups.entries()].map(([groupKey, group]) => {
      const sides = [...group.sides.values()]
        .map(side => ({ ...side, picks: [...side.picks].sort(compareHomePickRows) }))
        .sort((left, right) => (
          distinctSources(right.picks) - distinctSources(left.picks)
          || right.picks.length - left.picks.length
          || left.label.localeCompare(right.label)
        ));
      const groupPicks = sides.flatMap(side => side.picks);
      const { tone, badge } = marketGroupTone(sides, group.exclusive, groupPicks);
      return {
        key: groupKey,
        label: group.label,
        exclusive: group.exclusive,
        sides,
        sourceCount: distinctSources(groupPicks),
        pickCount: groupPicks.length,
        // A column per side only earns its header when the sides are rivals or
        // one of them stacks more than a single row.
        showSides: sides.length > 1 && (group.exclusive || sides.some(side => side.picks.length > 1)),
        tone,
        badge,
      };
    }).sort((left, right) => right.pickCount - left.pickCount || left.label.localeCompare(right.label));

    const lanePicks = groups.flatMap(group => group.sides.flatMap(side => side.picks));
    const laneSides = groups.flatMap(group => group.sides);
    const tone = rollupTone(groups.map(group => group.tone));
    const splitGroups = groups.filter(group => group.tone === 'split').length;
    // Only player lanes carry more than one group, and there a group is a
    // player — the roll-up counts them rather than repeating a side badge.
    const badge = groups.length === 1
      ? groups[0].badge
      : splitGroups ? `${splitGroups} split` : '';
    // Tallied by label, not by side, so a player lane reads "5 Under / 1 Over"
    // instead of listing each player's Under as its own entry.
    const mixCounts = new Map<string, number>();
    laneSides.forEach(side => mixCounts.set(side.label, (mixCounts.get(side.label) || 0) + side.picks.length));
    const mix = [...mixCounts.entries()]
      .sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]));
    return {
      key,
      label: lane.label,
      order: lane.order,
      groups,
      sourceCount: distinctSources(lanePicks),
      pickCount: lanePicks.length,
      tone,
      badge,
      // The side mix is the fastest read on the card: "3 Aces / 1 Tempo" says
      // more about a split than any badge can.
      mix: mix.length > 1 ? mix.slice(0, 3).map(([label, count]) => `${count} ${label}`).join(' / ') : '',
      // Only lanes that actually render facing columns need the full row; a
      // stacked lane in a half-width column wastes none of it.
      wide: groups.some(group => group.showSides) || lanePicks.length > 3,
    };
  }).sort((left, right) => left.order - right.order || right.pickCount - left.pickCount || left.label.localeCompare(right.label));
}

function marketSideHtml(side: MarketSide, showHead: boolean): string {
  return `${showHead ? `<div class="home-lane-side-head">${escapeHtml(side.label)}</div>` : ''}${side.picks.map(renderPickRow).join('')}`;
}

function marketGroupHtml(group: MarketGroup, showHead: boolean): string {
  // One pick already names its player.
  return `${showHead && (group.badge || group.pickCount > 1) ? `<div class="home-lane-group-title">${escapeHtml(group.label)}${group.badge ? `<span class="home-lane-badge tone-${group.tone}">${escapeHtml(group.badge)}</span>` : ''}</div>` : ''}${group.sides.map(side => marketSideHtml(side, group.showSides && group.sides.length > 1 && group.exclusive)).join('')}`;
}

function marketLaneHtml(lane: MarketLane): string {
  const showGroupHeads = lane.groups.length > 1;
  return `<section class="home-market-lane tone-${lane.tone}">
    <h5 class="home-lane-title">${escapeHtml(lane.label)}${lane.badge ? `<span class="home-lane-badge tone-${lane.tone}">${escapeHtml(lane.badge)}</span>` : ''}</h5>
    <div class="home-lane-rows">${lane.groups.map(group => marketGroupHtml(group, showGroupHeads)).join('')}</div>
  </section>`;
}

function teamLogoHtml(team: TeamInfo | null, label: string, size: 'xs' | 'sm' | 'md' | 'lg' = 'md'): string {
  const initials = teamInitials(team?.abbr || label);
  const style = ` style="--team:${accentColor(team)}"`;
  if (!team?.logo) return `<span class="team-logo is-${size} is-initials"${style} aria-hidden="true">${escapeHtml(initials)}</span>`;
  return `<span class="team-logo is-${size}"${style} aria-hidden="true"><img src="${escapeHtml(team.logo)}" alt="" loading="lazy" decoding="async" data-fallback="${escapeHtml(initials)}"></span>`;
}

function playerFaceHtml(url: string | null, name: string): string {
  const initials = teamInitials(name);
  if (!url) return `<span class="player-face is-initials" aria-hidden="true">${escapeHtml(initials)}</span>`;
  return `<span class="player-face" aria-hidden="true"><img src="${escapeHtml(url)}" alt="" loading="lazy" decoding="async" data-fallback="${escapeHtml(initials)}"></span>`;
}

// ESPN athlete ids are only known to be ESPN's for basketball rows.
const HEADSHOT_SPORTS = new Set(['NBA', 'WNBA', 'NBA SUMMER']);

function pickWhoHtml(pick: Pick): string {
  const sport = String(pick.sport || '');
  const player = String(pick.player || pick.player_name || '').trim();
  if (!player) return '';
  const team = findTeam(sport, pick.team);
  const url = HEADSHOT_SPORTS.has(sport) ? headshotUrl(sport, pick.player_id ?? pick.market_athlete_id) : null;
  return `<div class="pick-who">${playerFaceHtml(url, player)}<span class="pick-who-name">${escapeHtml(player)}</span>${team ? `<span class="pick-who-sub">${escapeHtml(team.abbr)}</span>` : ''}</div>`;
}

// When a row is posted as PASS or at 0u, the call its model or feed
// actually made, so a held BET no longer reads like nothing happened.
function heldCallHtml(pick: Pick): string {
  const posted = dailyDecision(pick);
  const units = Number(pick.units) || 0;
  if ((posted === 'BET' || posted === 'LEAN') && units > 0) return '';
  const call = originalCallDecision(pick);
  if (!call || posted === call) return '';
  const why = String(pick.staking_policy || '') === 'awaiting_approved_holdout'
    ? 'No money on it until this model has a track record.'
    : pick.scraped === true || pick.scraped_tip_demoted === true
      ? 'A tip from another site. We only track how it does.'
      : 'No money on it under our betting rules.';
  return `<div class="held-call">The source called it a ${callWord(call).toLowerCase()}. ${escapeHtml(why)}</div>`;
}

function gameMatchupHtml(pick: Pick): string {
  const game = gameTeams(pick);
  if (!game || (!game.away && !game.home)) return `<h4 class="home-game-title">${escapeHtml(gameName(pick).replace(' @ ', ' at '))}</h4>`;
  const side = (team: TeamInfo | null, label: string): string => `<span class="game-side">${teamLogoHtml(team, label, 'sm')}${escapeHtml(team?.name || label)}</span>`;
  return `<h4 class="home-game-title game-matchup">${side(game.away, game.awayLabel)}<span class="game-at">at</span>${side(game.home, game.homeLabel)}</h4>`;
}

function installImageFallbacks(): void {
  document.addEventListener('error', event => {
    const image = event.target;
    if (!(image instanceof HTMLImageElement) || image.dataset.fallback == null) return;
    const wrap = image.parentElement;
    if (!wrap) return;
    wrap.classList.add('is-initials');
    wrap.textContent = image.dataset.fallback;
  }, true);
}

function renderGameCard(picks: Pick[]): string {
  const sortedPicks = [...picks].sort(compareHomePickRows);
  const lanes = buildMarketLanes(sortedPicks);
  const stats = statsFor(picks);
  const pending = stats.pending > 0;
  const staked = picks.some(pick => Number(pick.units) > 0);
  const start = picks.map(pick => pick.start_time).filter(Boolean).sort()[0];
  const scoreInfo = homeScores.get(gameKey(picks[0]));
  const scoreChip = homeScoreChipHtml(scoreInfo, start, gameName(picks[0]));
  // Final on the scoreboard but not yet graded here.
  const grading = pending && scoreInfo?.tone === 'final';
  const outcome = pending ? grading ? '<span class="home-game-record">Waiting to be graded</span>' : ''
    : `<span class="home-game-record ${trackedUnitsClass(stats)}">${stats.wins}\u2013${stats.losses}${stats.pushes ? `\u2013${stats.pushes}` : ''}${stats.priced && staked ? `, ${trackedUnits(stats)}` : ''}</span>`;
  return `<article class="home-game-card status-${statusClass(picks)}">
    <header class="home-game-top">${gameMatchupHtml(picks[0])}<div class="home-game-side">${scoreChip}${outcome}</div></header>
    <div class="home-market-lanes">${lanes.length ? lanes.map(marketLaneHtml).join('') : sortedPicks.map(renderPickRow).join('')}</div>
  </article>`;
}

// Quarter-Kelly is a display-only stake suggestion on a 100u bankroll; the
// tracked flat records elsewhere stay on their own units.
function quarterKellyLabel(pick: Pick): string {
  if (pick.result !== 'pending') return '';
  const decision = boardDecision(pick);
  if (decision !== 'BET' && decision !== 'LEAN') return '';
  const recommended = Number(pick.recommended_units ?? (pick.quarter_kelly != null ? Number(pick.quarter_kelly) * 100 : NaN));
  if (!Number.isFinite(recommended) || recommended <= 0) return '';
  return `${Number(recommended.toFixed(1))}u suggested`;
}

function pickToPrice(pick: Pick): PickToPrice | null {
  const teams = gameTeams(pick);
  if (!teams) return null;
  const selection = pickSelectionText(pick);
  return {
    sport: pick.sport, away: teams.awayLabel, home: teams.homeLabel, family: marketFamilyFor(pick, selection).key, selection,
    player: String(pick.player || pick.player_name || '').trim() || undefined, stat: String(pick.stat_key || pick.stat || pick.market || ''),
  };
}

function pickClaim(pick: Pick): Claim | null {
  const priced = pickToPrice(pick);
  return priced && claimOf(priced);
}

/** What this pick's price costs against the exchange's chance for the same line, while the game is still to start. */
function fairNoteHtml(pick: Pick): string {
  const games = currentFairGames();
  const priced = games.length && (pick.result ?? 'pending') === 'pending' ? pickToPrice(pick) : null;
  const side = priced && fairForPick(games, priced);
  if (!side) return '';
  const fair = signedOdds(fairOdds(side.chance));
  if (pick.odds == null) return `<p class="fair-note neutral">Fair price: ${fair}.</p>`;
  const value = betValue(side.chance, pick.odds);
  const at = signedOdds(pick.odds);
  return priceWord(value) === 'good' ? `<p class="fair-note positive">Good price: ${at} for a bet worth ${fair}.</p>`
    : priceWord(value) === 'fair' ? `<p class="fair-note neutral">${at} is about fair.</p>`
      : `<p class="fair-note negative">${at} ${valueText(value).replace(/^C/, 'c')}. The fair price is ${fair}.</p>`;
}

/** A row that isn't a published pick: a Simulator bet, a Profit desk row or a parlay leg. */
interface LooseRow { sport: unknown; matchup: unknown; pick: unknown; odds?: unknown; market?: unknown; player?: unknown }

function rowPick(row: LooseRow): Pick {
  return {
    sport: String(row.sport || ''), matchup: String(row.matchup || '').replace(' at ', ' @ '), pick: String(row.pick || ''), odds: Number(row.odds) || null,
    market: String(row.market || ''), player: String(row.player || ''), result: 'pending',
  } as unknown as Pick;
}

function fairNoteFor(row: LooseRow): string {
  return fairNoteHtml(rowPick(row));
}

function rowClaim(row: LooseRow): Claim | null {
  return pickClaim(rowPick(row));
}

/** The night's alt lines on the Home tab, and any good prices. */
function renderHomeFair(): void {
  const lines = document.getElementById('home-alts');
  if (lines) lines.innerHTML = selectedDate === centralDateKey() ? nightlySections(false) : '';
  const container = document.getElementById('home-fair');
  if (!container) return;
  const good = goodNow(fairSides(currentFairGames())).filter(side => !homeSides.against(fairSideClaim(side))).slice(0, 3);
  container.hidden = !good.length || (selectedDate !== centralDateKey());
  if (container.hidden) { container.innerHTML = ''; return; }
  container.innerHTML = `${stripHead('Good prices now', 'A sportsbook is paying more for these than they’re worth.')}<div class="sim-strip-grid">${good.map(side => stripRow({
    title: side.title, meta: gameAndTime(gameTitle(side.game), side.game.start), price: signedOdds(side.prices[0].odds), status: side.prices[0].book,
    note: `${valueText(side.prices[0].value)}. The fair price is ${signedOdds(fairOdds(side.chance))}.`,
  })).join('')}</div><p class="sim-strip-more"><button type="button" class="link-btn" onclick="switchTab('fair')">All fair prices</button></p>`;
}

function renderPickRow(pick: Pick): string {
  const decision = boardDecision(pick);
  const other = overruled.get(pick.id);
  const isPlayer = activePickMode === 'player';
  const probability = pickProbability(pick);
  const forecast = probability == null ? '' :
    `${formatProbabilityValue(probability)} ${pick.market === 'spread' ? 'to cover' : 'to hit'}`;
  const details = pickExpandableDetails(pick);
  const hasResearch = Boolean(details.reason || details.factors.length);
  const expanded = hasResearch && expandedResearchPickKeys.has(pick.id);
  const researchAttrs = hasResearch
    ? ` data-research-pick-card="${escapeHtml(pick.id)}" role="button" tabindex="0" aria-expanded="${expanded}"`
    : '';
  const staked = decision !== 'PASS' && Number(pick.units) > 0;
  const settled = pick.result !== 'pending';
  const outcome = isUnsupportedPendingPick(pick) ? 'Not graded'
    : settled ? `${RESULT_WORDS[pick.result] ?? pick.result}${pick.price_verified === true && pick.pl ? ` ${signedUnits(pick.pl)}` : ''}`
      : staked ? `${pick.units}u bet` : decision === 'LEAN' ? 'Lean' : '';
  const tone = !settled ? staked ? 'is-staked' : 'neutral' : pick.result === 'win' ? 'positive' : pick.result === 'loss' ? 'negative' : 'neutral';
  const price = pick.odds != null || pick.line_source === 'reference' ? formatOdds(pick) : '';
  const who = pickWhoHtml(pick);
  const player = String(pick.player || pick.player_name || '').trim();
  const text = pickSelectionText(pick);
  const selection = who && text.toLowerCase().startsWith(`${player.toLowerCase()} `) ? text.slice(player.length + 1) : text;
  return `<div class="home-feed-row result-${pick.result}${isPlayer ? ' player-row' : ''}${hasResearch ? ' is-expandable' : ''}${expanded ? ' expanded' : ''}"${researchAttrs}>
    <div class="home-feed-row-body">${who}<div class="home-feed-row-pick">${escapeHtml(selection)}</div><div class="home-feed-row-meta">${escapeHtml([sourceLabel(sourceName(pick)), forecast, quarterKellyLabel(pick)].filter(Boolean).join(', '))}</div>${fairNoteHtml(pick)}${other ? `<div class="held-call">${escapeHtml(`${other.from[0].toUpperCase()}${other.from.slice(1)} has ${other.title}. We only back one side of a game, so this isn’t a lean.`)}</div>` : heldCallHtml(pick)}${researchDetailsHtml(pick, expanded)}</div>
    <div class="home-feed-row-side"><span class="home-feed-row-price">${escapeHtml(price)}</span>${outcome ? `<span class="home-feed-row-pl ${tone}">${escapeHtml(outcome)}</span>` : ''}</div>
  </div>`;
}

function bindResearchDetailCards(container: HTMLElement): void {
  container.querySelectorAll<HTMLElement>('[data-research-pick-card]').forEach(card => {
    const toggle = (): void => {
      const pickId = card.dataset.researchPickCard || '';
      if (!pickId) return;
      const expanded = !expandedResearchPickKeys.has(pickId);
      if (expanded) expandedResearchPickKeys.add(pickId);
      else expandedResearchPickKeys.delete(pickId);
      card.classList.toggle('expanded', expanded);
      card.setAttribute('aria-expanded', String(expanded));
      const label = card.querySelector<HTMLElement>('[data-player-expand-label]');
      if (label) label.textContent = expanded ? 'Hide details' : 'Details';
    };
    card.addEventListener('click', event => {
      if ((event.target as HTMLElement).closest('a, button, input, select, textarea, label')) return;
      toggle();
    });
    card.addEventListener('keydown', event => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault();
      toggle();
    });
  });
}

function bindPickCards(container: HTMLElement): void {
  bindResearchDetailCards(container);
}

function updateOverallStats(): void {
  const stats = statsFor(rankingScopedPicks(rankingViewPicks(getAllPicks())));
  const values: Record<string, string> = {
    'stat-wins': stats.wins.toLocaleString('en-US'),
    'stat-losses': stats.losses.toLocaleString('en-US'),
    'stat-pushes': stats.pushes.toLocaleString('en-US'),
    'stat-pending': stats.pending.toLocaleString('en-US'),
    'stat-acc': stats.winRate == null ? '\u2013' : `${(stats.winRate * 100).toFixed(1)}%`,
    'stat-units': stats.priced ? trackedUnits(stats) : 'No prices',
    'stat-roi': stats.roi == null ? '\u2013' : `${(stats.roi * 100).toFixed(1)}%`,
  };
  Object.entries(values).forEach(([id, value]) => {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
  });
}

function rankingFilterButton(
  kind: 'sport' | 'source' | 'decision',
  value: string,
  label: string,
  count: number | null,
  active: boolean,
): string {
  const title = count == null ? '' : ` title="${count} ranked pick${count === 1 ? '' : 's'}"`;
  return `<button type="button" class="rank-filter-btn ${active ? 'active' : ''}" data-rank-${kind}="${escapeHtml(value)}" aria-pressed="${active}"${title}><span class="rank-filter-label">${escapeHtml(label)}</span>${count == null ? '' : `<span class="rank-filter-count">${count}</span>`}</button>`;
}

let rankMoreOpen = false;

function renderRankingFilters(comparablePicks: Pick[], scopedPicks: Pick[]): void {
  const container = document.getElementById('rank-filter-groups');
  if (!container) return;
  const pool = rankingPoolPicks(comparablePicks).filter(matchesRankingDecision);
  const { sports, sources } = rankingFacetCounts(pool);
  const available = rankingFacetCounts(rankingPoolPicks(comparablePicks));
  // A zero count explains the decision filter; removing its button hides the model.
  available.sports.forEach((_, sport) => { if (!sports.has(sport)) sports.set(sport, 0); });
  available.sources.forEach((_, source) => { if (!sources.has(source)) sources.set(source, 0); });
  // Busiest tag first: the models carrying real sample size are the ones worth
  // ranking, and alphabetical order buried them behind the scraper feeds.
  const byCount = (counts: Map<string, number>, selected: Set<string>): string[] => (
    // Selected tags stay listed even at zero so a selection is never invisible.
    [...new Set([...counts.keys(), ...selected])]
      .sort((left, right) => (counts.get(right) ?? 0) - (counts.get(left) ?? 0) || left.localeCompare(right))
  );
  const sportNames = byCount(sports, rankingSportFilters);
  const sourceNames = byCount(sources, rankingSourceFilters);
  const isPlayer = activePickMode === 'player';
  const decisionPool = rankingPoolPicks(comparablePicks).filter(pick => (
    matchesRankingSports(pick) && matchesRankingSources(pick)
  ));
  const decisionCounts = rankingDecisionCounts(decisionPool);

  const sourceWord = isPlayer ? 'model' : 'source';
  container.innerHTML = `<div class="rank-filter-row">
      <div class="rank-filter-pills" role="group" aria-label="Which picks count">
        <button type="button" class="rank-filter-btn ${rankingCallsView ? 'active' : ''}" data-rank-view="calls" aria-pressed="${rankingCallsView}"><span class="rank-filter-label">Every pick a ${sourceWord} made</span></button>
        <button type="button" class="rank-filter-btn ${rankingCallsView ? '' : 'active'}" data-rank-view="posted" aria-pressed="${!rankingCallsView}"><span class="rank-filter-label">Only our bets</span></button>
      </div>
    </div>
    <div class="rank-filter-row">
      <div class="rank-filter-pills" role="group" aria-label="Sport">
        ${rankingFilterButton('sport', 'ALL', 'All sports', null, rankingSportFilters.size === 0)}
        ${sportNames.map(sport => rankingFilterButton('sport', sport, filterLabel(sport), sports.get(sport) ?? 0, rankingSportFilters.has(sport))).join('')}
      </div>
    </div>
    <details class="rank-more"${rankMoreOpen ? ' open' : ''}>
      <summary>More filters</summary>
      <div class="rank-filter-row"><div class="rank-filter-row-label">Kind of call</div>
        <div class="rank-filter-pills" role="group" aria-label="Kind of call">${RANKING_DECISION_FILTERS.map(filter => rankingFilterButton(
          'decision',
          filter,
          filter === 'STAKED' ? 'Bets and leans' : callWord(filter),
          decisionCounts[filter],
          rankingDecisionFilter === filter,
        )).join('')}</div></div>
      <div class="rank-filter-row"><div class="rank-filter-row-label">${isPlayer ? 'Model' : 'Source'}</div>
        <div class="rank-filter-pills" role="group" aria-label="${isPlayer ? 'Model' : 'Source'}">
          ${rankingFilterButton('source', 'ALL', `All ${sourceWord}s`, null, rankingSourceFilters.size === 0)}
          ${sourceNames.length
            ? sourceNames.map(source => rankingFilterButton('source', source, sourceLabel(source), sources.get(source) ?? 0, rankingSourceFilters.has(source))).join('')
            : `<span class="rank-filter-empty">None yet</span>`}
        </div></div>
    </details>`;
  container.querySelector<HTMLDetailsElement>('.rank-more')?.addEventListener('toggle', event => {
    rankMoreOpen = (event.currentTarget as HTMLDetailsElement).open;
  });

  container.querySelectorAll<HTMLButtonElement>('[data-rank-sport]').forEach(button => {
    button.addEventListener('click', () => {
      toggleRankingSport(button.dataset.rankSport || 'ALL');
      renderRankings();
    });
  });
  container.querySelectorAll<HTMLButtonElement>('[data-rank-source]').forEach(button => {
    button.addEventListener('click', () => {
      toggleRankingSource(button.dataset.rankSource || 'ALL');
      renderRankings();
    });
  });
  container.querySelectorAll<HTMLButtonElement>('[data-rank-view]').forEach(button => {
    button.addEventListener('click', () => setRankingCallsView(button.dataset.rankView === 'calls'));
  });
  container.querySelectorAll<HTMLButtonElement>('[data-rank-decision]').forEach(button => {
    button.addEventListener('click', () => {
      setRankingDecisionFilter(button.dataset.rankDecision || 'STAKED');
    });
  });

  const summary = document.getElementById('rank-scope-summary');
  if (!summary) return;
  const scopedPool = rankingPoolPicks(scopedPicks);
  const scopedSources = new Set<string>();
  scopedPool.forEach(pick => rankingBucketNames(pick).forEach(name => scopedSources.add(name)));
  const chosen = [...[...rankingSportFilters].sort().map(filterLabel), ...[...rankingSourceFilters].sort()];
  const calls = rankingDecisionFilter === 'STAKED' ? 'bet or lean' : callWord(rankingDecisionFilter).toLowerCase();
  summary.textContent = `${countOf(scopedPool.length, 'picks')} from ${countOf(scopedSources.size, `${sourceWord}s`)}${chosen.length ? `: ${listWords(chosen)}` : ''}. ${rankingCallsView ? `Every ${calls}, counted as one unit each.` : 'Only picks we put money on.'} Units and return only count picks that had a real sportsbook price.`;
}

function renderRankings(): void {
  const allPicks = getAllPicks();
  const comparablePicks = rankingViewPicks(allPicks);
  const scopedPicks = rankingScopedPicks(comparablePicks);
  const scoped = rankingSportFilters.size > 0 || rankingSourceFilters.size > 0 || rankingDecisionFilter !== 'STAKED';
  updateOverallStats();
  renderRankingFilters(comparablePicks, scopedPicks);
  const rankingPicks = scopedPicks.filter(isSettledPick);
  const rankingTitle = document.getElementById('source-rankings-title');
  const bySource = new Map<string, Pick[]>();
  // Every source in scope gets a card, decided or not; stats below stay
  // settled-only so an open slate can never move a record.
  scopedPicks.forEach(pick => addPickToRankingBuckets(bySource, pick));
  const ranked = [...bySource.entries()].map(([source, picks]) => ({
    source,
    picks,
    stats: statsFor(picks.filter(isSettledPick)),
  }))
    .sort((a, b) => {
      // Fewer than 30 priced results cannot lead the board. A 3-0 run is
      // not a stake, and it should not wear a rank crown.
      const sample = (stats: Stats) => (stats.priced >= 30 ? 1 : 0);
      return sample(b.stats) - sample(a.stats)
        || (activePickMode === 'player'
          ? (b.stats.wins + b.stats.losses) - (a.stats.wins + a.stats.losses)
          : 0)
        || (b.stats.roi ?? -999) - (a.stats.roi ?? -999)
        || b.stats.net - a.stats.net
        || (b.stats.wins + b.stats.losses) - (a.stats.wins + a.stats.losses)
        || a.source.localeCompare(b.source);
    });
  const leaderboard = document.getElementById('leaderboard');
  if (leaderboard) {
    leaderboard.innerHTML = ranked.length ? `<div class="source-card source-head" aria-hidden="true"><span>${activePickMode === 'player' ? 'Model' : 'Source'}</span><span>Record</span><span>Won</span><span>Units</span><span>Return</span></div>${ranked.map(item => {
      const expanded = expandedSourceKeys.has(item.source);
      const records = sourceRecordLines(picksForRankingBucket(scopedPicks, item.source), centralDateKey());
      const { stats } = item;
      const openPicks = item.picks.filter(isOpenPick).length;
      const tone = trackedUnitsClass(stats);
      return `<article class="source-card ${expanded ? 'expanded' : ''}" data-source-card="${escapeHtml(item.source)}" role="button" tabindex="0" aria-expanded="${expanded}">
        <h3 class="card-name">${escapeHtml(sourceLabel(item.source))}</h3>
        ${stats.total ? `<span>${stats.wins.toLocaleString('en-US')}\u2013${stats.losses.toLocaleString('en-US')}</span><span>${stats.winRate == null ? '' : `${(stats.winRate * 100).toFixed(1)}%`}</span><span class="${tone}">${stats.priced ? signedUnits(stats.net) : ''}</span><span class="${tone}">${stats.roi == null ? '' : `${(stats.roi * 100).toFixed(1)}%`}</span>` : `<span class="source-waiting">${openPicks ? `${openPicks} open, none finished` : 'None finished'}</span>`}
        <div class="source-deep-dive"><dl class="record-list">${records.map(record => `<div><dt>${record.label}</dt><dd>${escapeHtml(record.text)}</dd></div>`).join('')}</dl><p>${escapeHtml(rankingBucketScopeLabel(item.source))}.${stats.total && stats.priced < 30 ? ' Fewer than 30 priced picks, so this can still swing a lot.' : ''}${stats.total && !stats.priced ? ' None had a real sportsbook price, so there are no units.' : ''}</p></div>
      </article>`;
    }).join('')}` : `<p class="research-empty">${scoped ? 'Nothing matches these filters.' : 'Records appear here once games finish.'}</p>`;
    bindSourceCards(leaderboard);
  }

  const bySport = groupPicksBy(rankingPicks, pick => pick.sport);
  const sportBoard = document.getElementById('sport-board');
  if (sportBoard) sportBoard.innerHTML = bySport.size ? `<table class="plain-table"><thead><tr><th scope="col">Sport</th><th scope="col">Record</th><th scope="col">Won</th><th scope="col">Units</th><th scope="col">Return</th></tr></thead><tbody>${[...bySport.entries()]
    .sort((left, right) => right[1].length - left[1].length || left[0].localeCompare(right[0]))
    .map(([sport, picks]) => {
      const stats = statsFor(picks);
      const tone = trackedUnitsClass(stats);
      return `<tr><th scope="row">${escapeHtml(sportName(sport))}</th><td>${stats.wins.toLocaleString('en-US')}\u2013${stats.losses.toLocaleString('en-US')}${stats.pushes ? `\u2013${stats.pushes}` : ''}</td><td>${stats.winRate == null ? '' : `${(stats.winRate * 100).toFixed(1)}%`}</td><td class="${tone}">${stats.priced ? trackedUnits(stats) : ''}</td><td class="${tone}">${stats.roi == null ? '' : `${(stats.roi * 100).toFixed(1)}%`}</td></tr>`;
    }).join('')}</tbody></table>` : `<p class="research-empty">${scoped ? 'Nothing matches these filters.' : 'Records appear here once games finish.'}</p>`;

  renderDayOfWeekTable(scopedPicks);
}

function bindSourceCards(leaderboard: HTMLElement): void {
  leaderboard.querySelectorAll<HTMLElement>('[data-source-card]').forEach(card => {
    const toggle = (): void => {
      const source = card.dataset.sourceCard || '';
      if (!source) return;
      const expanded = !expandedSourceKeys.has(source);
      if (expanded) expandedSourceKeys.add(source);
      else expandedSourceKeys.delete(source);
      card.classList.toggle('expanded', expanded);
      card.setAttribute('aria-expanded', String(expanded));
    };
    card.addEventListener('click', toggle);
    card.addEventListener('keydown', event => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault();
      toggle();
    });
  });
}

function renderDayOfWeekTable(comparablePicks: Pick[]): void {
  const container = document.getElementById('dow-model-breakdown');
  if (!container) return;
  const dayOrder = [1, 2, 3, 4, 5, 6, 0];
  const dayLabels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  const bySource = new Map<string, Pick[][]>();

  comparablePicks.filter(isDecidedPick).forEach(pick => {
    const day = parseDateKey(pickDateKey(pick))?.getDay();
    if (day == null) return;
    rankingBucketNames(pick).forEach(source => {
      const buckets = bySource.get(source) || Array.from({ length: 7 }, () => []);
      buckets[day].push(pick);
      bySource.set(source, buckets);
    });
  });

  const sources = [...bySource.keys()].sort((a, b) => a.localeCompare(b));
  if (!sources.length) {
    const scoped = rankingSportFilters.size > 0 || rankingSourceFilters.size > 0 || rankingDecisionFilter !== 'STAKED';
    container.innerHTML = `<p class="research-empty">${scoped ? 'Nothing matches these filters.' : 'Records appear here once games finish.'}</p>`;
    return;
  }

  container.innerHTML = `<table class="dow-table">
    <thead><tr><th>${activePickMode === 'player' ? 'Model' : 'Source'}</th>${dayLabels.map(day => `<th>${day}</th>`).join('')}</tr></thead>
    <tbody>${sources.map(source => `<tr><td class="dow-model-name">${escapeHtml(sourceLabel(source))}</td>${dayOrder.map(day => {
      const stats = statsFor(bySource.get(source)?.[day] || []);
      const decided = stats.wins + stats.losses;
      const rate = stats.winRate == null ? null : stats.winRate * 100;
      const tone = stats.priced < 30 || rate == null
        ? 'dow-cell-gray'
        : stats.roi != null && stats.roi > 0 && rate >= 55
          ? 'dow-cell-green'
          : stats.roi != null && stats.roi > 0
            ? 'dow-cell-yellow'
            : 'dow-cell-red';
      const text = rate == null ? '' : `${rate.toFixed(0)}%<span>${stats.wins}\u2013${stats.losses}</span>`;
      return `<td class="${tone}" title="${stats.priced} of ${decided} had a price">${text}</td>`;
    }).join('')}</tr>`).join('')}</tbody>
  </table>`;
}

function renderSearch(): void {
  const input = document.getElementById('search-input') as HTMLInputElement | null;
  const results = document.getElementById('search-results');
  const meta = document.getElementById('search-meta');
  if (!input || !results || !meta) return;
  ensureSelection();
  const query = input.value.trim().toLowerCase();
  const pending = getAllPicks().filter(pick => isOpenPick(pick) && pickDateKey(pick) === selectedDate);
  const itemLabel = activePickMode === 'player' ? 'props' : 'picks';
  if (!query) {
    meta.textContent = `${countOf(pending.length, `open ${itemLabel}`)} for ${dateLabel(selectedDate, true)}.`;
    results.innerHTML = '';
    return;
  }
  const picks = pending.filter(pick => [
    pick.pick,
    pick.player,
    pick.team,
    pick.market,
    pick.reason,
    pick.key_factors,
    sourceName(pick),
    pick.sport,
    pick.date,
    gameName(pick),
  ].some(value => detailValues(value).some(detail => detail.toLowerCase().includes(query))))
    .sort(comparePickActionableStart);
  meta.textContent = picks.length ? `${countOf(picks.length, `open ${itemLabel}`)} for ${dateLabel(selectedDate, true)}.` : '';
  results.innerHTML = picks.length
    ? `<div class="daily-bet-grid">${picks.map(pick => {
      const details = pickExpandableDetails(pick);
      const hasResearch = Boolean(details.reason || details.factors.length);
      const expanded = hasResearch && expandedResearchPickKeys.has(pick.id);
      return `<article class="home-feed-row search-card ${hasResearch ? 'is-expandable' : ''} ${expanded ? 'expanded' : ''}" ${hasResearch ? `data-research-pick-card="${escapeHtml(pick.id)}" role="button" tabindex="0" aria-expanded="${expanded}"` : ''}>
      <div class="home-feed-row-body"><h3 class="home-feed-row-pick">${escapeHtml(pickSelectionText(pick))}</h3><div class="home-feed-row-meta">${escapeHtml(`${sportName(pick.sport)}, ${gameAndTime(gameName(pick), pick.start_time)}`)}</div><div class="home-feed-row-meta">${escapeHtml(sourceLabel(sourceName(pick)))}</div>${researchDetailsHtml(pick, expanded)}</div>
      <div class="home-feed-row-side"><span class="home-feed-row-price">${escapeHtml(pick.odds == null ? '' : formatOdds(pick))}</span><span class="home-feed-row-pl neutral">${escapeHtml(callWord(dailyDecision(pick)))}</span></div>
    </article>`;
    }).join('')}</div>`
    : emptyNote(`No open ${itemLabel} for “${input.value.trim()}”`, `This only searches ${dateLabel(selectedDate, true)}. Change the day on Home to look at another one.`);
  bindPickCards(results);
}

function canonicalTeamForPick(pick: Pick, label: string): string {
  const target = normalizeTeam(label);
  const matched = teamsForPick(pick)?.find(team => {
    const normalized = normalizeTeam(team);
    return normalized === target || normalized.includes(target) || target.includes(normalized);
  });
  return canonicalTeamToken(matched || label);
}

function trendMarketScope(pick: Pick, selection: string): string {
  const lower = selection.toLowerCase();
  const inning = lower.match(/\binning\s*(\d+)|\b(\d+)(?:st|nd|rd|th)?\s+inning\b/);
  if (inning) return `inning:${inning[1] || inning[2]}`;
  if (/\bf5\b|first five/.test(lower)) return 'first-five';
  if (lower.includes('team total')) {
    return `team-total:${canonicalTeamForPick(pick, String(pick.team || selection.split(/team total/i)[0]))}`;
  }
  return 'full-game';
}

function canonicalTrendLine(value: string): string {
  const normalized = value.replace(',', '.');
  const numeric = Number(normalized);
  return Number.isFinite(numeric) ? String(numeric) : normalized;
}

function canonicalTrendSignal(pick: Pick): { key: string; label: string; pass: boolean } {
  const selection = pick.pick
    .replace(/\s+\([^()]*(?:@|vs\.?)\s+[^()]*\)\s*$/i, '')
    .trim();
  const pass = String(pick.decision || '').trim().toUpperCase() === 'PASS';
  const scope = trendMarketScope(pick, selection);
  const total = selection.match(/^(over|under)\s+(\d+(?:\.\d+)?)(?:\s+(?:points?|runs?|goals?))?$/i);
  if (total) return { key: `${scope}:total:${total[1].toLowerCase()}:${total[2]}`, label: selection, pass };

  const noRun = selection.match(/\binning\s*(\d+).*?\bno runs?\b|\bno runs?\b.*?\binning\s*(\d+)/i);
  if (noRun) return { key: `inning:no-run:${noRun[1] || noRun[2]}`, label: selection, pass };

  const namedHandicap = selection.match(
    /^(.*?)\s+(?:(asian)\s+)?(?:hcp|handicap)\s*\(\s*([+-]?\d+(?:[.,]\d+)?)\s*\)$/i,
  );
  if (namedHandicap) {
    const soccerHandicap = namedHandicap[2]
      || String(pick.sport || '').trim().toUpperCase() === 'FIFA WC'
      || String(pick.market_type || '').trim() === 'soccer_asian_handicap';
    const family = soccerHandicap ? 'asian-handicap' : 'spread';
    return {
      key: `${scope}:${family}:${canonicalTeamForPick(pick, namedHandicap[1])}:${canonicalTrendLine(namedHandicap[3])}`,
      label: selection,
      pass,
    };
  }

  const asian = selection.match(/^(.*?)\s+asian\s+(?:hcp|handicap)\s*([+-]?\d+(?:[.,]\d+)?)$/i);
  if (asian) return { key: `${scope}:asian-handicap:${canonicalTeamForPick(pick, asian[1])}:${canonicalTrendLine(asian[2])}`, label: selection, pass };

  const spread = selection.match(/^(.*?)\s+([+-]\d+(?:[.,]\d+)?)$/);
  if (spread) return { key: `${scope}:spread:${canonicalTeamForPick(pick, spread[1])}:${canonicalTrendLine(spread[2])}`, label: selection, pass };

  const moneyline = selection.match(/^(.*?)\s+(?:ML|moneyline|to win|wins?)$/i);
  if (moneyline) return { key: `${scope}:side:${canonicalTeamForPick(pick, moneyline[1])}`, label: selection, pass };

  return { key: `pick:${normalizeTeam(selection)}`, label: selection, pass };
}

function trendSignalGroups(picks: Pick[]): TrendSignalGroup[] {
  const grouped = new Map<string, { labels: Set<string>; picks: Pick[]; pass: boolean }>();
  picks.forEach(pick => {
    const signal = canonicalTrendSignal(pick);
    const key = `${signal.pass ? 'pass' : 'bet'}:${signal.key}`;
    const current = grouped.get(key) || { labels: new Set<string>(), picks: [], pass: signal.pass };
    current.labels.add(signal.label);
    current.picks.push(pick);
    grouped.set(key, current);
  });
  return [...grouped.entries()].map(([key, group]) => ({
    key,
    label: [...group.labels].join(' / '),
    picks: group.picks,
    matching: !group.pass && new Set(group.picks.map(sourceName)).size >= 2,
    pass: group.pass,
  })).sort((a, b) => Number(b.matching) - Number(a.matching) || b.picks.length - a.picks.length);
}

function pickProbability(pick: Pick): number | null {
  if (pick.probability == null) return null;
  const raw = Number(pick.probability);
  if (!Number.isFinite(raw)) return null;
  const probability = raw > 1 ? raw / 100 : raw;
  return probability >= 0 && probability <= 1 ? probability : null;
}

function pickEdgePercent(pick: Pick): number | null {
  if (pick.market_edge == null && pick.edge == null) return null;
  const raw = Number(pick.market_edge ?? pick.edge);
  if (!Number.isFinite(raw)) return null;
  return Math.abs(raw) <= 1 ? raw * 100 : raw;
}

function dailyDecision(pick: Pick): string {
  return String(pick.decision || 'WATCH').trim().toUpperCase();
}

function isPostedDecision(pick: Pick): boolean {
  const decision = dailyDecision(pick);
  return decision === 'BET' || decision === 'LEAN' || decision === 'PASS';
}

// Every Best Bets card carries its graded result so the record can be
// checked card by card.
function pickResultLabel(pick: Pick): string {
  if (pick.result !== 'pending') return RESULT_WORDS[pick.result] ?? pick.result;
  return isUnsupportedPendingPick(pick) ? 'Not graded' : 'Open';
}

function pickResultChip(pick: Pick): string {
  if (pick.result === 'pending') return '';
  return `<span class="home-feed-row-pl ${pick.result === 'win' ? 'positive' : pick.result === 'loss' ? 'negative' : 'neutral'}">${escapeHtml(pickResultLabel(pick))}</span>`;
}

function isPublishedDailyPick(pick: Pick): boolean {
  const decision = dailyDecision(pick);
  return decision === 'BET' || decision === 'LEAN';
}

// In-house sources whose ranking-era posted-odds records actually print.
// Featured Picks is this list, not the rest of the board.
const FEATURED_SOURCES = new Set([
  'MLB Total',
  'MLB Team Total',
  'MLB ML',
  'WNBA ML',
  'WNBA Total',
  'MLS Total',
]);
const FEATURED_JUICE_CUTOFF = -150;
const FEATURED_JUICE_EXCEPTIONS = new Set(['WNBA ML']);

function featuredPostedOdds(pick: Pick): number | null {
  if (pick.odds == null || pick.odds === 0) return null;
  const odds = Number(pick.odds);
  return Number.isFinite(odds) ? odds : null;
}

function isFeaturedPlayablePrice(pick: Pick): boolean {
  const odds = featuredPostedOdds(pick);
  if (odds == null) return false;
  if (FEATURED_JUICE_EXCEPTIONS.has(sourceName(pick))) return true;
  return odds > FEATURED_JUICE_CUTOFF;
}

function isFeaturedPlayablePick(pick: Pick): boolean {
  if (pick.scraped === true) return false;
  if (String(pick.sport || '').trim().toUpperCase() === 'TENNIS') return false;
  if (!FEATURED_SOURCES.has(sourceName(pick))) return false;
  if (!isPublishedDailyPick(pick)) return false;
  if (!isFeaturedPlayablePrice(pick)) return false;
  // Same windows Rankings uses: WNBA Total v2, MLS v2, consensus-era MLB
  // Total/ML. Dead pre-cutover rows still exist in cache and would dilute
  // the shortlist if Featured published them. Always the team window,
  // even when the viewer is in Player mode — this card is team sources.
  return isTeamRankingWindowPick(pick);
}

function groupPicksBy(picks: Pick[], keyOf: (pick: Pick) => string): Map<string, Pick[]> {
  const groups = new Map<string, Pick[]>();
  for (const pick of picks) {
    const key = keyOf(pick);
    const group = groups.get(key);
    if (group) group.push(pick);
    else groups.set(key, [pick]);
  }
  return groups;
}

function indexDailyPicks() {
  const all = getAllPicks();
  const team = getTeamPicks();
  const byDate = groupPicksBy(all, pickDateKey);
  const teamsByDate = team === all ? byDate : groupPicksBy(team, pickDateKey);
  const dates = [...new Set([...byDate.keys(), ...teamsByDate.keys()])].filter(Boolean).sort();
  const eligible = new Map<string, Pick[]>();
  const comparable = new Map<string, Pick[]>();
  for (const date of dates) {
    const picks = (byDate.get(date) || []).filter(isBestBetsWindowPick);
    if (picks.length) eligible.set(date, picks);
  }
  // Player market identity includes the date. Deduplicate once per relevant
  // date, keeping the full slate intact for the actual shortlist.
  function history(date: string): Pick[] {
    const cached = comparable.get(date);
    if (cached) return cached;
    const picks = uniquePlayerRankingPicks(eligible.get(date) || []);
    comparable.set(date, picks);
    return picks;
  }
  const slates = [...eligible.keys()];
  return { dates, teamsByDate, eligible, slates, history };
}

function getDailyCache(): DailyCache {
  const signature = dailyFilterLedgerSignature();
  if (filterLedgerCache?.signature !== signature) {
    filterLedgerCache = { signature, index: indexDailyPicks() };
  }
  return filterLedgerCache;
}

function dailyPickKey(pick: Pick): string {
  const selection = pick.pick.split('(', 1)[0].trim().toLowerCase()
    .replace(/\bfirst five\b/g, 'f5')
    .replace(/\b(?:moneyline|to win|wins?)\b/g, 'ml')
    .replace(/[^a-z0-9+.-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return `${gameKey(pick)}::${selection}`;
}

function uniqueDailyPicks(picks: Pick[]): Pick[] {
  const seen = new Set<string>();
  return picks.filter(pick => {
    const key = dailyPickKey(pick);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function dailySourceForms(date: string, todaysPicks: Pick[], callPicks?: Pick[]): DailySourceForm[] {
  const { slates, history } = getDailyCache().index;
  const recentDates = slates.filter(key => key < date).slice(-3);
  const bySource = groupPicksBy(recentDates.flatMap(history).filter(isSettledPick), sourceName);
  const lastDate = recentDates.at(-1) || '';
  const publishedCalls = (callPicks ?? todaysPicks.filter(isOpenPick)).filter(isPublishedDailyPick);
  const sources = new Set(todaysPicks.map(sourceName));
  return [...sources].map(source => {
    const recent = bySource.get(source) || [];
    const last = recent.filter(pick => pickDateKey(pick) === lastDate);
    const recentStats = statsFor(recent);
    const lastStats = statsFor(last);
    const todayCalls = uniqueDailyPicks(publishedCalls
      .filter(pick => sourceName(pick) === source)
      .sort(comparePickActionableStart));
    const score = (recentStats.winRate || 0) * 100 + Math.min(recentStats.wins + recentStats.losses, 20) * 0.35 + recentStats.net * 0.08;
    return { source, recentStats, lastStats, recentDates, todayCalls, score };
  }).filter(form => form.recentStats.wins + form.recentStats.losses >= 3)
    .sort((a, b) => b.score - a.score);
}

function weekdayLabel(date: string): string {
  const parsed = parseDateKey(date);
  return parsed ? parsed.toLocaleDateString('en-US', { weekday: 'long' }) : '';
}

function weekdaySourceForms(date: string, todaysPicks: Pick[], callPicks?: Pick[]): WeekdaySourceForm[] {
  const day = parseDateKey(date)?.getDay();
  if (day == null) return [];
  const { slates, history } = getDailyCache().index;
  const historical = slates.filter(key => key < date && parseDateKey(key)?.getDay() === day)
    .flatMap(history).filter(isSettledPick);
  const bySource = groupPicksBy(historical, sourceName);
  const publishedCalls = (callPicks ?? todaysPicks.filter(isOpenPick)).filter(isPublishedDailyPick);
  const sources = new Set(todaysPicks.map(sourceName));
  return [...sources].map(source => {
    const stats = statsFor(bySource.get(source) || []);
    const decided = stats.wins + stats.losses;
    const todayCalls = uniqueDailyPicks(publishedCalls
      .filter(pick => sourceName(pick) === source)
      .sort(comparePickActionableStart));
    const score = (stats.winRate || 0) * 100 + Math.min(decided, 20) * 0.35 + stats.net * 0.08;
    return { source, stats, decided, todayCalls, score };
  }).sort((a, b) => b.score - a.score);
}

function compareWeekdaySourceForms(left: WeekdaySourceForm, right: WeekdaySourceForm): number {
  if (dailySort === 'time' && left.todayCalls.length && right.todayCalls.length) {
    return comparePickActionableStart(left.todayCalls[0], right.todayCalls[0]) || right.score - left.score;
  }
  return right.score - left.score;
}

function dailyPickScore(pick: Pick, forms: Map<string, DailySourceForm>): number {
  const modelRank = activePickMode === 'player' ? playerModelRank(pick) : null;
  if (modelRank != null) return 10000 - modelRank;
  const probability = pickProbability(pick);
  const edge = pickEdgePercent(pick);
  const sourceRate = forms.get(sourceName(pick))?.recentStats.winRate;
  return (probability == null ? 45 : probability * 100)
    + Math.max(-10, Math.min(25, edge || 0)) * 0.65
    + (sourceRate == null ? 0 : (sourceRate - 0.5) * 30)
    + (dailyDecision(pick) === 'BET' ? 8 : dailyDecision(pick) === 'LEAN' ? 2 : 0);
}

function dailyGroupPercentage(group: DailyPickGroup): number {
  const probability = pickProbability(group.primary);
  if (probability != null) return probability;
  return group.score / 100;
}

function compareDailyGroupPercentage(left: DailyPickGroup, right: DailyPickGroup): number {
  return dailyGroupPercentage(right) - dailyGroupPercentage(left)
    || comparePickActionableStart(left.primary, right.primary)
    || right.picks.length - left.picks.length;
}

function compareDailyGroupTime(left: DailyPickGroup, right: DailyPickGroup): number {
  return comparePickActionableStart(left.primary, right.primary)
    || compareDailyGroupPercentage(left, right)
    || right.picks.length - left.picks.length;
}

function sortDailyGroups(groups: DailyPickGroup[]): DailyPickGroup[] {
  return [...groups].sort(dailySort === 'percentage' ? compareDailyGroupPercentage : compareDailyGroupTime);
}

function compareDailySourceForms(left: DailySourceForm, right: DailySourceForm): number {
  if (dailySort === 'time') {
    return comparePickActionableStart(left.todayCalls[0], right.todayCalls[0]) || right.score - left.score;
  }
  return right.score - left.score || comparePickActionableStart(left.todayCalls[0], right.todayCalls[0]);
}

function compareDailyConsensusSignal(
  left: { signal: TrendSignalGroup; game: Pick },
  right: { signal: TrendSignalGroup; game: Pick },
): number {
  if (dailySort === 'time') {
    return comparePickActionableStart(left.game, right.game) || right.signal.picks.length - left.signal.picks.length;
  }
  return (pickProbability(right.game) || 0) - (pickProbability(left.game) || 0)
    || right.signal.picks.length - left.signal.picks.length
    || comparePickActionableStart(left.game, right.game);
}

function dailyPickGroups(
  picks: Pick[],
  tagById: Map<string, Set<string>>,
  forms: Map<string, DailySourceForm>,
  allPicks: Pick[] = picks,
): DailyPickGroup[] {
  const includedKeys = new Set(picks.map(dailyPickKey));
  // Every candidate always forms a group; the wider pool only adds the other
  // sources on the same market.
  const pool = new Map<string, Pick>();
  [...allPicks, ...picks].forEach(pick => pool.set(pick.id, pick));
  const groups = new Map<string, Pick[]>();
  [...pool.values()].filter(pick => includedKeys.has(dailyPickKey(pick)))
    .forEach(pick => groups.set(dailyPickKey(pick), [...(groups.get(dailyPickKey(pick)) || []), pick]));
  return [...groups.entries()].map(([key, groupedPicks]) => {
    const bySource = new Map<string, Pick>();
    groupedPicks.forEach(pick => {
      const current = bySource.get(sourceName(pick));
      if (!current || dailyPickScore(pick, forms) > dailyPickScore(current, forms)) bySource.set(sourceName(pick), pick);
    });
    const ranked = [...bySource.values()].sort((a, b) => dailyPickScore(b, forms) - dailyPickScore(a, forms));
    const tags = [...new Set(groupedPicks.flatMap(pick => [...(tagById.get(pick.id) || [])]))];
    return { key, picks: ranked, primary: ranked[0], tags, score: dailyPickScore(ranked[0], forms) };
  }).sort((a, b) => comparePickActionableStart(a.primary, b.primary) || b.score - a.score || b.picks.length - a.picks.length);
}

function dailyPickGroupCard(group: DailyPickGroup): string {
  const pick = group.primary;
  const heavy = group.picks.some(item => item.odds != null && item.odds <= -300);
  const details = pickExpandableDetails(pick);
  const hasResearch = Boolean(details.reason || details.factors.length);
  const expanded = hasResearch && expandedResearchPickKeys.has(pick.id);
  const decision = dailyDecision(pick);
  const lines = group.picks.map(item => {
    const probability = pickProbability(item);
    const edge = pickEdgePercent(item);
    return [
      sourceLabel(sourceName(item)),
      probability == null ? '' : `${(probability * 100).toFixed(1)}% to ${item.market === 'spread' ? 'cover' : 'hit'}`,
      edge == null ? '' : `${Math.abs(edge).toFixed(1)}% ${edge >= 0 ? 'over' : 'under'} the price`,
      group.picks.length > 1 ? formatOdds(item) : '',
    ].filter(Boolean).join(', ');
  });
  return `<article class="home-feed-row daily-bet-card decision-${decision.toLowerCase()} ${hasResearch ? 'is-expandable' : ''} ${expanded ? 'expanded' : ''}" ${hasResearch ? `data-research-pick-card="${escapeHtml(pick.id)}" role="button" tabindex="0" aria-expanded="${expanded}"` : ''}>
    <div class="home-feed-row-body"><h3 class="home-feed-row-pick">${escapeHtml(pickSelectionText(pick))}</h3>
      <div class="home-feed-row-meta">${escapeHtml(`${sportName(pick.sport)}, ${gameAndTime(gameName(pick), pick.start_time)}`)}</div>
      ${lines.map(line => `<div class="home-feed-row-meta">${escapeHtml(line)}</div>`).join('')}
      ${heavy ? '<div class="home-feed-row-meta">Heavy favorite: a loss costs more than three wins make back.</div>' : ''}
      ${researchDetailsHtml(pick, expanded)}</div>
    <div class="home-feed-row-side"><span class="home-feed-row-price">${escapeHtml(pick.odds == null ? '' : formatOdds(pick))}</span>${pickResultChip(pick) || `<span class="home-feed-row-pl neutral">${escapeHtml(callWord(decision))}</span>`}</div>
  </article>`;
}

function emptyNote(title: string, note = ''): string {
  return `<div class="pick-feed-empty"><h2>${escapeHtml(title)}</h2>${note ? `<p>${escapeHtml(note)}</p>` : ''}</div>`;
}

function dailyPickGrid(
  groups: DailyPickGroup[],
  emptyTitle = 'Nothing here today',
  emptySub = '',
): string {
  if (!groups.length) return emptyNote(emptyTitle, emptySub);
  return `<div class="daily-bet-grid">${groups.map(dailyPickGroupCard).join('')}</div>`;
}

/** A source, its record, and up to three of its picks for the day. */
function sourceFormCard(name: string, record: string, calls: Pick[], note = ''): string {
  // Totals and innings mean nothing without the game they belong to.
  return `<article class="source-form">
    <header><h3>${escapeHtml(sourceLabel(name))}</h3><p>${escapeHtml(record)}</p></header>
    ${calls.length ? `<ul>${calls.map(pick => `<li><span>${escapeHtml(pickSelectionText(pick))}<small>${escapeHtml(gameAndTime(gameName(pick), pick.start_time))}</small></span><span class="home-feed-row-price">${escapeHtml(pick.odds == null ? '' : formatOdds(pick))}</span>${pickResultChip(pick)}</li>`).join('')}</ul>` : '<p class="source-form-none">No pick today, or its games have finished.</p>'}
    ${note ? `<p class="source-form-none">${escapeHtml(note)}</p>` : ''}
  </article>`;
}

function recordWords(stats: { wins: number; losses: number; pushes: number; winRate: number | null }): string {
  return `${stats.wins}\u2013${stats.losses}${stats.pushes ? `\u2013${stats.pushes}` : ''}${stats.winRate == null ? '' : ` (${(stats.winRate * 100).toFixed(0)}%)`}`;
}

function dailyHotModelCard(form: DailySourceForm): string {
  const record = `${recordWords(form.recentStats)} over its last ${countOf(form.recentDates.length, 'days')} of games${form.recentStats.priced && form.recentStats.net ? `, ${signedUnits(form.recentStats.net)}` : ''}`;
  return sourceFormCard(form.source, record, form.todayCalls.slice(0, 3));
}

function weekdayRecordText(form: WeekdaySourceForm): string {
  return `${form.stats.wins}\u2013${form.stats.losses}${form.stats.pushes ? `\u2013${form.stats.pushes}` : ''}`;
}

function dailyDayFormCard(form: WeekdaySourceForm, dayName: string): string {
  const record = `${recordWords(form.stats)} on past ${dayName}s${form.stats.priced && form.stats.net ? `, ${signedUnits(form.stats.net)}` : ''}`;
  const losing = (form.stats.winRate ?? 1) < 0.5 && form.todayCalls.length > 0;
  return sourceFormCard(form.source, record, form.todayCalls.slice(0, 3), losing ? `It loses more than it wins on ${dayName}s.` : '');
}

function dailyDayFormBody(date: string, dayForms: WeekdaySourceForm[], formsBySource: Map<string, DailySourceForm>): string {
  const dayName = weekdayLabel(date);
  const qualified = dayForms.filter(form => form.decided >= 3);
  if (!qualified.length) return emptyNote(`Not enough ${dayName}s yet`, `A source needs three finished picks on past ${dayName}s to be ranked here.`);
  const actionable = qualified.filter(form => form.todayCalls.length).sort(compareWeekdaySourceForms);
  const benched = qualified.filter(form => !form.todayCalls.length);
  const unproven = dayForms.filter(form => form.decided < 3 && form.todayCalls.length);
  const spotlightForm = [...actionable].sort((a, b) => b.score - a.score).find(form => (form.stats.winRate || 0) >= 0.5) || null;
  let spotlightHtml: string;
  if (spotlightForm) {
    const pick = [...spotlightForm.todayCalls].sort((a, b) => dailyPickScore(b, formsBySource) - dailyPickScore(a, formsBySource))[0];
    spotlightHtml = `<p class="source-form-lead"><strong>${escapeHtml(pickSelectionText(pick))}</strong>${pick.odds == null ? '' : ` at ${escapeHtml(formatOdds(pick))}`}, ${escapeHtml(gameAndTime(gameName(pick), pick.start_time))}. It comes from ${escapeHtml(sourceLabel(spotlightForm.source))}, the best ${escapeHtml(dayName)} source with a pick today.</p>`;
  } else {
    spotlightHtml = `<p class="source-form-lead">No source with a winning ${escapeHtml(dayName)} record has a pick today.</p>`;
  }
  const unprovenHtml = unproven.length
    ? `<p class="source-form-none">Too few ${escapeHtml(dayName)}s to rank: ${escapeHtml(listWords(unproven.map(form => sourceLabel(form.source))))}.</p>`
    : '';
  return `${spotlightHtml}<div class="source-form-grid">${[...actionable, ...benched].map(form => dailyDayFormCard(form, dayName)).join('')}</div>${unprovenHtml}`;
}

// --- Fade board: the inverse of Day Form -----------------------------------
// A pick becomes a fade candidate when every source on it is cold BOTH on
// this weekday and recently. Any in-form source on the same selection
// cancels the fade (mixed signals); additional cold sources reinforce it.
const FADE_DAY_MAX_RATE = 0.45;
const FADE_DAY_MIN_DECIDED = 3;
const FADE_RECENT_DAYS = 7;
const FADE_RECENT_MAX_RATE = 0.5;
const FADE_RECENT_MIN_DECIDED = 2;
const FADE_BLOCK_DAY_RATE = 0.55;

type FadeCandidate = {
  key: string;
  pick: Pick;
  coldForms: WeekdaySourceForm[];
  strength: number;
};

type FadeBoard = {
  candidates: FadeCandidate[];
  suppressed: number;
  coldSources: WeekdaySourceForm[];
};

function recentSourceRecords(date: string): Map<string, { rate: number | null; decided: number }> {
  const start = shiftedDateKey(date, -FADE_RECENT_DAYS);
  const records = new Map<string, { wins: number; losses: number }>();
  const { slates, history } = getDailyCache().index;
  slates.filter(key => key >= start && key < date).flatMap(history).forEach(pick => {
    if (pick.result !== 'win' && pick.result !== 'loss') return;
    const entry = records.get(sourceName(pick)) || { wins: 0, losses: 0 };
    if (pick.result === 'win') entry.wins += 1; else entry.losses += 1;
    records.set(sourceName(pick), entry);
  });
  return new Map([...records.entries()].map(([source, entry]) => {
    const decided = entry.wins + entry.losses;
    return [source, { rate: decided ? entry.wins / decided : null, decided }];
  }));
}

function dailyFadeBoard(date: string, dayForms: WeekdaySourceForm[]): FadeBoard {
  const recent = recentSourceRecords(date);
  const isCold = (form: WeekdaySourceForm): boolean => {
    const recentForm = recent.get(form.source);
    return form.decided >= FADE_DAY_MIN_DECIDED
      && (form.stats.winRate ?? 1) <= FADE_DAY_MAX_RATE
      && recentForm != null
      && recentForm.decided >= FADE_RECENT_MIN_DECIDED
      && (recentForm.rate ?? 1) <= FADE_RECENT_MAX_RATE;
  };
  const isHot = (form: WeekdaySourceForm): boolean => {
    if (form.decided >= FADE_DAY_MIN_DECIDED && (form.stats.winRate ?? 0) >= FADE_BLOCK_DAY_RATE) return true;
    const recentForm = recent.get(form.source);
    return recentForm != null && recentForm.decided >= 3 && (recentForm.rate ?? 0) >= 0.6;
  };
  const coldSources = dayForms.filter(isCold);
  const hotKeys = new Set(dayForms.filter(isHot).flatMap(form => form.todayCalls.map(dailyPickKey)));
  const byKey = new Map<string, FadeCandidate>();
  let suppressed = 0;
  coldSources.forEach(form => {
    form.todayCalls.forEach(pick => {
      const key = dailyPickKey(pick);
      if (hotKeys.has(key)) {
        suppressed += 1;
        return;
      }
      const current = byKey.get(key);
      if (current) {
        if (!current.coldForms.some(existing => existing.source === form.source)) current.coldForms.push(form);
      } else {
        byKey.set(key, { key, pick, coldForms: [form], strength: 0 });
      }
    });
  });
  const candidates = [...byKey.values()].map(candidate => {
    const badness = candidate.coldForms.reduce((total, form) => total + (FADE_DAY_MAX_RATE - (form.stats.winRate ?? 0)), 0);
    candidate.strength = candidate.coldForms.length * 10 + badness * 20;
    return candidate;
  }).sort((a, b) => b.strength - a.strength || comparePickActionableStart(a.pick, b.pick));
  return { candidates, suppressed, coldSources };
}

function fadeOppositeText(pick: Pick): string {
  const text = String(pick.pick || '');
  const direction = text.match(/\b(over|under)\b/i);
  if (direction) {
    const line = pick.line ?? pick.market_line;
    return `Take ${direction[1].toLowerCase() === 'over' ? 'Under' : 'Over'}${line != null ? ` ${line}` : ''}`;
  }
  const team = String(pick.team || '').trim();
  if (team && pick.home_team && pick.away_team) {
    const opponent = team === pick.home_team ? pick.away_team : team === pick.away_team ? pick.home_team : '';
    if (opponent) {
      return /\bml\b|moneyline|to win/i.test(text) ? `Take ${opponent} to win` : `Take ${opponent}`;
    }
  }
  return 'Take the other side';
}

function dailyFadeCard(candidate: FadeCandidate, dayName: string): string {
  const pick = candidate.pick;
  const against = invertFadePick(pick);
  return `<article class="home-feed-row daily-fade-card">
    <div class="home-feed-row-body"><h3 class="home-feed-row-pick">${escapeHtml(fadeOppositeText(pick))}</h3>
      <div class="home-feed-row-meta">${escapeHtml(gameAndTime(gameName(pick), pick.start_time))}</div>
      <div class="home-feed-row-meta">${escapeHtml(`${listWords(candidate.coldForms.map(form => `${sourceLabel(form.source)} (${weekdayRecordText(form)} on ${dayName}s)`))} picked ${pickSelectionText(pick)}.`)}</div></div>
    <div class="home-feed-row-side">${pickResultChip(against)}</div>
  </article>`;
}

function dailyFadeBody(date: string, board: FadeBoard): string {
  const dayName = weekdayLabel(date);
  const suppressedNote = board.suppressed
    ? `<p class="source-form-none">${countOf(board.suppressed, 'picks')} left out because a source that has been winning is on the same side.</p>`
    : '';
  if (!board.coldSources.length) {
    return emptyNote('Nothing to fade today', `A source shows up here when it wins under ${(FADE_DAY_MAX_RATE * 100).toFixed(0)}% on ${dayName}s and has been losing over the last ${FADE_RECENT_DAYS} days.`);
  }
  if (!board.candidates.length) {
    return `${suppressedNote}${emptyNote('Nothing clean to fade today', 'Every pick from a losing source is shared with a winning one, or its game has started.')}`;
  }
  return `<div class="daily-bet-grid">${board.candidates.map(candidate => dailyFadeCard(candidate, dayName)).join('')}</div>${suppressedNote}`;
}

function dailyConsensusCards(picks: Pick[], emptySub = 'Two sources have to pick the same side.'): string {
  const games = new Map<string, Pick[]>();
  picks.forEach(pick => games.set(gameKey(pick), [...(games.get(gameKey(pick)) || []), pick]));
  const matching = [...games.values()].flatMap(gamePicks => trendSignalGroups(gamePicks)
    .filter(signal => signal.matching)
    .map(signal => ({ signal, game: gamePicks[0] })))
    .sort(compareDailyConsensusSignal);
  if (!matching.length) return emptyNote('No two sources agree yet', emptySub);
  return `<div class="daily-bet-grid">${matching.map(({ signal, game }) => {
    const details = pickExpandableDetails(game);
    const hasResearch = Boolean(details.reason || details.factors.length);
    const expanded = hasResearch && expandedResearchPickKeys.has(game.id);
    const sources = [...new Set(signal.picks.map(sourceName))];
    return `<article class="home-feed-row daily-consensus-card ${hasResearch ? 'is-expandable' : ''} ${expanded ? 'expanded' : ''}" ${hasResearch ? `data-research-pick-card="${escapeHtml(game.id)}" role="button" tabindex="0" aria-expanded="${expanded}"` : ''}><div class="home-feed-row-body"><h3 class="home-feed-row-pick">${escapeHtml(signal.label)}</h3><div class="home-feed-row-meta">${escapeHtml(gameAndTime(gameName(game), game.start_time))}</div><div class="home-feed-row-meta">${escapeHtml(listWords(sources.map(sourceLabel)))}</div>${researchDetailsHtml(game, expanded)}</div><div class="home-feed-row-side"><span class="home-feed-row-price">${sources.length} sources</span>${pickResultChip(signal.picks[0])}</div></article>`;
  }).join('')}</div>`;
}

function formatAmericanOddsValue(odds: number | null | undefined): string {
  if (odds == null || !Number.isFinite(Number(odds))) return '--';
  return odds > 0 ? `+${Math.round(odds)}` : String(Math.round(odds));
}

function formatProbabilityValue(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(Number(value))) return '--';
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function formatEvValue(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(Number(value))) return '--';
  const percent = Number(value) * 100;
  return `${percent >= 0 ? '+' : ''}${percent.toFixed(1)}%`;
}

function parlayCardPickMode(card: ParlayCard): PickMode | 'mixed' {
  if (card.pickMode === 'team' || card.pickMode === 'player') return card.pickMode;
  const hasPlayerLegs = card.legs.some(leg => leg.sourceType === 'player_prop');
  const hasTeamLegs = card.legs.some(leg => leg.sourceType !== 'player_prop');
  if (hasPlayerLegs && hasTeamLegs) return 'mixed';
  return hasPlayerLegs ? 'player' : 'team';
}

function isTennisSport(value: unknown): boolean {
  return String(value || '').trim().toUpperCase() === 'TENNIS';
}

function parlayIncludesTennis(card: ParlayCard): boolean {
  if ((card.sports || []).some(isTennisSport)) return true;
  if (card.legs.some(leg => isTennisSport(leg.sport))) return true;
  return /\btennis\b/i.test(String(card.sportMix || ''));
}

function parlayCardsForMode(payload: ParlayCardsPayload | null): ParlayCard[] {
  const cards = (payload?.cards || []).filter(card => parlayCardPickMode(card) === activePickMode);
  return getHideTennisPicks() ? cards.filter(card => !parlayIncludesTennis(card)) : cards;
}

function parlayCardDedupeKey(card: ParlayCard): string {
  return [
    card.date || '',
    card.category || '',
    card.id || '',
    String(card.comboKey || ''),
  ].join('|');
}

function dedupeParlayCards(cards: ParlayCard[]): ParlayCard[] {
  const byKey = new Map<string, ParlayCard>();
  cards.forEach(card => byKey.set(parlayCardDedupeKey(card), card));
  return [...byKey.values()];
}

function parlayRankingCardsForDate(date: string, fallbackCards: ParlayCard[], engineVersion?: string): ParlayCard[] {
  const cutoff = date || centralDateKey();
  const historical = getParlayCardPayloads()
    .filter(payload => String(payload.date || '') <= cutoff)
    .filter(payload => !engineVersion || payload.engineVersion === engineVersion)
    .flatMap(payload => payload.cards || [])
    .filter(card => parlayCardPickMode(card) === activePickMode)
    .filter(card => !getHideTennisPicks() || !parlayIncludesTennis(card));
  return dedupeParlayCards(historical.length ? historical : fallbackCards);
}

function parlayResultMatches(card: ParlayCard): boolean {
  const result = card.result || 'pending';
  if (parlayResultMode === 'all') return true;
  if (parlayResultMode === 'pending') return result === 'pending';
  return result !== 'pending';
}

function parlayRecordForCards(cards: ParlayCard[]): { wins: number; losses: number; pushes: number; pending: number } {
  const uniqueCards = dedupeParlayCards(cards);
  return {
    wins: uniqueCards.filter(card => card.result === 'win').length,
    losses: uniqueCards.filter(card => card.result === 'loss').length,
    pushes: uniqueCards.filter(card => card.result === 'push').length,
    pending: uniqueCards.filter(card => card.result === 'pending').length,
  };
}

function parlayAverageOdds(cards: ParlayCard[]): number | null {
  const odds = cards.map(card => card.oddsAmerican).filter((value): value is number => value != null && Number.isFinite(value));
  return odds.length ? odds.reduce((sum, value) => sum + value, 0) / odds.length : null;
}

function parlayCategoryLabel(category: string): string {
  return category.split('_').map(part => part.charAt(0).toUpperCase() + part.slice(1)).join(' ');
}

function parlayCategoryOptions(cards: ParlayCard[], payload?: ParlayCardsPayload | null): ParlayViewOption[] {
  const byCategory = new Map<string, ParlayViewOption>();
  (payload?.categories || []).forEach(category => {
    const key = String(category.key || '').trim();
    if (!key) return;
    byCategory.set(key, {
      key,
      label: category.shortLabel || category.label || parlayCategoryLabel(key),
      count: 0,
      description: category.description || 'Qualified parlay cards',
    });
  });
  cards.forEach(card => {
    const key = String(card.category || '').trim();
    if (!key || byCategory.has(key)) return;
    byCategory.set(key, {
      key,
      label: card.categoryShortLabel || card.categoryLabel || parlayCategoryLabel(key),
      count: 0,
      description: card.whyQualified || 'Qualified parlay cards',
    });
  });
  return [...byCategory.values()];
}

function parlayFilterOptions(cards: ParlayCard[], payload?: ParlayCardsPayload | null): ParlayViewOption[] {
  const count = (category: ParlayView): number => category === 'all'
    ? cards.length
    : cards.filter(card => card.category === category).length;
  const options = parlayCategoryOptions(cards, payload)
    .map(option => ({ ...option, count: count(option.key) }))
    .filter(option => option.count > 0);
  return [
    { key: 'all', label: 'All', count: count('all'), description: 'Every qualified card' },
    ...options,
  ];
}

function parlayLegHtml(leg: ParlayCard['legs'][number]): string {
  return stripRow({
    title: withoutMatchup(leg.pick),
    meta: gameAndTime(leg.game || leg.player || leg.market, leg.startTime),
    note: [leg.source, leg.estimatedProbability == null ? '' : `${formatProbabilityValue(leg.estimatedProbability)} to hit`].filter(Boolean).join(', '),
    price: formatAmericanOddsValue(leg.oddsAmerican),
    status: leg.result === 'pending' ? '' : RESULT_WORDS[leg.result] ?? leg.result,
    tone: leg.result,
  });
}

function parlayCardHtml(card: ParlayCard): string {
  const result = card.result || 'pending';
  const facts = [
    card.estimatedProbability == null ? '' : `${formatProbabilityValue(card.estimatedProbability)} to hit`,
    card.parlayEv == null ? '' : `${formatEvValue(card.parlayEv)} expected return`,
    card.fairOdds == null ? '' : `fair price ${formatAmericanOddsValue(card.fairOdds)}`,
  ].filter(Boolean).join(', ');
  return `<article class="parlay-card result-${escapeHtml(result)}">
    <header><strong>${card.legCount} legs at ${escapeHtml(formatAmericanOddsValue(card.oddsAmerican))}${result === 'pending' ? '' : ` <span class="${result === 'win' ? 'positive' : result === 'loss' ? 'negative' : 'neutral'}">${escapeHtml(RESULT_WORDS[result] ?? result)}</span>`}</strong><span>${escapeHtml(facts)}</span></header>
    ${card.legs.map(parlayLegHtml).join('')}
  </article>`;
}

function parlayGrid(cards: ParlayCard[]): string {
  if (!cards.length) return emptyNote('No parlays here', 'A day gets none when no two picks are good enough to combine.');
  return `<div class="parlay-grid">${cards.map(parlayCardHtml).join('')}</div>`;
}

function parlaySections(cards: ParlayCard[], view: ParlayView, payload?: ParlayCardsPayload | null): string {
  const options = parlayFilterOptions(cards, payload).filter(option => option.key !== 'all' && (view === 'all' || option.key === view));
  return options.map(option => {
    const filtered = cards.filter(card => card.category === option.key);
    return filtered.length ? `<h3 class="home-feed-section-title">${escapeHtml(option.label)}<span>${countOf(filtered.length, 'parlays')}</span></h3>${parlayGrid(filtered)}` : '';
  }).join('') || parlayGrid([]);
}

function parlayRankingsForCards(cards: ParlayCard[], payload?: ParlayCardsPayload | null): ParlayRanking[] {
  const uniqueCards = dedupeParlayCards(cards);
  const rows = parlayFilterOptions(uniqueCards, payload)
    .filter(option => option.key !== 'all')
    .map(option => {
      const categoryCards = uniqueCards.filter(card => card.category === option.key);
      const record = parlayRecordForCards(categoryCards);
      const settled = record.wins + record.losses;
      const netUnits = Number(categoryCards.reduce((sum, card) => sum + Number(card.profitUnits || 0), 0).toFixed(2));
      const recentForm = categoryCards
        .filter(card => card.result === 'win' || card.result === 'loss' || card.result === 'push')
        .sort((left, right) => String(left.date || '').localeCompare(String(right.date || '')))
        .slice(-5)
        .map(card => card.result === 'win' ? 'W' : card.result === 'loss' ? 'L' : 'P')
        .join('');
      return {
        category: option.key,
        label: option.label,
        description: option.description,
        wins: record.wins,
        losses: record.losses,
        pushes: record.pushes,
        pending: record.pending,
        settled,
        hitRate: settled ? record.wins / settled : null,
        roi: settled ? netUnits / settled : null,
        netUnits,
        averageOdds: parlayAverageOdds(categoryCards),
        recentForm,
      };
    })
    .filter(row => row.settled || row.pushes || row.pending);
  return rows.sort((left, right) => (
    (right.settled ? 1 : 0) - (left.settled ? 1 : 0)
    || (right.hitRate || 0) - (left.hitRate || 0)
    || right.pending - left.pending
  ));
}

function parlayRankingsPanel(rankings: ParlayRanking[] = []): string {
  if (!rankings.length) return '';
  const rows = rankings.map(row => {
    const netClass = row.netUnits > 0 ? 'positive' : row.netUnits < 0 ? 'negative' : 'neutral';
    return `<tr><th scope="row">${escapeHtml(row.label)}</th><td>${row.wins}\u2013${row.losses}${row.pushes ? `\u2013${row.pushes}` : ''}</td><td>${row.hitRate == null ? '' : `${(row.hitRate * 100).toFixed(1)}%`}</td><td class="${netClass}">${escapeHtml(signedUnits(row.netUnits))}</td></tr>`;
  }).join('');
  return `<section class="profit-section">${stripHead('How parlays have done', 'Each parlay counts once, at one unit.')}
    <table class="plain-table"><thead><tr><th scope="col">Kind</th><th scope="col">Record</th><th scope="col">Hit</th><th scope="col">Units</th></tr></thead><tbody>${rows}</tbody></table></section>`;
}

function numericSummary(value: unknown, fallback = 0): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function profitDeskCandidateKey(candidate: ProfitDeskCandidate): string {
  return candidate.id || [candidate.mode, candidate.source, candidate.sport, candidate.game, candidate.player, candidate.market, candidate.pick]
    .map(value => String(value || '').trim().toLowerCase())
    .join('::');
}

function profitDeskCandidates(payload: ProfitDeskPayload | null): ProfitDeskCandidate[] {
  if (!payload) return [];
  const candidates = Array.isArray(payload.candidates) ? payload.candidates : [];
  const portfolio = payload.portfolio && typeof payload.portfolio === 'object'
    ? Object.values(payload.portfolio).flatMap(value => Array.isArray(value) ? value : [])
    : [];
  const byKey = new Map<string, ProfitDeskCandidate>();
  [...candidates, ...portfolio].forEach(candidate => {
    if (!candidate || typeof candidate !== 'object') return;
    const key = profitDeskCandidateKey(candidate);
    const existing = byKey.get(key);
    byKey.set(key, existing ? { ...existing, ...candidate, portfolioSelected: existing.portfolioSelected || candidate.portfolioSelected || portfolio.includes(candidate) } : candidate);
  });
  const merged = [...byKey.values()];
  return getHideTennisPicks()
    ? merged.filter(candidate => !isTennisSport(candidate.sport))
    : merged;
}

function profitDeskPortfolio(payload: ProfitDeskPayload | null): ProfitDeskCandidate[] {
  if (!payload?.portfolio || typeof payload.portfolio !== 'object') return [];
  const allPortfolio = payload.portfolio.all;
  const teamPortfolio = payload.portfolio.team;
  const playerPortfolio = payload.portfolio.player;
  return [
    ...(Array.isArray(allPortfolio) ? allPortfolio : []),
    ...(Array.isArray(teamPortfolio) ? teamPortfolio : []),
    ...(Array.isArray(playerPortfolio) ? playerPortfolio : []),
  ].filter((candidate): candidate is ProfitDeskCandidate => Boolean(candidate) && typeof candidate === 'object');
}

function profitDeskModeSummary(payload: ProfitDeskPayload | null): ProfitDeskModeSummary | null {
  return payload?.summary || null;
}

function compareProfitDeskCandidate(left: ProfitDeskCandidate, right: ProfitDeskCandidate): number {
  const leftRank = Number(left.rank);
  const rightRank = Number(right.rank);
  const safeLeftRank = Number.isFinite(leftRank) ? leftRank : Number.MAX_SAFE_INTEGER;
  const safeRightRank = Number.isFinite(rightRank) ? rightRank : Number.MAX_SAFE_INTEGER;
  return safeLeftRank - safeRightRank
    || String(left.startTime || '').localeCompare(String(right.startTime || ''))
    || String(left.pick || '').localeCompare(String(right.pick || ''));
}

function formatProfitDeskGeneratedAt(value: string | undefined): string {
  if (!value) return 'time unavailable';
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleString('en-US', {
    timeZone: DISPLAY_TIME_ZONE,
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
    timeZoneName: 'short',
  });
}

function profitDeskPriceQualityLabel(value: unknown): string {
  const labels: Record<string, string> = {
    verified_two_sided: 'checked on both sides',
    verified_no_vig: 'checked, with the book’s cut removed',
    one_sided: 'only one side was posted',
    assumed: 'assumed, not posted',
    missing: 'missing',
    stale: 'out of date',
  };
  const key = String(value || 'missing');
  return labels[key] || key.replace(/_/g, ' ');
}

function profitDeskBlockerText(blocker: ProfitDeskBlocker | string): { label: string; detail: string } {
  if (typeof blocker === 'string') return { label: blocker, detail: '' };
  return {
    label: String(blocker.label || blocker.code || 'Blocked'),
    detail: String(blocker.detail || ''),
  };
}

// The engine explains itself in codes. Several say the same thing to a reader.
const BLOCKER_WORDS: Array<[RegExp, string]> = [
  [/probability_margin_below|non_positive_conservative_ev/, 'The price isn’t good enough for our cautious estimate.'],
  [/probability_positive_ev_below/, 'We aren’t sure enough that it’s a good bet.'],
  [/market_family_half|chronological_evidence_half/, 'It lost money in part of its past record.'],
  [/non_positive_market_family_roi/, 'This kind of bet has lost money overall.'],
  [/non_positive_flat_roi/, 'This source has lost money overall.'],
  [/insufficient_/, 'There aren’t enough past picks to judge it.'],
  [/no_usable_price_baseline|missing_executable_odds/, 'There’s no real price to compare it with.'],
  [/requires_two_sided_price/, 'Only one side of the price was posted.'],
  [/price_not_pregame|price_after_publication/, 'The price wasn’t from before the game.'],
  [/awaiting_approved_holdout/, 'The model is still being tested.'],
  [/assumed_or_non_executable|unverified_price/, 'The price was assumed, not posted.'],
  [/stale_price/, 'The price is out of date.'],
  [/start_time/, 'The start time is missing.'],
  [/unsupported_grading/, 'We have no way to grade this kind of bet.'],
];

function profitDeskBlockersHtml(blockers: Array<ProfitDeskBlocker | string> | undefined): string {
  if (!Array.isArray(blockers) || !blockers.length) return '';
  const reasons = [...new Set(blockers.map(blocker => {
    const { label, detail } = profitDeskBlockerText(blocker);
    return BLOCKER_WORDS.find(([pattern]) => pattern.test(label))?.[1]
      ?? `${humanizeProfitGate(label)}${detail ? `: ${detail}` : ''}`;
  }))];
  return `<div class="profit-blockers"><p>Why there’s no money on it:</p><ul>${reasons.map(reason => `<li>${escapeHtml(reason)}</li>`).join('')}</ul></div>`;
}

/** How our price compares with the last one before the game. */
function closingWords(clv: number): string {
  if (!Number.isFinite(clv)) return '';
  if (Math.abs(clv) < 0.0005) return ', same as ours';
  return `, ${Math.abs(clv * 100).toFixed(1)}% ${clv > 0 ? 'worse' : 'better'} than ours`;
}

function profitDeskCandidateCard(candidate: ProfitDeskCandidate): string {
  const estimate = candidate.estimate || {};
  const laneEstimate = candidate.lane === 'value' && estimate.value ? estimate.value : estimate;
  const estimateAliases = laneEstimate as typeof laneEstimate & {
    conservativeProbability?: number | null;
    probabilityPositiveEV?: number | null;
    prPositiveEv?: number | null;
  };
  const evidence = candidate.evidence || {};
  const price = candidate.price || {};
  const conservativeProbability = laneEstimate.lowerProbability ?? estimateAliases.conservativeProbability;
  const positiveEvProbability = laneEstimate.probabilityPositiveEv ?? estimateAliases.probabilityPositiveEV ?? estimateAliases.prPositiveEv;
  const marketProbability = price.noVigProbability ?? estimate.marketProbability;
  const sourceSamples = numericSummary(evidence.sourceSamples, 0);
  const distinctDates = numericSummary(evidence.sourceDistinctDates ?? evidence.distinctDates, 0);
  const wins = numericSummary(evidence.sourceWins ?? evidence.wins, 0);
  const losses = numericSummary(evidence.sourceLosses ?? evidence.losses, 0);
  const flatNet = evidence.sourceFlatNetUnits ?? evidence.flatNetUnits;
  const flatRoi = evidence.sourceFlatRoi ?? evidence.flatRoi;
  const consensus = Array.isArray(candidate.consensusSources) ? candidate.consensusSources.filter(Boolean) : [];
  const stake = Number(candidate.stakeUnits || 0);
  const isLive = candidate.liveQualified === true && stake > 0;
  const record = `${wins}\u2013${losses} on ${countOf(sourceSamples, 'picks')} over ${countOf(distinctDates, 'days')}${flatNet == null ? '' : `, ${signedUnits(Number(flatNet))}`}${flatRoi == null ? '' : ` (${formatEvValue(flatRoi)})`}`;
  const facts: Array<[string, string]> = [
    ['Our cautious estimate', formatProbabilityValue(conservativeProbability)],
    ['The price needs', formatProbabilityValue(price.breakEvenProbability)],
    ['The book’s own estimate', formatProbabilityValue(marketProbability)],
    ['Expected return', formatEvValue(laneEstimate.expectedValue)],
    ['Chance this is a good bet', formatProbabilityValue(positiveEvProbability)],
    [`${candidate.source ? sourceLabel(candidate.source) : 'This source'} so far`, sourceSamples ? record : 'No past picks yet'],
    ['Price', `${priceSourceName(price.source) ? `${priceSourceName(price.source)}, ` : ''}${profitDeskPriceQualityLabel(price.quality)}${price.updatedAt ? `, ${formatProfitDeskGeneratedAt(price.updatedAt)}` : ''}`],
    ['Closing price', candidate.closing?.oddsAmerican == null ? '' : `${formatAmericanOddsValue(candidate.closing.oddsAmerican)}${closingWords(Number(candidate.closing.clv ?? NaN))}`],
    ['Also picked by', consensus.length ? listWords(consensus) : ''],
  ];
  return `<article class="profit-candidate tier-${escapeHtml(candidate.tier || 'watch')}">
    <header class="home-feed-row"><div class="home-feed-row-body"><h3 class="home-feed-row-pick">${escapeHtml(withoutMatchup(candidate.pick || 'Unnamed pick'))}</h3>
      <div class="home-feed-row-meta">${escapeHtml([sportName(candidate.sport || ''), candidate.player, gameAndTime(candidate.game, candidate.startTime)].filter(Boolean).join(', '))}</div></div>
      <div class="home-feed-row-side"><span class="home-feed-row-price">${escapeHtml(formatAmericanOddsValue(candidate.oddsAmerican))}</span><span class="home-feed-row-pl ${isLive ? 'is-staked' : 'neutral'}">${isLive ? escapeHtml(`${stake}u bet`) : 'No bet'}</span></div></header>
    ${isLive ? `<p class="home-feed-row-meta">${candidate.lane === 'edge' ? 'Bets exactly like this one have beaten the book.' : 'Bets of this type have made money at posted prices.'}</p>` : ''}
    <dl class="record-list">${facts.filter(([, value]) => value && value !== '--').map(([label, value]) => `<div><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(value)}</dd></div>`).join('')}</dl>
    ${profitDeskBlockersHtml(candidate.blockers)}
  </article>`;
}

function profitDeskCandidateSection(candidates: ProfitDeskCandidate[], emptyTitle: string, emptyDetail: string): string {
  return candidates.length
    ? `<div class="profit-candidate-grid">${candidates.map(profitDeskCandidateCard).join('')}</div>`
    : emptyNote(emptyTitle, emptyDetail);
}

function humanizeProfitGate(value: string): string {
  return value.replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').replace(/^./, first => first.toUpperCase());
}


function profitDeskResearchRows(payload: ProfitDeskPayload | null): ProfitDeskResearchRow[] {
  const rows = payload?.desk_research_shortlist?.rows;
  return Array.isArray(rows)
    ? rows.filter((row): row is ProfitDeskResearchRow => Boolean(row) && typeof row === 'object')
    : [];
}

function profitDeskResearchPropRows(payload: ProfitDeskPayload | null): ProfitDeskResearchRow[] {
  const rows = payload?.desk_research_shortlist_props?.rows;
  return Array.isArray(rows)
    ? rows.filter((row): row is ProfitDeskResearchRow => Boolean(row) && typeof row === 'object')
    : [];
}

function profitDeskResearchPropSection(payload: ProfitDeskPayload | null, rows: ProfitDeskResearchRow[]): string {
  if (!rows.length) return '';
  return `<section class="profit-section">${stripHead('Player props worth a look', 'The likeliest props from our own models, one per player, where the model agrees with the book or beats it. No money on these.')}
    <div class="sim-strip-grid">${rows.map(profitDeskResearchCard).join('')}</div></section>`;
}

function profitDeskResearchCard(row: ProfitDeskResearchRow): string {
  const notes = (Array.isArray(row.notes) ? row.notes.filter(Boolean) : [])
    .map(note => String(note).split(/(?<=\.)\s+/).filter(part => !/\.json|staking_approvals|artifact|payload|0u|no verified edge|entertainment/i.test(part)).join(' ').trim())
    .filter(Boolean);
  if (Array.isArray(row.variantsSupporting) && row.variantsSupporting.length) {
    notes.unshift(`${row.variantsSupporting.length}${row.variantsScored ? ` of ${row.variantsScored}` : ''} versions of the model agree.`);
  }
  const book = bookName(row.priceSource) || row.priceSource || '';
  const source = plainWords(row.source || row.sourceKey);
  const model = formatProbabilityValue(row.modelProbability);
  const baseline = formatProbabilityValue(row.baselineProbability);
  const game = String(row.game || '');
  const title = withoutMatchup(String(row.pick || 'Unnamed pick'));
  return stripRow({
    title,
    meta: [sportName(row.sport || ''), row.player && !title.includes(row.player) ? row.player : '', gameAndTime(game, row.startTime)].filter(Boolean).join(', '),
    note: `Our model says ${model}. ${row.baselineKind === 'no_vig' ? `The book’s price implies ${baseline}.` : `The price needs ${baseline}.`}`,
    price: formatAmericanOddsValue(row.oddsAmerican),
    fair: fairNoteFor({ sport: row.sport, matchup: game, pick: row.pick, odds: row.oddsAmerican, player: row.player }),
    more: `<p>${source ? `From our ${escapeHtml(source)}. ` : ''}${book ? `${escapeHtml(plainWords(book))} price. ` : ''}No money on it.</p>${notes.length ? `<p>${notes.map(note => escapeHtml(note)).join(' ')}</p>` : ''}`,
  });
}

function profitDeskResearchSection(payload: ProfitDeskPayload | null, rows: ProfitDeskResearchRow[]): string {
  if (!rows.length) return '';
  return `<section class="profit-section">${stripHead('Picks worth a look', 'The likeliest picks from our own models where they agree with the book or beat it. No money on these.')}
    <div class="sim-strip-grid">${rows.map(profitDeskResearchCard).join('')}</div></section>`;
}

function profitDeskMethodHtml(payload: ProfitDeskPayload | null): string {
  const gates = (payload?.policy?.gates ?? {}) as Record<string, Record<string, unknown> | undefined>;
  const rule = (lane: Record<string, unknown> | undefined): string => {
    const [samples, days, sure, stake] = [lane?.minimumSourceSamples, lane?.minimumDistinctPriorDates, lane?.minimumProbabilityPositiveEv, lane?.stakeUnits].map(Number);
    if (![samples, days, sure, stake].every(Number.isFinite)) return '';
    return `<li>${stake === 1 ? 'One unit' : stake === 0.5 ? 'Half a unit' : `${stake} units`} needs at least ${samples} past picks from the source over ${days} days, and at least a ${Math.round(sure * 100)}% chance that the bet is a good one.</li>`;
  };
  const perGame = Number(gates.portfolio?.maximumPerCanonicalGame), perMode = Number(gates.portfolio?.maximumPerMode);
  return `<section class="profit-section profit-method">
    <h2>When we put money on a pick</h2>
    <ul>
      <li>There has to be a real sportsbook price from before the game, and our cautious estimate has to beat it.</li>
      <li>That kind of bet has to have made money before, in both halves of its record.</li>
      ${rule(gates.edgeLane)}${rule(gates.valueLane)}
      ${Number.isFinite(perGame) && Number.isFinite(perMode) ? `<li>No more than ${perGame} bet on a game, and no more than ${perMode} team bets and ${perMode} player bets in a day.</li>` : ''}
      <li>If a kind of bet stops winning, it goes back to no money.</li>
    </ul>
    <p>Every source’s full record is under Records.</p>
  </section>`;
}

function bindProfitDeskControls(container: HTMLElement): void {
  container.querySelectorAll<HTMLButtonElement>('[data-profit-sport]').forEach(button => {
    button.addEventListener('click', () => setProfitDeskSport(button.dataset.profitSport || 'ALL'));
  });
}

function invertFadePick(pick: Pick): Pick {
  if (pick.result === 'win') return { ...pick, result: 'loss' };
  if (pick.result === 'loss') return { ...pick, result: 'win' };
  return pick;
}

function matchingConsensusPicks(slate: Pick[]): Pick[] {
  const games = new Map<string, Pick[]>();
  slate.forEach(pick => games.set(gameKey(pick), [...(games.get(gameKey(pick)) || []), pick]));
  return uniqueDailyPicks([...games.values()].flatMap(gamePicks => (
    trendSignalGroups(gamePicks)
      .filter(signal => signal.matching)
      .map(signal => signal.picks[0])
  )));
}

function buildDailyShortlist(date: string, openOnly: boolean) {
  const { eligible, teamsByDate } = getDailyCache().index;
  const picks = eligible.get(date) || [];
  // Every view selects from the whole slate's posted BET/LEAN/PASS calls and
  // the live board only hides finished games afterwards. Selecting from open
  // picks let the live board refill with weaker cards as games settled, and
  // the replayed record never counted those. Live cards are now always a
  // subset of the tracked cards.
  const posted = picks.filter(isPostedDecision);
  const slate = posted.filter(isPublishedDailyPick);
  const visible = (pick: Pick): boolean => !openOnly || isOpenPick(pick);
  const visibleGroups = (groups: DailyPickGroup[]): DailyPickGroup[] => groups.filter(group => visible(group.primary));
  const visibleCalls = <T extends { todayCalls: Pick[] }>(form: T): T => (
    openOnly ? { ...form, todayCalls: form.todayCalls.filter(isOpenPick) } : form
  );
  const stats = statsFor(picks);
  const forms = dailySourceForms(date, picks, slate);
  const formsBySource = new Map(forms.map(form => [form.source, form]));
  const ranked = (candidates: Pick[]) => [...candidates].sort((a, b) => dailyPickScore(b, formsBySource) - dailyPickScore(a, formsBySource));
  const modelCalls = uniqueDailyPicks(ranked(slate.filter(isPublishedDailyPick))).slice(0, 8);
  const probabilityLeaders = uniqueDailyPicks([...posted].filter(pick => pickProbability(pick) != null)
    .sort((a, b) => (pickProbability(b) || 0) - (pickProbability(a) || 0))).slice(0, 8);
  const valueZone = uniqueDailyPicks(ranked(slate.filter(pick => isPublishedDailyPick(pick) && ((pick.odds || 0) > 0 || (pickEdgePercent(pick) || 0) >= 10)))).slice(0, 6);
  const researchQueue = uniqueDailyPicks(dailyResearchPool(posted, pickProbability)
    .sort((a, b) => (pickProbability(b) || 0) - (pickProbability(a) || 0))).slice(0, 6);
  // Research sit-outs: highest unpublished probabilities that still have a
  // playable price. -300 and shorter is chalk and stays off this queue.
  const passLeaders = activePickMode === 'team'
    ? uniqueDailyPicks(posted
      .filter(pick => !isPublishedDailyPick(pick) && pickProbability(pick) != null && pick.odds != null && Number(pick.odds) > -300)
      .sort((a, b) => (pickProbability(b) || 0) - (pickProbability(a) || 0))).slice(0, RESEARCH_PASS_LEADERS)
    : [];
  const priceyCount = uniqueDailyPicks(posted.filter(pick => pick.odds != null && pick.odds <= -300)).length;
  const tagsById = new Map<string, Set<string>>();
  const addTag = (tagPicks: Pick[], tag: string): void => tagPicks.forEach(pick => {
    const tags = tagsById.get(pick.id) || new Set<string>();
    tags.add(tag);
    tagsById.set(pick.id, tags);
  });
  const featuredCandidates = uniqueDailyPicks((teamsByDate.get(date) || []).filter(isFeaturedPlayablePick));
  addTag(featuredCandidates, 'FEATURED');
  addTag(modelCalls, 'MODEL GREENLIGHT');
  addTag(valueZone, 'VALUE');
  addTag(probabilityLeaders, 'PROBABILITY LEADER');
  addTag(researchQueue, 'RESEARCH');
  addTag(passLeaders, 'RESEARCH');
  addTag(slate.filter(pick => pick.odds != null && pick.odds <= -300), 'PRICEY FAVORITE');
  const featuredGroups = sortDailyGroups(dailyPickGroups(featuredCandidates, tagsById, formsBySource, featuredCandidates));
  const topCandidates = [...new Map(
    [...modelCalls, ...valueZone, ...probabilityLeaders.filter(isPublishedDailyPick)]
      .map(pick => [pick.id, pick]),
  ).values()];
  const topGroups = sortDailyGroups(dailyPickGroups(topCandidates, tagsById, formsBySource, slate));
  const topKeys = new Set(topGroups.map(group => group.key));
  const playerResearchPool = activePickMode === 'player'
    ? uniqueDailyPicks(ranked(slate.filter(pick => !topKeys.has(dailyPickKey(pick)) && (
      !isPublishedDailyPick(pick) ||
      pickProbability(pick) != null ||
      pickEdgePercent(pick) != null ||
      Boolean(pick.reason || pick.rationale || pick.key_factors)
    )))).slice(0, 8)
    : [];
  addTag(playerResearchPool, 'RESEARCH');
  const researchCandidates = [...new Map(
    [...researchQueue, ...passLeaders, ...playerResearchPool, ...probabilityLeaders.filter(pick => !isPublishedDailyPick(pick) && pick.odds != null && Number(pick.odds) > -300)]
      .filter(pick => !topKeys.has(dailyPickKey(pick)))
      .map(pick => [pick.id, pick]),
  ).values()];
  // Group Research against every posted call, not the BET/LEAN slate: a PASS
  // sit-out has no BET/LEAN twin on its market, so grouping against the slate
  // silently dropped every research card from the board and the record.
  const researchGroups = sortDailyGroups(dailyPickGroups(researchCandidates, tagsById, formsBySource, posted));
  const hotForms = forms.filter(form => form.todayCalls.length)
    .sort(compareDailySourceForms)
    .slice(0, 8);
  const dayForms = weekdaySourceForms(date, picks, slate);
  const fadeBoard = dailyFadeBoard(date, dayForms);
  const consensusPicks = matchingConsensusPicks(slate);
  // Tracked pools: the full slate, regardless of what is still open.
  const dayFormPicks = uniqueDailyPicks(dayForms
    .filter(form => form.decided >= 3 && (form.stats.winRate || 0) >= 0.5 && form.todayCalls.length)
    .flatMap(form => form.todayCalls));
  const sourcePicks = uniqueDailyPicks(hotForms.flatMap(form => form.todayCalls));
  return {
    picks,
    slate,
    stats,
    formsBySource,
    featuredCandidates,
    featuredGroups: visibleGroups(featuredGroups),
    topCandidates,
    topGroups: visibleGroups(topGroups),
    researchCandidates,
    researchGroups: visibleGroups(researchGroups),
    hotForms: openOnly ? hotForms.map(visibleCalls).filter(form => form.todayCalls.length) : hotForms,
    dayForms: dayForms.map(visibleCalls),
    fadeBoard: openOnly
      ? { ...fadeBoard, candidates: fadeBoard.candidates.filter(candidate => isOpenPick(candidate.pick)) }
      : fadeBoard,
    consensusPicks: consensusPicks.filter(visible),
    dayFormPicks,
    sourcePicks,
    priceyCount,
  };
}

function dailyFilterLedgerSignature(): string {
  return [getPickRevision(), activePickMode, getHideScrapedPicks(), getHideTennisPicks(), dailySort].join('|');
}

function persistDailyFilterLedger(rows: DailyFilterLedgerRow[]): void {
  try {
    localStorage.setItem(DAILY_FILTER_LEDGER_KEY, JSON.stringify({
      updatedAt: new Date().toISOString(),
      pickMode: activePickMode,
      decision: dailyDecisionFilter,
      hideScraped: getHideScrapedPicks(),
      hideTennis: getHideTennisPicks(),
      rows,
    }));
  } catch {
    // The board still computes the ledger in memory when storage is blocked.
  }
}

const DAILY_FILTER_LABELS: Record<DailyFilterKey, string> = {
  featured: 'Featured',
  picks: 'Top picks',
  consensus: 'Sources agree',
  sources: 'Recent form',
  dayform: 'By weekday',
  fade: 'Fade',
  research: 'Close calls',
};

// Every card each view ever showed, replayed from the full slate. Cached by
// data signature; the BET / LEAN / PASS filter is applied on top at render.
async function computeDailyFilterBuckets(cache: DailyCache): Promise<void> {
  cache.running = true;
  const buckets: Record<DailyFilterKey, Pick[]> = {
    featured: [],
    picks: [],
    consensus: [],
    sources: [],
    dayform: [],
    fade: [],
    research: [],
  };
  // Yield before the first slate and between short batches. Never publish
  // a partial replay or mix modes, sorts or grades across a yield.
  let nextDate = 0;
  do {
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    if (filterLedgerCache !== cache || !document.getElementById('tab-daily')?.classList.contains('active')) {
      cache.running = false;
      return;
    }
    // A scoreboard request started on Home can finish after switching tabs.
    if (cache.signature !== dailyFilterLedgerSignature()) {
      renderDaily();
      return;
    }
    const deadline = performance.now() + 6;
    while (nextDate < cache.index.dates.length && performance.now() < deadline) {
      const date = cache.index.dates[nextDate++];
      const board = buildDailyShortlist(date, false);
      const byView: Record<DailyFilterKey, Pick[]> = {
        featured: uniqueDailyPicks(board.featuredCandidates),
        picks: uniqueDailyPicks(board.topGroups.map(group => group.primary)),
        consensus: board.consensusPicks,
        sources: board.sourcePicks,
        dayform: board.dayFormPicks,
        fade: uniqueDailyPicks(board.fadeBoard.candidates.map(candidate => invertFadePick(candidate.pick))),
        research: uniqueDailyPicks(board.researchGroups.map(group => group.primary)),
      };
      (Object.keys(byView) as DailyFilterKey[]).forEach(key => {
        if (activePickMode === 'player' && key === 'consensus') return;
        buckets[key].push(...byView[key]);
      });
    }
  } while (nextDate < cache.index.dates.length);
  cache.buckets = buckets;
  cache.running = false;
  const records = document.getElementById('daily-records');
  if (records) records.innerHTML = dailyFilterRecordsHtml();
}

// FILTER RECORDS follows the same BET / LEAN / PASS filter as the cards, the
// way Rankings' Overall Stats follow its decision filter.
function computeDailyFilterLedger(buckets: DailyFilterBuckets): DailyFilterLedgerRow[] {
  const rows = (Object.keys(DAILY_FILTER_LABELS) as DailyFilterKey[])
    .filter(key => activePickMode !== 'player' || key !== 'consensus')
    .map(key => {
      const picks = buckets[key].filter(matchesDailyDecisionFilter);
      const stats = statsFor(picks);
      return {
        key,
        label: DAILY_FILTER_LABELS[key],
        wins: stats.wins,
        losses: stats.losses,
        pushes: stats.pushes,
        pending: stats.pending,
        decided: stats.wins + stats.losses,
        winRate: stats.winRate,
        dates: new Set(picks.map(pickDateKey)).size,
      };
    });
  persistDailyFilterLedger(rows);
  return rows;
}

function dailyFilterRecordText(row: DailyFilterLedgerRow): string {
  return `${row.wins.toLocaleString('en-US')}\u2013${row.losses.toLocaleString('en-US')}${row.pushes ? `\u2013${row.pushes}` : ''}`;
}

function dailyFilterRecordsHtml(): string {
  const cache = getDailyCache();
  if (!cache.buckets) {
    if (!cache.running) void computeDailyFilterBuckets(cache);
    return '<div class="daily-filter-records" role="status">Working out how each list has done…</div>';
  }
  const rows = computeDailyFilterLedger(cache.buckets);
  const note = isPickHistoryIncomplete()
    ? 'Some past results didn’t load, so these are incomplete. Refresh to try again.'
    : isPickHistoryLoading()
    ? 'Past results are still loading.'
    : `Every pick each list has shown${dailyDecisionFilter === 'ALL' ? '' : `, counting only “${dailyDecisionFilterLabel(dailyDecisionFilter)}”`}. Open picks don’t count until they’re graded.`;
  return `<section class="daily-filter-records" aria-label="How each list has done">
    <div class="sim-strip-head"><h2>How each list has done</h2><p>${escapeHtml(note)}</p></div>
    <table class="plain-table"><thead><tr><th scope="col">List</th><th scope="col">Record</th><th scope="col">Won</th><th scope="col">Days</th></tr></thead><tbody>${rows.map(row =>
      `<tr><th scope="row">${escapeHtml(row.label)}</th><td class="daily-filter-record-line">${escapeHtml(dailyFilterRecordText(row))}</td><td>${row.winRate == null ? '' : `${(row.winRate * 100).toFixed(0)}%`}</td><td>${row.dates}</td></tr>`).join('')}</tbody></table>
  </section>`;
}

function setDailyDecisionFilter(value: string): void {
  if (value === 'ALL' || value === 'STAKED' || value === 'BET' || value === 'LEAN' || value === 'PASS') {
    dailyDecisionFilter = value;
    renderDaily();
  }
}

function setDailyView(view: string): void {
  if (activePickMode === 'player' && view === 'consensus') view = 'featured';
  if (view === 'featured' || view === 'picks' || view === 'consensus' || view === 'sources' || view === 'research' || view === 'dayform' || view === 'fade') {
    dailyView = view;
    renderDaily();
  }
}

function setProfitView(view: string): void {
  if (view === 'card' || view === 'watchlist' || view === 'research' || view === 'method') {
    profitView = view;
    renderProfit();
  }
}

function setProfitDeskSport(sport: string): void {
  profitDeskSport = sport || 'ALL';
  renderProfit();
}

function setParlayView(view: string): void {
  if (!view || !/^[a-z0-9_-]+$/i.test(view)) return;
  parlayView = view;
  renderParlays();
}

function setParlayResultMode(mode: string): void {
  if (mode === 'pending' || mode === 'all' || mode === 'settled') {
    parlayResultMode = mode;
    renderParlays();
  }
}

function setDailySort(sort: string): void {
  if (sort === 'time' || sort === 'percentage') {
    dailySort = sort;
    renderDaily();
  }
}

function renderDaily(): void {
  const container = document.getElementById('daily-container');
  if (!container) return;
  ensureSelection();
  const key = selectedDate || latestAvailableDateKey();
  const live = key === centralDateKey();
  const board = buildDailyShortlist(key, live);
  const {
    featuredGroups,
    topGroups,
    researchGroups,
    hotForms,
    dayForms,
    fadeBoard,
    consensusPicks,
  } = board;
  if (activePickMode === 'player' && dailyView === 'consensus') dailyView = 'featured';
  const dayName = weekdayLabel(key) || 'Day';
  const dayFormCount = dayForms.filter(form => form.decided >= 3 && form.todayCalls.length).length;
  const consensusCount = consensusPicks.length;
  const viewOptionsBase: DailyViewOption[] = [
    { key: 'featured', label: 'Featured', count: featuredGroups.length, description: 'Our own MLB, WNBA and MLS models, only at prices worth taking' },
    { key: 'picks', label: 'Top picks', count: topGroups.length, description: 'The strongest bets and leans' },
    { key: 'consensus', label: 'Sources agree', count: consensusCount, description: 'At least two sources picked the same side' },
    { key: 'sources', label: 'Recent form', count: hotForms.length, description: 'How each source did over its last three days of games, and its picks today' },
    { key: 'dayform', label: `${dayName}s`, count: dayFormCount, description: `How each source has done on past ${dayName}s` },
    { key: 'fade', label: 'Fade', count: fadeBoard.candidates.length, description: `The other side of picks from sources that lose on ${dayName}s and have been losing lately` },
    { key: 'research', label: 'Close calls', count: researchGroups.length, description: activePickMode === 'player' ? 'Props that just missed Top picks' : 'Decent prices our models passed on' },
  ];
  const viewOptions = viewOptionsBase.filter(option => activePickMode !== 'player' || option.key !== 'consensus');
  const activeView = viewOptions.find(option => option.key === dailyView) || viewOptions[0];
  const sortOptions: Array<{ key: DailySort; label: string }> = [
    { key: 'time', label: 'Start time' },
    { key: 'percentage', label: 'Best chance first' },
  ];
  const featuredVisible = filterDailyGroups(featuredGroups);
  const topVisible = filterDailyGroups(topGroups);
  const researchVisible = filterDailyGroups(researchGroups);
  const consensusVisible = consensusPicks.filter(matchesDailyDecisionFilter);
  const hotFormsVisible = filterDailyCallForms(hotForms);
  const dayFormsVisible = filterDailyCallForms(dayForms);
  const fadeVisible = {
    ...fadeBoard,
    candidates: fadeBoard.candidates.filter(candidate => matchesDailyDecisionFilter(candidate.pick)),
  };
  const viewDecisionPool: Record<DailyView, Pick[]> = {
    featured: featuredGroups.map(group => group.primary),
    picks: topGroups.map(group => group.primary),
    consensus: consensusPicks,
    sources: hotForms.flatMap(form => form.todayCalls),
    dayform: dayForms.flatMap(form => form.todayCalls),
    fade: fadeBoard.candidates.map(candidate => candidate.pick),
    research: researchGroups.map(group => group.primary),
  };
  const decisionCounts = dailyDecisionFilterCounts(viewDecisionPool[dailyView] || []);
  const callKinds = (['BET', 'LEAN', 'PASS'] as const).filter(filter => decisionCounts[filter] > 0).length;
  const dailyDecisionFilterHtml = callKinds < 2 && dailyDecisionFilter === 'ALL' ? '' : `<div class="research-filter-row daily-decision-filter" role="group" aria-label="Which calls to show">
      ${DAILY_DECISION_FILTERS.map(filter => (
        `<button type="button" class="rank-filter-btn ${dailyDecisionFilter === filter ? 'active' : ''}" data-daily-decision="${escapeHtml(filter)}" aria-pressed="${dailyDecisionFilter === filter}"><span class="rank-filter-label">${escapeHtml(dailyDecisionFilterLabel(filter))}</span><span class="rank-filter-count">${decisionCounts[filter]}</span></button>`
      )).join('')}
    </div>`;
  const nothing = (title: string, fallback = ''): string => emptyNote(title, dailyDecisionFilterEmptySub(activeView.label, fallback));
  const activeBody = dailyView === 'featured'
    ? dailyPickGrid(featuredVisible, live ? 'Nothing featured today' : 'Nothing was featured that day', dailyDecisionFilterEmptySub(activeView.label, 'Featured only covers MLB, WNBA and MLS, and skips prices of -150 or worse except on WNBA moneylines.'))
    : dailyView === 'picks'
    ? dailyPickGrid(topVisible, 'No top picks yet', dailyDecisionFilterEmptySub(activeView.label, 'They show up as today’s picks come in.'))
    : dailyView === 'consensus'
      ? dailyConsensusCards(consensusVisible, dailyDecisionFilterEmptySub(activeView.label, 'Two sources have to pick the same side.'))
      : dailyView === 'sources'
        ? hotFormsVisible.length ? `<div class="source-form-grid">${hotFormsVisible.map(dailyHotModelCard).join('')}</div>` : nothing('No source has both recent results and a pick today')
        : dailyView === 'dayform'
          ? !dayFormsVisible.length && dailyDecisionFilter !== 'ALL' ? nothing('No picks here') : dailyDayFormBody(key, dayFormsVisible, board.formsBySource)
          : dailyView === 'fade'
            ? !fadeVisible.candidates.length && dailyDecisionFilter !== 'ALL' ? nothing('Nothing to fade here') : dailyFadeBody(key, fadeVisible)
            : dailyPickGrid(researchVisible, 'No close calls today', dailyDecisionFilterEmptySub(activeView.label, ''));

  container.innerHTML = `<div class="page-head"><h1>Best bets</h1>${inlineDatePickerHtml('daily', dailyCalendarOpen, 'Best bets')}</div>
    <p class="page-sub">${escapeHtml(dateLabel(key, true))}. A shortlist to read through. Bets with money on them are under Profit desk.</p>
    <div class="daily-view-nav" role="tablist" aria-label="Lists">${viewOptions.map(option => `<button class="daily-view-tab ${dailyView === option.key ? 'active' : ''}" type="button" role="tab" aria-selected="${dailyView === option.key}" onclick="setDailyView('${option.key}')">${escapeHtml(option.label)} <span class="daily-view-tab-count">${option.count}</span></button>`).join('')}</div>
    <div class="daily-controls-row"><p class="daily-view-description">${escapeHtml(activeView.description)}.</p>
      <label class="daily-sort-control"${activeView.count && ['featured', 'picks', 'consensus', 'research'].includes(dailyView) ? '' : ' hidden'}>Sort by <select onchange="setDailySort(this.value)">${sortOptions.map(option => `<option value="${option.key}" ${dailySort === option.key ? 'selected' : ''}>${escapeHtml(option.label)}</option>`).join('')}</select></label></div>
    ${dailyDecisionFilterHtml}
    <div class="daily-active-content">${activeBody}</div>
    <div id="daily-records">${dailyFilterRecordsHtml()}</div>`;
  bindInlineDatePicker('daily');
  bindPickCards(container);
  container.querySelectorAll<HTMLButtonElement>('[data-daily-decision]').forEach(button => {
    button.addEventListener('click', () => {
      setDailyDecisionFilter(button.dataset.dailyDecision || 'ALL');
    });
  });
}

function renderProfit(): void {
  const container = document.getElementById('profit-container');
  if (!container) return;
  ensureSelection();
  const key = selectedDate || latestAvailableDateKey();
  const payload = getProfitDeskPayload(key);
  const candidatePool = profitDeskCandidates(payload);
  // The Profit Desk is the whole slate's decision screen: it always shows
  // every mode so a live pick can never hide behind the team/player toggle.
  const modeCandidates = candidatePool;
  const sports = [...new Set(modeCandidates.map(candidate => String(candidate.sport || '').trim()).filter(Boolean))].sort();
  if (profitDeskSport !== 'ALL' && !sports.includes(profitDeskSport)) profitDeskSport = 'ALL';
  const filteredCandidates = modeCandidates.filter(candidate => (
    (profitDeskSport === 'ALL' || candidate.sport === profitDeskSport) &&
    (activeFilters.size === 0 || activeFilters.has(String(candidate.sport || '')) || activeFilters.has(String(candidate.source || '')))
  ));
  const portfolioKeys = new Set(profitDeskPortfolio(payload).map(profitDeskCandidateKey));
  const cardCandidates = filteredCandidates
    .filter(candidate => candidate.portfolioSelected || portfolioKeys.has(profitDeskCandidateKey(candidate)))
    .sort(compareProfitDeskCandidate);
  const watchCandidates = filteredCandidates
    .filter(candidate => (candidate.blockers?.length || 0) > 0 || candidate.tier === 'watch' || candidate.tier === 'avoid')
    .sort(compareProfitDeskCandidate);
  const researchRows = profitDeskResearchRows(payload)
    .filter(row => profitDeskSport === 'ALL' || row.sport === profitDeskSport);
  const researchPropRows = profitDeskResearchPropRows(payload)
    .filter(row => profitDeskSport === 'ALL' || row.sport === profitDeskSport);
  const modeSummary = profitDeskModeSummary(payload);
  const researchQualified = numericSummary(modeSummary?.researchQualified ?? modeSummary?.shadowQualified, modeCandidates.filter(candidate => candidate.tier === 'edge' || candidate.tier === 'value').length);
  const liveQualified = numericSummary(modeSummary?.liveQualified, 0);
  const lookCount = researchRows.length + researchPropRows.length;
  // Some picks qualify but don't make the card, because of the limits per game and per day.
  const bets = modeCandidates.filter(candidate => candidate.portfolioSelected || portfolioKeys.has(profitDeskCandidateKey(candidate))).length;
  const viewOptions: Array<{ key: ProfitView; label: string; count: number | null }> = [
    { key: 'card', label: 'Bets', count: cardCandidates.length },
    { key: 'watchlist', label: 'Just missed', count: watchCandidates.length },
    { key: 'research', label: 'Worth a look', count: lookCount },
    { key: 'method', label: 'How it works', count: null },
  ];
  const looks = profitDeskResearchSection(payload, researchRows) + profitDeskResearchPropSection(payload, researchPropRows);
  const unpublished = `The list for ${dateLabel(key)} isn’t out.`;
  const activeBody = profitView === 'card'
    ? cardCandidates.length
      ? profitDeskCandidateSection(cardCandidates, '', '')
      : looks || emptyNote('No bets', payload ? 'Nothing passed the checks, so there’s nothing to bet.' : unpublished)
    : profitView === 'watchlist'
      ? profitDeskCandidateSection(watchCandidates, 'Nothing came close', payload ? '' : unpublished)
      : profitView === 'research'
        ? looks || emptyNote('Nothing worth a look', payload ? '' : unpublished)
        : profitDeskMethodHtml(payload);
  const summary = payload?.summary;
  const record = summary?.liveRecordToDate || summary?.liveRecord;
  const today = key === centralDateKey();
  const decisionTitle = !payload ? 'Nothing published' : bets > 0 && liveQualified > 0 ? countOf(bets, 'bets') : 'No bets';
  const decisionDetail = !payload ? unpublished
    : liveQualified > 0 ? 'These have money on them. Strong picks get one unit, good-value picks half a unit.'
      : researchQualified > 0
        ? `${countOf(researchQualified, 'picks')} ${researchQualified === 1 ? 'looks' : 'look'} good but ${researchQualified === 1 ? 'is' : 'are'} still being tested, so no money yet.`
        : `Nothing is worth betting ${today ? 'today' : 'that day'}.${lookCount ? ' The picks below are only worth a look.' : ''}`;
  const evaluated = numericSummary(modeSummary?.candidatesEvaluated ?? modeSummary?.candidateCount, modeCandidates.length);
  const observed = numericSummary(modeSummary?.observedPriceCandidates, modeCandidates.filter(candidate => Boolean(candidate.price?.source)).length);
  const checked = payload ? [
    evaluated ? `We checked ${countOf(evaluated, 'picks')}; ${observed} had a real price.` : '',
    payload.generatedAt ? `Updated ${formatProfitDeskGeneratedAt(payload.generatedAt)}.` : '',
  ].filter(Boolean).join(' ') : '';
  const wins = Number(record?.wins || 0), losses = Number(record?.losses || 0), pushes = Number(record?.pushes || 0);
  const recordFacts: Array<[string, string]> = record && wins + losses + pushes ? [
    ['Record', `${wins}\u2013${losses}${pushes ? `\u2013${pushes}` : ''}`],
    ['Units', signedUnits(Number(record.netUnits || 0))],
    ['Return', formatEvValue(record.roi)],
    ['Beat the closing price by', record.avgClv == null ? '' : formatEvValue(record.avgClv)],
  ] : [];

  container.innerHTML = `<div class="page-head"><h1 id="profit-desk-decision">${escapeHtml(decisionTitle)}${payload ? today ? ' today' : ` on ${escapeHtml(dateLabel(key))}` : ''}</h1>${inlineDatePickerHtml('profit', profitCalendarOpen, 'Profit desk')}</div>
    <p class="page-sub">${escapeHtml(decisionDetail)} ${escapeHtml(checked)}</p>
    ${recordFacts.length ? `<h2 class="record-title">All bets so far</h2><dl class="record-list record-row">${recordFacts.filter(([, value]) => value).map(([label, value]) => `<div><dt>${label}</dt><dd>${escapeHtml(value)}</dd></div>`).join('')}</dl>` : ''}
    <div class="daily-view-nav" role="tablist" aria-label="Profit desk lists">${viewOptions.map(option => `<button type="button" role="tab" aria-selected="${profitView === option.key}" class="daily-view-tab ${profitView === option.key ? 'active' : ''}" onclick="setProfitView('${option.key}')">${escapeHtml(option.label)}${option.count == null ? '' : ` <span class="daily-view-tab-count">${option.count}</span>`}</button>`).join('')}</div>
    ${sports.length > 1 ? `<div class="research-filter-row" role="group" aria-label="Sport">${['ALL', ...sports].map(sport => `<button type="button" data-profit-sport="${escapeHtml(sport)}" aria-pressed="${profitDeskSport === sport}" class="rank-filter-btn ${profitDeskSport === sport ? 'active' : ''}">${escapeHtml(sport === 'ALL' ? 'All sports' : sportName(sport))}</button>`).join('')}</div>` : ''}
    <div class="profit-active-view">${activeBody}</div>`;
  bindInlineDatePicker('profit');
  bindProfitDeskControls(container);
}

const TRACK_SHAPE_ORDER: TrackResearchShapeId[] = [
  'favorite_parlay',
  'multiplier_parlay',
  'priced_side',
  'prop_pair',
  'streak_candidate',
];

const TRACK_SHAPE_LABELS: Record<TrackResearchShapeId, string> = {
  favorite_parlay: 'Favorites parlay',
  multiplier_parlay: 'Parlay of the day',
  priced_side: 'Single picks',
  prop_pair: 'Prop pair',
  streak_candidate: 'Streak pick',
};

// What each idea is for, in the words of the app it suits.
const TRACK_SHAPE_NOTES: Record<TrackResearchShapeId, string> = {
  favorite_parlay: 'Heavy favorites put together.',
  multiplier_parlay: 'Two or more likely picks that pay two to three times the stake.',
  priced_side: 'One side at a fair price.',
  prop_pair: 'Two player props for a pick’em entry.',
  streak_candidate: 'One safe pick for a streak contest.',
};

const TRACK_SHAPE_AUDIENCES: Record<TrackResearchShapeId, string> = {
  favorite_parlay: 'Polymarket US and Rebet',
  multiplier_parlay: 'Fliff',
  priced_side: 'Novig',
  prop_pair: 'Underdog',
  streak_candidate: 'Streaks',
};

function isTrackResearchCard(value: unknown): value is TrackResearchCard {
  return Boolean(value) && typeof value === 'object' && Array.isArray((value as TrackResearchCard).legs);
}


function plainWords(value?: string | null): string {
  if (!value) return '';
  const spaced = value
    .replace(/[_-]+/g, ' ')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .trim();
  if (spaced === spaced.toUpperCase() && spaced.length > 12) {
    return spaced.charAt(0) + spaced.slice(1).toLowerCase();
  }
  return spaced;
}

const BOOK_NAMES: Record<string, string> = { draftkings: 'DraftKings', 'draft kings': 'DraftKings', fanduel: 'FanDuel', betmgm: 'BetMGM', caesars: 'Caesars', 'espn bet': 'ESPN BET', espnbet: 'ESPN BET', bovada: 'Bovada', pinnacle: 'Pinnacle' };

function bookLabel(value: string): string {
  return BOOK_NAMES[value.trim().toLowerCase()] ?? value;
}

const FEED_NAMES: Record<string, string> = { covers: 'Covers', scores24: 'Scores24', sportsgambler: 'SportsGambler', sportytrader: 'SportyTrader', forebet: 'Forebet', tennistonic: 'TennisTonic', nflverse: 'nflverse' };

/** Where a price came from, as a name: "scraped_feed:covers_props_mlb" is Covers. */
function priceSourceName(value: unknown): string {
  const text = String(value || '').trim();
  if (!text || /^(posted_market|default_assumed|user_assumed)/.test(text)) return '';
  const last = (text.split(':').pop() || '').replace(/ via ESPN$/, '').trim();
  return FEED_NAMES[last.split('_')[0].toLowerCase()] ?? bookLabel(last);
}

function bookName(quoteSource?: string | null): string {
  return priceSourceName(quoteSource);
}

function trackLegHtml(leg: TrackResearchLeg): string {
  const book = bookName(leg.quoteSource);
  const game = String(leg.game || '');
  return stripRow({
    title: withoutMatchup(String(leg.pick)),
    meta: [sportName(leg.sport || ''), leg.player && !String(leg.pick).includes(leg.player) ? leg.player : '', gameAndTime(game, leg.startTime)].filter(Boolean).join(', '),
    price: formatAmericanOddsValue(leg.oddsAmerican),
    fair: fairNoteFor({ sport: leg.sport, matchup: game, pick: leg.pick, odds: leg.oddsAmerican, market: leg.market, player: leg.player }),
    status: book,
    tone: 'open',
  });
}

function trackCardHtml(card: TrackResearchCard, label: string, audience: string): string {
  const combined = Number(card.combinedDecimalOdds);
  const american = !Number.isFinite(combined) || combined <= 1 ? null : combined >= 2 ? (combined - 1) * 100 : -100 / (combined - 1);
  return `<article class="parlay-card" aria-label="${escapeHtml(label)}">
    <header><strong>${card.legs.length} legs${american == null ? '' : `, about ${formatAmericanOddsValue(american)}`}</strong><span>${american == null ? '' : `${combined.toFixed(2)} times your stake. `}Estimated from each leg’s price, so a book may pay less.</span></header>
    ${card.legs.map(trackLegHtml).join('')}
  </article>`;
}

function trackShapeBody(shapeId: TrackResearchShapeId, items: unknown[], label: string, audience: string): string {
  const cards = items.filter(isTrackResearchCard);
  const legs = items.filter((item): item is TrackResearchLeg => Boolean(item) && typeof item === 'object' && !isTrackResearchCard(item));
  if (!cards.length && !legs.length) return '';
  return `${cards.map(card => trackCardHtml(card, label, audience)).join('')}${legs.length ? `<div class="sim-strip-grid">${legs.slice(0, 5).map(trackLegHtml).join('')}</div>${legs.length > 5 ? `<details class="research-reason"><summary>${legs.length - 5} more</summary><div>${legs.slice(5).map(trackLegHtml).join('')}</div></details>` : ''}` : ''}`;
}

function trackResearchSection(block: TrackResearchBlock, shapeId: TrackResearchShapeId): string {
  const shape = block.shapes?.[shapeId];
  const items = Array.isArray(shape) ? shape : [];
  if (!items.length) return '';
  const label = TRACK_SHAPE_LABELS[shapeId];
  return `<section class="profit-section">${stripHead(label, `${TRACK_SHAPE_NOTES[shapeId]} No money on it.`)}${trackShapeBody(shapeId, items, label, TRACK_SHAPE_AUDIENCES[shapeId])}</section>`;
}

function homeResearchHistory(): string {
  const published = [
    ...(getParlayCardsPayload(selectedDate)?.researchHistory ?? []),
    ...(getProfitDeskPayload(selectedDate)?.researchHistory ?? []),
  ].sort((a, b) => a.publishedAt.localeCompare(b.publishedAt));
  if (!published.length) return '';
  const word = (result: string): string => RESULT_WORDS[result] ?? result;
  const rows = published.map(entry => {
    const item = entry.selection;
    const parlay = 'legs' in item;
    const legs = parlay ? item.legs : [item];
    const label = parlay ? 'Parlay' : entry.kind === 'props' ? 'Prop' : 'Pick';
    const picks = legs.map((leg, i) => `${withoutMatchup(leg.pick || '')} ${formatAmericanOddsValue(leg.oddsAmerican)}${parlay ? ` (${word(entry.legResults[i]).toLowerCase()})` : ''}`).join('; ');
    const game = parlay ? '' : gameAndTime((legs[0] as { game?: string }).game, '');
    return `<tr><th scope="row">${escapeHtml(picks)}<span>${escapeHtml([game, `${label}, posted ${formatStart(entry.publishedAt)}`].filter(Boolean).join('. '))}</span></th><td class="${entry.result === 'win' ? 'positive' : entry.result === 'loss' ? 'negative' : ''}">${escapeHtml(word(entry.result))}</td></tr>`;
  });
  return `<details class="home-research-history"${selectedDate < centralDateKey() ? ' open' : ''}>
    <summary>Everything we posted for this day (${rows.length})</summary>
    <table class="plain-table"><tbody>${rows.join('')}</tbody></table></details>`;
}

function renderHomeProfitDesk(): void {
  const section = document.getElementById('home-profit-desk');
  if (!section) return;
  // Both lists are slate-wide in Profit Desk. Keep mixed-sport parlays intact
  // and never substitute a previous day's picks for an unpublished slate.
  const block = getParlayCardsPayload(selectedDate)?.trackResearch;
  const multiplier = block?.shapes?.multiplier_parlay;
  const payload = getProfitDeskPayload(selectedDate);
  const { rows, note } = oneSide(profitDeskResearchRows(payload), row => rowClaim({ sport: row.sport, matchup: row.game, pick: withoutMatchup(String(row.pick || '')), player: row.player }), 'our list of likely picks');
  const history = homeResearchHistory();
  // One leg on the other side of a pick that stands takes the parlay with it.
  const legs = Array.isArray(multiplier) ? multiplier.flatMap(card => 'legs' in card ? card.legs : [card]) : [];
  const crossed = legs.map(leg => rowClaim({ sport: leg.sport, matchup: leg.game, pick: withoutMatchup(leg.pick), market: leg.market, player: leg.player }))
    .flatMap(claim => { const by = homeSides.against(claim); return claim && by ? [{ title: `the parlay with ${claim.title}`, by }] : []; });
  const parlay = !block || !legs.length ? '' : crossed.length ? `<p class="strip-none">${escapeHtml(leftOutText(crossed.slice(0, 1)))}</p>`
    : trackResearchSection(block, 'multiplier_parlay');
  const picks = `${rows.length ? profitDeskResearchSection(payload, rows) : ''}${note}`;
  const loading = !parlay && !picks && !history && isPickHistoryLoading();
  section.hidden = !parlay && !picks && !history && !loading;
  section.innerHTML = loading ? '<p class="research-empty">Loading the Profit desk…</p>' : `${picks}${parlay}${history}`;
}

function trackResearchHtml(payload: ParlayCardsPayload | null): string {
  const block = payload?.trackResearch;
  if (!block || typeof block !== 'object') return '';
  const sections = TRACK_SHAPE_ORDER.map(shapeId => trackResearchSection(block, shapeId)).join('');
  return sections ? `<div class="track-research" data-track-research="true">${sections}</div>` : '';
}

function renderParlays(): void {
  const container = document.getElementById('parlays-container');
  if (!container) return;
  ensureSelection();
  const today = centralDateKey();
  const requestedDate = selectedDate || today;
  const payload = getParlayCardsPayload(requestedDate) || (selectedDate ? null : getParlayCardsPayload());
  const key = payload?.date || requestedDate;
  const modeCards = parlayCardsForMode(payload);
  const allCards = payload?.cards || [];
  const teamCardCount = allCards.filter(card => parlayCardPickMode(card) === 'team').length;
  const playerCardCount = allCards.filter(card => parlayCardPickMode(card) === 'player').length;
  const otherMode = activePickMode === 'team' ? 'player' : 'team';
  const otherModeCount = activePickMode === 'team' ? playerCardCount : teamCardCount;
  const visibleCards = modeCards.filter(parlayResultMatches);
  const viewOptions = parlayFilterOptions(visibleCards, payload);
  const activeView = viewOptions.find(option => option.key === parlayView) || viewOptions[0];
  if (!viewOptions.some(option => option.key === parlayView)) parlayView = 'all';
  const modeName = activePickMode === 'player' ? 'player prop' : 'team';
  const resultOptions: Array<{ key: ResultMode; label: string }> = [
    { key: 'pending', label: 'Open' },
    { key: 'all', label: 'All' },
    { key: 'settled', label: 'Results' },
  ];
  const body = !payload ? '' : !modeCards.length
    ? otherModeCount ? `<p class="research-empty">No ${modeName} parlays for this day. Switch to ${otherMode === 'team' ? 'Team picks' : 'Player props'} at the top to see ${countOf(otherModeCount, 'parlays')}.</p>` : ''
    : `${resultControl(resultOptions, parlayResultMode)}
      ${viewOptions.length > 2 ? `<div class="daily-view-nav" role="tablist" aria-label="Kinds of parlay">${viewOptions.map(option => `<button class="daily-view-tab ${activeView.key === option.key ? 'active' : ''}" type="button" role="tab" aria-selected="${activeView.key === option.key}" onclick="setParlayView('${escapeHtml(option.key)}')">${escapeHtml(option.label)} <span class="daily-view-tab-count">${option.count}</span></button>`).join('')}</div>` : ''}
      <div class="daily-active-content">${parlaySections(visibleCards, parlayView, payload)}</div>`;
  const rankings = payload ? parlayRankingsPanel(parlayRankingsForCards(parlayRankingCardsForDate(key, modeCards, payload.engineVersion), payload)) : '';
  const ideas = trackResearchHtml(payload);
  container.innerHTML = body || rankings || ideas
    ? `${body ? `<section class="profit-section">${stripHead('Parlays', `Two picks combined, for ${dateLabel(key, true)}. We track these; they aren’t bets.`)}${body}</section>` : ''}${ideas}${rankings}`
    : '';
}

function resultControl(options: Array<{ key: ResultMode; label: string }>, active: ResultMode): string {
  return `<div class="home-mode-segment" role="group" aria-label="Which parlays to show">${options.map(option => `<button type="button" class="home-mode-btn ${active === option.key ? 'active' : ''}" aria-pressed="${active === option.key}" onclick="setParlayResultMode('${option.key}')">${option.label}</button>`).join('')}</div>`;
}

// A date change or history refresh should only rebuild the visible tab.
let rankingsDirty = true;
function render(): void {
  rankingsDirty = true;
  const active = document.querySelector('.tab-content.active');
  renderTab(active?.id.replace(/^tab-/, '') || 'home');
}

function switchTab(name: string): void {
  // The standalone Parlays tab merged into Profit Desk; keep old deep
  // links working.
  if (name === 'parlays') name = 'profit';
  calendarOpen = false;
  dailyCalendarOpen = false;
  profitCalendarOpen = false;
  parlayCalendarOpen = false;
  filterMoreOpen = false;
  document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(tab => tab.classList.remove('active'));
  document.querySelector<HTMLElement>(`.tab[onclick*="'${name}'"]`)?.classList.add('active');
  document.getElementById(`tab-${name}`)?.classList.add('active');
  renderTab(name);
}

function renderTab(name: string): void {
  if (name === 'home') renderHome();
  if (name === 'fair') {
    settleHomeSides(centralDateKey());
    renderFairPrices();
    void refreshFairPrices().then(renderFairPrices);
  }
  if (name === 'rankings' && rankingsDirty) {
    renderRankings();
    rankingsDirty = false;
  }
  if (name === 'search') renderSearch();
  if (name === 'daily') renderDaily();
  if (name === 'profit') {
    renderProfit();
    renderParlays();
  }
}

function setHomeResultMode(mode: string): void {
  if (mode === 'pending' || mode === 'all' || mode === 'settled') {
    homeMode = mode;
    renderHome();
  }
}

function toggleHomeDatePicker(event?: Event): void {
  event?.stopPropagation();
  calendarOpen = !calendarOpen;
  dailyCalendarOpen = false;
  profitCalendarOpen = false;
  parlayCalendarOpen = false;
  renderHome();
}

function toggleDailyDatePicker(event?: Event): void {
  event?.stopPropagation();
  dailyCalendarOpen = !dailyCalendarOpen;
  calendarOpen = false;
  profitCalendarOpen = false;
  parlayCalendarOpen = false;
  renderDaily();
}

function toggleProfitDatePicker(event?: Event): void {
  event?.stopPropagation();
  profitCalendarOpen = !profitCalendarOpen;
  calendarOpen = false;
  dailyCalendarOpen = false;
  parlayCalendarOpen = false;
  renderProfit();
}

function toggleParlayDatePicker(event?: Event): void {
  event?.stopPropagation();
  parlayCalendarOpen = !parlayCalendarOpen;
  calendarOpen = false;
  dailyCalendarOpen = false;
  profitCalendarOpen = false;
  renderParlays();
}

function normalizeTeam(value: unknown): string {
  return String(value || '').toLowerCase().replace(/[^a-z0-9 ]/g, ' ').replace(/\b(the|baseball|basketball|club)\b/g, ' ').replace(/\s+/g, ' ').trim();
}

function canonicalTeamToken(value: unknown): string {
  const normalized = normalizeTeam(value);
  const multiWordNames = [
    'red sox',
    'white sox',
    'blue jays',
    'trail blazers',
    'golden knights',
    'maple leafs',
    'red wings',
  ];
  const suffix = multiWordNames.find(name => normalized === name || normalized.endsWith(` ${name}`));
  return suffix || normalized.split(' ').at(-1) || normalized;
}

function teamMatches(label: string, team: Record<string, unknown>): boolean {
  const target = normalizeTeam(label);
  const names = [team.displayName, team.shortDisplayName, team.name, team.abbreviation].map(normalizeTeam);
  return names.some(name => name && (name === target || name.includes(target) || target.includes(name)));
}

function teamsForPick(pick: Pick): [string, string] | null {
  if (pick.away_team && pick.home_team) return [String(pick.away_team), String(pick.home_team)];
  const matchup = gameName(pick).split(/\s+(?:vs|@)\s+/i).map(value => value.trim()).filter(Boolean);
  return matchup.length === 2 ? [matchup[0], matchup[1]] : null;
}

function findEspnEventForPick(pick: Pick, events: unknown[]): { event: Record<string, unknown>; game: Record<string, unknown> } | null {
  const teams = teamsForPick(pick);
  if (!teams) return null;
  for (const event of events) {
    if (!event || typeof event !== 'object') continue;
    const eventObject = event as Record<string, unknown>;
    const competition = eventObject.competitions;
    const game = Array.isArray(competition) ? competition[0] as Record<string, unknown> : null;
    const competitors = Array.isArray(game?.competitors) ? game.competitors as Record<string, unknown>[] : [];
    if (competitors.length !== 2) continue;
    const teamObjects = competitors.map(competitor => competitor.team as Record<string, unknown>);
    if ((teamMatches(teams[0], teamObjects[0]) && teamMatches(teams[1], teamObjects[1])) ||
        (teamMatches(teams[0], teamObjects[1]) && teamMatches(teams[1], teamObjects[0]))) return { event: eventObject, game };
  }
  return null;
}

function espnStatus(event: Record<string, unknown>, game: Record<string, unknown>): Record<string, unknown> {
  const status = game.status || event.status;
  if (!status || typeof status !== 'object') return {};
  const type = (status as Record<string, unknown>).type;
  return type && typeof type === 'object' ? type as Record<string, unknown> : {};
}

function homeScoreInfo(sport: string, event: Record<string, unknown>, game: Record<string, unknown>): HomeScoreInfo {
  const competitors = Array.isArray(game.competitors) ? game.competitors as Record<string, unknown>[] : [];
  const away = competitors.find(competitor => competitor.homeAway === 'away') || competitors[0] || {};
  const home = competitors.find(competitor => competitor.homeAway === 'home') || competitors[1] || {};
  const teamCode = (competitor: Record<string, unknown>): string => {
    const team = competitor.team && typeof competitor.team === 'object' ? competitor.team as Record<string, unknown> : {};
    return String(team.abbreviation || team.shortDisplayName || team.name || '').trim();
  };
  const type = espnStatus(event, game);
  const state = String(type.state || '').toLowerCase();
  const name = String(type.name || '').toUpperCase();
  const detail = String(type.shortDetail || type.detail || type.description || '').trim();
  const delayed = ['STATUS_POSTPONED', 'STATUS_SUSPENDED', 'STATUS_CANCELED', 'STATUS_CANCELLED'].includes(name);
  const final = Boolean(type.completed) || state === 'post' || ['STATUS_FINAL', 'STATUS_FULL_TIME'].includes(name);
  const live = state === 'in';
  const awayScore = Number(away.score);
  const homeScore = Number(home.score);
  const hasScore = Number.isFinite(awayScore) && Number.isFinite(homeScore);
  const score = hasScore ? `${teamCode(away)} ${awayScore}, ${teamCode(home)} ${homeScore}` : '';
  const startTime = String(game.date || event.date || '');
  const tone: HomeScoreInfo['tone'] = delayed ? 'delayed' : final ? 'final' : live ? 'live' : 'pregame';
  const text = delayed
    ? detail || 'Delayed'
    : final ? score ? `Final: ${score}` : 'Final'
      : live ? score ? `${score} (${detail || 'live'})` : detail || 'Live'
        : startTime ? formatStart(startTime) : detail || 'Scheduled';
  return { eventId: String(event.id || ''), sport, tone, text, startTime };
}

function homeScoreChipHtml(info: HomeScoreInfo | undefined, fallbackStart: unknown, gameLabel: string): string {
  if (!info) {
    return fallbackStart ? `<span class="home-score-chip pregame">${escapeHtml(formatStart(fallbackStart))}</span>` : '';
  }
  const sportSlug = info.sport === 'CFB' ? 'college-football' : info.sport.toLowerCase();
  const url = info.eventId ? `https://www.espn.com/${sportSlug}/game/_/gameId/${encodeURIComponent(info.eventId)}` : '';
  const tag = url ? 'a' : 'span';
  const attrs = url ? ` href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer" title="Open ESPN box score for ${escapeHtml(gameLabel)}"` : '';
  return `<${tag} class="home-score-chip ${info.tone}"${attrs}>${escapeHtml(info.text)}</${tag}>`;
}

function homeTabActive(): boolean {
  return Boolean(document.getElementById('tab-home')?.classList.contains('active'));
}

async function refreshHomeScores(date: string, picks: Pick[]): Promise<void> {
  if (!date || !picks.length || !homeTabActive()) return;
  const supported = picks.filter(pick => ESPN_ENDPOINTS[pick.sport]);
  if (!supported.length) return;
  const key = `${date}::${[...new Set(supported.map(gameKey))].sort().join('|')}`;
  const now = Date.now();
  if (homeScoreRefreshKey === key || now - (homeScoreFetches.get(key) || 0) < HOME_SCORE_TTL_MS) return;
  homeScoreRefreshKey = key;
  homeScoreFetches.set(key, now);
  let changed = false;
  const bySport = new Map<string, Pick[]>();
  supported.forEach(pick => bySport.set(pick.sport, [...(bySport.get(pick.sport) || []), pick]));

  try {
    for (const [sport, sportPicks] of bySport) {
      const endpoint = ESPN_ENDPOINTS[sport];
      try {
        const payload = await fetchJsonWithTimeout<{ events?: unknown[] }>(`https://site.api.espn.com/apis/site/v2/sports/${endpoint[0]}/${endpoint[1]}/scoreboard?dates=${date.replace(/-/g, '')}${sport === 'CFB' ? '&groups=80&limit=1000' : ''}`);
        if (!payload) continue;
        sportPicks.forEach(pick => {
          const matched = findEspnEventForPick(pick, payload.events || []);
          if (!matched) return;
          const next = homeScoreInfo(sport, matched.event, matched.game);
          const previous = homeScores.get(gameKey(pick));
          if (JSON.stringify(previous) !== JSON.stringify(next)) {
            homeScores.set(gameKey(pick), next);
            changed = true;
          }
          if (next.startTime) setLocalGameTime(pick.id, next.startTime);
        });
      } catch {
        // A missing scoreboard should not prevent the rest of the Home slate from rendering.
      }
    }
  } finally {
    homeScoreRefreshKey = '';
  }

  if (changed && homeTabActive()) renderHome();
}

function scoreForTeam(game: Record<string, unknown>, label: string): [number, number] | null {
  const competitors = Array.isArray(game.competitors) ? game.competitors as Record<string, unknown>[] : [];
  const selected = competitors.find(competitor => teamMatches(label, competitor.team as Record<string, unknown>));
  const opponent = competitors.find(competitor => competitor !== selected);
  if (!selected || !opponent) return null;
  return [Number(selected.score), Number(opponent.score)];
}

function lineScoreRuns(competitor: Record<string, unknown>, inning: number): number | null {
  const linescores = Array.isArray(competitor.linescores)
    ? competitor.linescores
    : Array.isArray(competitor.lineScores) ? competitor.lineScores : [];
  const entry = linescores[inning - 1];
  if (!entry || typeof entry !== 'object') return null;
  const raw = (entry as Record<string, unknown>).value
    ?? (entry as Record<string, unknown>).score
    ?? (entry as Record<string, unknown>).runs;
  const runs = Number(raw);
  return Number.isFinite(runs) ? runs : null;
}

function firstFiveRuns(competitor: Record<string, unknown>): number | null {
  const runs = Array.from({ length: 5 }, (_, index) => lineScoreRuns(competitor, index + 1));
  return runs.some(value => value == null) ? null : runs.reduce<number>((sum, value) => sum + Number(value), 0);
}

function firstFiveScoreForTeam(game: Record<string, unknown>, label: string): [number, number] | null {
  const competitors = Array.isArray(game.competitors) ? game.competitors as Record<string, unknown>[] : [];
  const selected = competitors.find(competitor => teamMatches(label, competitor.team as Record<string, unknown>));
  const opponent = competitors.find(competitor => competitor !== selected);
  if (!selected || !opponent) return null;
  const selectedRuns = firstFiveRuns(selected);
  const opponentRuns = firstFiveRuns(opponent);
  return selectedRuns == null || opponentRuns == null ? null : [selectedRuns, opponentRuns];
}

function gradePick(pick: Pick, game: Record<string, unknown>): PickResult {
  const text = gradeablePickText(pick.pick);
  if (!text) return 'pending';
  const lower = text.toLowerCase();
  const competitors = Array.isArray(game.competitors) ? game.competitors as Record<string, unknown>[] : [];
  const scores = competitors.map(competitor => Number(competitor.score));
  if (scores.some(score => !Number.isFinite(score))) return 'pending';

  const noRunInning = lower.match(/\binning\s+([1-8])\s*[-:–—]?\s*no\s+runs?\s+scored\b/);
  if (pick.sport === 'MLB' && noRunInning) {
    const runs = competitors.map(competitor => lineScoreRuns(competitor, Number(noRunInning[1])));
    if (runs.some(value => value == null)) return 'pending';
    return runs.reduce<number>((sum, value) => sum + Number(value), 0) === 0 ? 'win' : 'loss';
  }

  const firstFive = pick.sport === 'MLB' && (
    ['f5_side', 'f5_total', 'first_five', 'first-five'].includes(String(pick.market || '').toLowerCase())
    || /\bf5\b|first\s*five/.test(lower)
  );
  if (firstFive) {
    const totalMatch = lower.match(/\b(over|under)\s+(\d+(?:\.\d+)?)\s*(?:f5|first\s*five)\b/);
    if (totalMatch) {
      const firstFiveScores = competitors.map(firstFiveRuns);
      if (firstFiveScores.some(value => value == null)) return 'pending';
      const total = firstFiveScores.reduce<number>((sum, value) => sum + Number(value), 0);
      const line = Number(totalMatch[2]);
      if (total === line) return 'push';
      return totalMatch[1] === 'over' ? (total > line ? 'win' : 'loss') : (total < line ? 'win' : 'loss');
    }
    const team = String(pick.team || text.replace(/\s+(?:f5|first\s*five)\s+ml\b/i, '')).trim();
    const score = firstFiveScoreForTeam(game, team);
    if (!score) return 'pending';
    return score[0] === score[1] ? 'push' : score[0] > score[1] ? 'win' : 'loss';
  }

  const total = scores[0] + scores[1];
  const totalMatch = lower.match(/\b(over|under)\s+(\d+(?:\.\d+)?)/);
  const teamGoals = lower.match(/^(.*?)\s+(over|under)\s+(\d+(?:\.\d+)?)\s*tg\b/);
  const teamTotal = lower.match(/^(.*?)\s+team total\s+(over|under)\s+(\d+(?:\.\d+)?)/);
  const teamMarket = teamTotal || teamGoals;
  if (teamMarket) {
    const score = scoreForTeam(game, teamMarket[1]);
    if (!score) return 'pending';
    const line = Number(teamMarket[3]);
    if (score[0] === line) return 'push';
    return teamMarket[2] === 'over' ? (score[0] > line ? 'win' : 'loss') : (score[0] < line ? 'win' : 'loss');
  }
  if (totalMatch) {
    const line = Number(totalMatch[2]);
    if (total === line) return 'push';
    return totalMatch[1] === 'over' ? (total > line ? 'win' : 'loss') : (total < line ? 'win' : 'loss');
  }
  const spread = text.match(/^(.*?)\s+([+-]\d+(?:\.\d+)?)/);
  if (spread) {
    const score = scoreForTeam(game, spread[1]);
    if (!score) return 'pending';
    const adjusted = score[0] + Number(spread[2]);
    return adjusted === score[1] ? 'push' : adjusted > score[1] ? 'win' : 'loss';
  }
  const moneyline = text.match(/^(.*?)\s+(?:ML|moneyline|to win|wins?)\b/i);
  const team = moneyline?.[1] || String(pick.team || '').trim();
  if (team) {
    const score = scoreForTeam(game, team);
    if (!score) return 'pending';
    return score[0] === score[1] ? 'push' : score[0] > score[1] ? 'win' : 'loss';
  }
  return 'pending';
}

type PlayerPropDescriptor = {
  playerName: string;
  playerIds: string[];
  statKey: string;
  selection: 'OVER' | 'UNDER';
  line: number;
};

function playerPropDescriptor(pick: Pick): PlayerPropDescriptor | null {
  const playerName = String(pick.player_name || pick.player || '').trim();
  const playerIds = [pick.player_id, pick.market_athlete_id]
    .map(value => String(value || '').trim())
    .filter(Boolean);
  const aliases: Record<string, string> = {
    totalrebounds: 'rebounds',
    threepointersmade: 'three_pointers_made',
    pointsreboundsassists: 'points_rebounds_assists',
    pointsrebounds: 'points_rebounds',
    pointsassists: 'points_assists',
    stealsblocks: 'steals_blocks',
    hitsrunsrbis: 'hits_runs_rbis',
    batterwalks: 'batter_walks',
    batterstrikeouts: 'batter_strikeouts',
    totalbases: 'total_bases',
    homeruns: 'home_runs',
    stolenbases: 'stolen_bases',
    pitcherwalksallowed: 'pitcher_walks_allowed',
    pitcheroutsrecorded: 'pitcher_outs_recorded',
    pitcherhitsallowed: 'pitcher_hits_allowed',
    pitcherearnedrunsallowed: 'pitcher_earned_runs_allowed',
  };
  const rawStatKey = String(pick.stat_key || pick.market || '').trim().toLowerCase();
  const compactStatKey = rawStatKey.replace(/[^a-z0-9]/g, '');
  const statKey = aliases[compactStatKey] || rawStatKey.replace(/\s+/g, '_');
  const selection = String(pick.selection || pick.direction || '').trim().toUpperCase();
  const line = Number(pick.line ?? pick.market_line);
  if (!playerName || !statKey || (selection !== 'OVER' && selection !== 'UNDER') || !Number.isFinite(line)) return null;
  return { playerName, playerIds, statKey, selection, line };
}

function normalizePersonName(value: unknown): string[] {
  return String(value || '').toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
    .replace(/\b(jr|sr|ii|iii|iv)\b/g, '').replace(/[^a-z0-9 ]/g, ' ')
    .replace(/\s+/g, ' ').trim().split(' ').filter(Boolean);
}

function personNamesMatch(left: unknown, right: unknown): boolean {
  const a = normalizePersonName(left);
  const b = normalizePersonName(right);
  if (!a.length || !b.length || a.at(-1) !== b.at(-1)) return false;
  return a.join(' ') === b.join(' ') || a[0] === b[0] || a[0]?.[0] === b[0]?.[0];
}

function numericStat(value: unknown): number | null {
  if (value == null || value === '') return null;
  const text = String(value).split('/', 1)[0].trim();
  const number = Number(text);
  return Number.isFinite(number) ? number : null;
}

function inningsToOuts(value: unknown): number | null {
  const text = String(value ?? '').trim();
  if (!text) return null;
  const [innings, partial = '0'] = text.split('.', 2);
  const whole = Number(innings);
  const remainder = Number(partial.slice(0, 1));
  return Number.isFinite(whole) && Number.isFinite(remainder) ? (whole * 3) + Math.min(2, Math.max(0, remainder)) : null;
}

function mlbLivePlayerRecord(feed: Record<string, unknown>, descriptor: PlayerPropDescriptor): Record<string, unknown> | null {
  const liveData = feed.liveData && typeof feed.liveData === 'object' ? feed.liveData as Record<string, unknown> : {};
  const boxscore = liveData.boxscore && typeof liveData.boxscore === 'object' ? liveData.boxscore as Record<string, unknown> : {};
  const teams = boxscore.teams && typeof boxscore.teams === 'object' ? boxscore.teams as Record<string, unknown> : {};
  let nameMatch: Record<string, unknown> | null = null;
  for (const side of ['away', 'home']) {
    const team = teams[side] && typeof teams[side] === 'object' ? teams[side] as Record<string, unknown> : {};
    const roster = team.players && typeof team.players === 'object' ? team.players as Record<string, unknown> : {};
    for (const candidate of Object.values(roster)) {
      if (!candidate || typeof candidate !== 'object') continue;
      const record = candidate as Record<string, unknown>;
      const person = record.person && typeof record.person === 'object' ? record.person as Record<string, unknown> : {};
      const personId = String(person.id || '').trim();
      if (personId && descriptor.playerIds.includes(personId)) return record;
      if (!nameMatch && personNamesMatch(descriptor.playerName, person.fullName)) nameMatch = record;
    }
  }
  return nameMatch;
}

function mlbLivePlayerHasActivity(feed: Record<string, unknown>, descriptor: PlayerPropDescriptor): boolean {
  const player = mlbLivePlayerRecord(feed, descriptor);
  if (!player) return false;
  const stats = player.stats && typeof player.stats === 'object' ? player.stats as Record<string, unknown> : {};
  const batting = stats.batting && typeof stats.batting === 'object' ? stats.batting as Record<string, unknown> : {};
  const pitching = stats.pitching && typeof stats.pitching === 'object' ? stats.pitching as Record<string, unknown> : {};
  return Object.keys(batting).length > 0 || Object.keys(pitching).length > 0;
}

function espnPlayerStat(summary: Record<string, unknown>, descriptor: PlayerPropDescriptor): number | null {
  const boxscore = summary.boxscore && typeof summary.boxscore === 'object' ? summary.boxscore as Record<string, unknown> : {};
  const players = Array.isArray(boxscore.players) ? boxscore.players as Record<string, unknown>[] : [];
  const values: Record<string, number> = {};
  for (const teamBlock of players) {
    const sections = Array.isArray(teamBlock.statistics) ? teamBlock.statistics as Record<string, unknown>[] : [];
    for (const section of sections) {
      const labels = Array.isArray(section.labels) ? section.labels.map(label => String(label).trim().toUpperCase()) : [];
      const athletes = Array.isArray(section.athletes) ? section.athletes as Record<string, unknown>[] : [];
      for (const athlete of athletes) {
        const person = athlete.athlete && typeof athlete.athlete === 'object' ? athlete.athlete as Record<string, unknown> : {};
        if (!personNamesMatch(descriptor.playerName, person.displayName)) continue;
        const stats = Array.isArray(athlete.stats) ? athlete.stats : [];
        labels.forEach((label, index) => {
          const value = label === 'IP' ? inningsToOuts(stats[index]) : numericStat(stats[index]);
          if (value != null) values[label] = value;
        });
      }
    }
  }
  const components: Record<string, string[]> = {
    points_rebounds_assists: ['points', 'rebounds', 'assists'],
    points_rebounds: ['points', 'rebounds'],
    points_assists: ['points', 'assists'],
    steals_blocks: ['steals', 'blocks'],
    hits_runs_rbis: ['hits', 'runs', 'rbis'],
  };
  if (components[descriptor.statKey]) {
    const numbers = components[descriptor.statKey].map(statKey => espnPlayerStat(summary, { ...descriptor, statKey }));
    return numbers.every(value => value != null) ? numbers.reduce<number>((sum, value) => sum + Number(value), 0) : null;
  }
  const labels: Record<string, string[]> = {
    points: ['PTS'], rebounds: ['REB', 'TREB', 'TOTREB', 'TOTAL REBOUNDS'], assists: ['AST'],
    three_pointers_made: ['3PM', '3PT', '3FGM', 'FG3M'], steals: ['STL'], blocks: ['BLK'],
    hits: ['H', 'HITS'], runs: ['R', 'RUNS'], rbis: ['RBI', 'RBIS'], batter_walks: ['BB', 'WALKS'],
    batter_strikeouts: ['K', 'SO'], doubles: ['2B'], triples: ['3B'], home_runs: ['HR'],
    stolen_bases: ['SB'], strikeouts: ['K', 'SO'], pitcher_walks_allowed: ['BB', 'WALKS'],
    pitcher_outs_recorded: ['IP'], pitcher_hits_allowed: ['H', 'HITS'], pitcher_earned_runs_allowed: ['ER'],
  };
  for (const label of labels[descriptor.statKey] || []) if (values[label] != null) return values[label];
  const hits = values.H;
  const doubles = values['2B'];
  const triples = values['3B'];
  const homers = values.HR;
  if ([hits, doubles, triples, homers].every(value => value != null)) {
    const singles = Math.max(0, hits - doubles - triples - homers);
    if (descriptor.statKey === 'singles') return singles;
    if (descriptor.statKey === 'total_bases') return singles + (2 * doubles) + (3 * triples) + (4 * homers);
  }
  return null;
}

function mlbLivePlayerStat(feed: Record<string, unknown>, descriptor: PlayerPropDescriptor): number | null {
  const player = mlbLivePlayerRecord(feed, descriptor);
  if (!player) return null;
  const stats = player.stats && typeof player.stats === 'object' ? player.stats as Record<string, unknown> : {};
  const batting = stats.batting && typeof stats.batting === 'object' ? stats.batting as Record<string, unknown> : {};
  const pitching = stats.pitching && typeof stats.pitching === 'object' ? stats.pitching as Record<string, unknown> : {};
  const get = (record: Record<string, unknown>, key: string): number | null => numericStat(record[key]);
  const batterKeys: Record<string, string> = {
    hits: 'hits', runs: 'runs', rbis: 'rbi', batter_walks: 'baseOnBalls', batter_strikeouts: 'strikeOuts',
    doubles: 'doubles', triples: 'triples', home_runs: 'homeRuns', stolen_bases: 'stolenBases',
  };
  const pitcherKeys: Record<string, string> = {
    strikeouts: 'strikeOuts', pitcher_walks_allowed: 'baseOnBalls', pitcher_outs_recorded: 'outs',
    pitcher_hits_allowed: 'hits', pitcher_earned_runs_allowed: 'earnedRuns',
  };
  if (batterKeys[descriptor.statKey]) return get(batting, batterKeys[descriptor.statKey]);
  if (pitcherKeys[descriptor.statKey]) return get(pitching, pitcherKeys[descriptor.statKey]);
  if (descriptor.statKey === 'hits_runs_rbis') {
    const values = ['hits', 'runs', 'rbi'].map(key => get(batting, key));
    return values.every(value => value != null) ? values.reduce<number>((sum, value) => sum + Number(value), 0) : null;
  }
  const totalBases = get(batting, 'totalBases');
  if (descriptor.statKey === 'total_bases' && totalBases != null) return totalBases;
  const values = ['hits', 'doubles', 'triples', 'homeRuns'].map(key => get(batting, key));
  if (values.every(value => value != null)) {
    const [hits, doubles, triples, homers] = values.map(Number);
    const singles = Math.max(0, hits - doubles - triples - homers);
    if (descriptor.statKey === 'singles') return singles;
    if (descriptor.statKey === 'total_bases') return singles + (2 * doubles) + (3 * triples) + (4 * homers);
  }
  return null;
}

function gradePlayerValue(descriptor: PlayerPropDescriptor, actual: number | null): PickResult {
  if (actual == null) return 'pending';
  if (actual === descriptor.line) return 'push';
  return descriptor.selection === 'OVER'
    ? actual > descriptor.line ? 'win' : 'loss'
    : actual < descriptor.line ? 'win' : 'loss';
}

function gradeMlbPlayerValue(descriptor: PlayerPropDescriptor, feed: Record<string, unknown>): PickResult {
  const result = gradePlayerValue(descriptor, mlbLivePlayerStat(feed, descriptor));
  if (result !== 'pending') return result;
  if (mlbGameIsFinal(feed) && mlbLivePlayerRecord(feed, descriptor) && !mlbLivePlayerHasActivity(feed, descriptor)) return 'push';
  return 'pending';
}

function fetchRemoteJson(url: string): Promise<Record<string, unknown> | null> {
  return fetchJsonWithTimeout<Record<string, unknown>>(url);
}

function findMlbGamePk(schedule: Record<string, unknown>, pick: Pick): string {
  const teams = teamsForPick(pick);
  if (!teams) return '';
  const expected = new Set(teams.map(canonicalTeamToken));
  const dates = Array.isArray(schedule.dates) ? schedule.dates as Record<string, unknown>[] : [];
  for (const date of dates) {
    const games = Array.isArray(date.games) ? date.games as Record<string, unknown>[] : [];
    for (const game of games) {
      const gameTeams = game.teams && typeof game.teams === 'object' ? game.teams as Record<string, unknown> : {};
      const actual = ['away', 'home'].map(side => {
        const entry = gameTeams[side] && typeof gameTeams[side] === 'object' ? gameTeams[side] as Record<string, unknown> : {};
        const team = entry.team && typeof entry.team === 'object' ? entry.team as Record<string, unknown> : {};
        return canonicalTeamToken(team.name);
      });
      if (actual.every(team => expected.has(team))) return String(game.gamePk || '');
    }
  }
  return '';
}

function mlbGameIsFinal(feed: Record<string, unknown>): boolean {
  const gameData = feed.gameData && typeof feed.gameData === 'object' ? feed.gameData as Record<string, unknown> : {};
  const status = gameData.status && typeof gameData.status === 'object' ? gameData.status as Record<string, unknown> : {};
  const abstract = String(status.abstractGameState || '').trim().toLowerCase();
  const coded = String(status.codedGameState || '').trim().toUpperCase();
  return abstract === 'final' || coded === 'F';
}

async function gradeDate(date: string, picks: Pick[]): Promise<number> {
  let graded = 0;
  const dateParam = date.replace(/-/g, '');
  const summaryCache = new Map<string, Record<string, unknown> | null>();
  const mlbFeedCache = new Map<string, Record<string, unknown> | null>();
  let mlbSchedule: Record<string, unknown> | null | undefined;
  for (const [sport, endpoint] of Object.entries(ESPN_ENDPOINTS)) {
    const sportPicks = picks.filter(pick => pick.sport === sport && isOpenPick(pick));
    if (!sportPicks.length) continue;
    try {
      const payload = await fetchJsonWithTimeout<{ events?: unknown[] }>(`https://site.api.espn.com/apis/site/v2/sports/${endpoint[0]}/${endpoint[1]}/scoreboard?dates=${dateParam}${sport === 'CFB' ? '&groups=80&limit=1000' : ''}`);
      if (!payload) continue;
      for (const pick of sportPicks) {
        const matched = findEspnEventForPick(pick, payload.events || []);
        if (!matched) continue;
        const { event, game } = matched;
        const startTime = String(game.date || '');
        if (startTime) setLocalGameTime(pick.id, startTime);
        const status = game.status as { type?: { completed?: boolean; name?: string } } | undefined;
        const statusName = String(status?.type?.name || '').toUpperCase();
        if (['STATUS_POSTPONED', 'STATUS_CANCELED', 'STATUS_CANCELLED'].includes(statusName)) {
          setLocalResult(pick.id, 'push');
          graded += 1;
        } else if (status?.type?.completed) {
          let result: PickResult = 'pending';
          const descriptor = playerPropDescriptor(pick);
          if (!descriptor) {
            result = gradePick(pick, game);
          } else if (sport === 'MLB') {
            if (mlbSchedule === undefined) {
              mlbSchedule = await fetchRemoteJson(`https://statsapi.mlb.com/api/v1/schedule?sportId=1&date=${encodeURIComponent(date)}&hydrate=team`);
            }
            const gamePk = mlbSchedule ? findMlbGamePk(mlbSchedule, pick) : '';
            if (gamePk && !mlbFeedCache.has(gamePk)) {
              mlbFeedCache.set(gamePk, await fetchRemoteJson(`https://statsapi.mlb.com/api/v1.1/game/${encodeURIComponent(gamePk)}/feed/live`));
            }
            result = gamePk ? gradeMlbPlayerValue(descriptor, mlbFeedCache.get(gamePk) || {}) : 'pending';
          } else {
            const eventId = String(event.id || '');
            if (eventId && !summaryCache.has(eventId)) {
              summaryCache.set(eventId, await fetchRemoteJson(`https://site.api.espn.com/apis/site/v2/sports/${endpoint[0]}/${endpoint[1]}/summary?event=${encodeURIComponent(eventId)}`));
            }
            result = gradePlayerValue(descriptor, eventId ? espnPlayerStat(summaryCache.get(eventId) || {}, descriptor) : null);
          }
          if (result !== 'pending') {
            setLocalResult(pick.id, result);
            graded += 1;
          }
        }
      }
    } catch {
      // One unavailable scoreboard should not block other sports or dates.
    }
  }

  const mlbPlayerPending = picks.filter(pick => (
    pick.sport === 'MLB'
    && isOpenPick(pick)
    && playerPropDescriptor(pick)
  ));
  if (mlbPlayerPending.length) {
    if (mlbSchedule === undefined) {
      mlbSchedule = await fetchRemoteJson(`https://statsapi.mlb.com/api/v1/schedule?sportId=1&date=${encodeURIComponent(date)}&hydrate=team`);
    }
    for (const pick of mlbPlayerPending) {
      const descriptor = playerPropDescriptor(pick);
      if (!descriptor) continue;
      const gamePk = mlbSchedule ? findMlbGamePk(mlbSchedule, pick) : '';
      if (!gamePk) continue;
      if (!mlbFeedCache.has(gamePk)) {
        mlbFeedCache.set(gamePk, await fetchRemoteJson(`https://statsapi.mlb.com/api/v1.1/game/${encodeURIComponent(gamePk)}/feed/live`));
      }
      const feed = mlbFeedCache.get(gamePk) || {};
      if (!mlbGameIsFinal(feed)) continue;
      const result = gradeMlbPlayerValue(descriptor, feed);
      if (result !== 'pending') {
        setLocalResult(pick.id, result);
        graded += 1;
      }
    }
  }

  return graded;
}

async function refreshAutoGrades(): Promise<void> {
  if (refreshInFlight) return;
  refreshInFlight = true;
  setRefreshStatus('Checking for new picks and scores…');
  const button = document.getElementById('refresh-btn') as HTMLButtonElement | null;
  if (button) button.disabled = true;
  try {
    void refreshSimulatorResearch();
    void refreshFairPrices(true).then(render);
    await loadAllData({ onHistory: () => { updateSyncStatus(); render(); } });
    updateSyncStatus();
    render();
    if (!didLatestCacheLoad()) return;
    const pending = [
      ...getAllPicks().filter(isOpenPick),
      ...(activePickMode === 'team' ? getResearchPicks().filter(isOpenPick) : []),
    ];
    const byDate = new Map<string, Pick[]>();
    pending.forEach(pick => byDate.set(pickDateKey(pick), [...(byDate.get(pickDateKey(pick)) || []), pick]));
    let graded = 0;
    for (const [date, picks] of byDate) graded += await gradeDate(date, picks);
    filterLedgerCache = null;
    render();
    setRefreshStatus(graded
      ? `Updated ${graded} finished pick${graded === 1 ? '' : 's'}`
      : activePickMode === 'player' ? 'Player props refreshed' : 'Picks refreshed — no additional results confirmed', 'ok');
  } catch {
    setRefreshStatus('Couldn’t check for updates right now', 'error');
  } finally {
    refreshInFlight = false;
    if (button) button.disabled = false;
  }
}

async function refreshForCentralClock(): Promise<void> {
  const today = centralDateKey();
  if (today !== lastCentralDate && followCentralToday) {
    selectedDate = today;
    calendarMonth = today.slice(0, 7);
  }
  lastCentralDate = today;
  await refreshAutoGrades();
}

function updatedAgoLabel(value: string): string {
  const timestamp = new Date(value).getTime();
  if (!Number.isFinite(timestamp)) return '';
  const minutes = Math.max(0, Math.floor((Date.now() - timestamp) / 60_000));
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} hr${hours === 1 ? '' : 's'} ago`;
  const days = Math.floor(hours / 24);
  return `${days} day${days === 1 ? '' : 's'} ago`;
}

function updateSyncStatus(): void {
  const status = getCacheStatus();
  latestPicksUpdatedAt = status.updatedAt;
  if (!didLatestCacheLoad()) {
    setRefreshStatus(status.date
      ? `Couldn’t load new picks. These are from ${dateLabel(status.date)}.`
      : 'Couldn’t load picks. Refresh to try again.', 'error');
    return;
  }
  const syncStatus = document.getElementById('sync-status');
  if (!syncStatus) return;
  const base = status.updatedAt ? `Updated ${updatedAgoLabel(status.updatedAt)}` : '';
  syncStatus.classList.remove('ok', 'error');
  syncStatus.textContent = isPickHistoryIncomplete()
    ? `${base}. Some past results didn’t load.`
    : isPickHistoryLoading() ? `${base}. Loading past results…` : base;
}

function switchPickMode(mode: PickMode): void {
  activePickMode = mode;
  setDataPickMode(mode);
  filterLedgerCache = null;
  activeFilters.clear();
  rankingSportFilters.clear();
  rankingSourceFilters.clear();
  rankingDecisionFilter = 'STAKED';
  researchDecisionFilter = 'STAKED';
  dailyDecisionFilter = 'ALL';
  homeMode = 'pending';
  homeDecisionFilter = 'ALL';
  dailyView = 'featured';
  profitView = 'card';
  profitDeskSport = 'ALL';
  parlayView = 'all';
  parlayResultMode = 'pending';
  selectedDate = '';
  followCentralToday = true;
  calendarMonth = '';
  calendarOpen = false;
  dailyCalendarOpen = false;
  profitCalendarOpen = false;
  parlayCalendarOpen = false;
  filterMoreOpen = false;
  expandedSourceKeys.clear();
  expandedResearchPickKeys.clear();
  homeScores.clear();
  const search = document.getElementById('search-input') as HTMLInputElement | null;
  if (search) {
    search.value = '';
    search.placeholder = mode === 'player'
      ? 'Player, team or source'
      : 'Team or source';
  }
  updateSyncStatus();
  render();
}

function goHome(event?: Event): void {
  event?.preventDefault();
  switchTab('home');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function applyScrapedToggleUI(hidden: boolean): void {
  document.body.classList.toggle('hide-scraped', hidden);
  document.getElementById('scraped-mode-toggle')?.setAttribute('aria-pressed', String(!hidden));
  const label = document.getElementById('scraped-mode-label');
  if (label) label.textContent = hidden ? 'Off' : 'On';
}

/** Hide or show every scraped-feed pick. Purely a view filter — the rows stay
 *  loaded and graded, and flipping it back restores them untouched. */
function toggleScrapedPicks(): void {
  const hidden = !getHideScrapedPicks();
  setHideScrapedPicks(hidden);
  applyScrapedToggleUI(hidden);
  filterLedgerCache = null;
  pruneRankingSourceFilters();
  render();
}

function applyTennisToggleUI(hidden: boolean): void {
  document.body.classList.toggle('hide-tennis', hidden);
  document.getElementById('tennis-mode-toggle')?.setAttribute('aria-pressed', String(!hidden));
  const label = document.getElementById('tennis-mode-label');
  if (label) label.textContent = hidden ? 'Off' : 'On';
}

/** Hide or show every tennis pick. Same shape as the scraped-feed toggle:
 *  a view filter over loaded, graded rows so rankings, home, search, and
 *  the shortlist all drop tennis together. */
function toggleTennisPicks(): void {
  const hidden = !getHideTennisPicks();
  setHideTennisPicks(hidden);
  applyTennisToggleUI(hidden);
  if (hidden) {
    activeFilters.delete('TENNIS');
    rankingSportFilters.delete('TENNIS');
  }
  filterLedgerCache = null;
  pruneRankingSourceFilters();
  render();
}

Object.assign(window, {
  clearBoardFilters,
  switchTab,
  toggleScrapedPicks,
  toggleTennisPicks,
  goHome,
  setHomeResultMode,
  setHomeDecisionFilter,
  setRankingDecisionFilter,
  setDailyView,
  setDailyDecisionFilter,
  setProfitView,
  setProfitDeskSport,
  setParlayView,
  setParlayResultMode,
  setDailySort,
  toggleHomeDatePicker,
  toggleDailyDatePicker,
  toggleProfitDatePicker,
  toggleParlayDatePicker,
  refreshAutoGrades,
  renderSearch,
});

document.addEventListener('click', event => {
  const wrap = document.getElementById('home-date-wrap');
  if (calendarOpen && wrap && !wrap.contains(event.target as Node)) {
    calendarOpen = false;
    renderHome();
  }
  const dailyWrap = document.getElementById('daily-date-wrap');
  if (dailyCalendarOpen && dailyWrap && !dailyWrap.contains(event.target as Node)) {
    dailyCalendarOpen = false;
    renderDaily();
  }
  const profitWrap = document.getElementById('profit-date-wrap');
  if (profitCalendarOpen && profitWrap && !profitWrap.contains(event.target as Node)) {
    profitCalendarOpen = false;
    renderProfit();
  }
  const parlayWrap = document.getElementById('parlay-date-wrap');
  if (parlayCalendarOpen && parlayWrap && !parlayWrap.contains(event.target as Node)) {
    parlayCalendarOpen = false;
    renderParlays();
  }
  const filterWrap = document.getElementById('filter-more-wrap');
  if (filterMoreOpen && filterWrap && !filterWrap.contains(event.target as Node)) {
    filterMoreOpen = false;
    renderFilters();
  }
});

document.addEventListener('pickledger:modechange', event => {
  const mode = (event as CustomEvent<{ mode?: PickMode }>).detail?.mode;
  if (mode === 'team' || mode === 'player') switchPickMode(mode);
});

document.addEventListener('DOMContentLoaded', async () => {
  installImageFallbacks();
  initModelBacktests();
  initTheme();
  initMobileMode();
  activePickMode = initPickMode();
  setDataPickMode(activePickMode);
  applyScrapedToggleUI(initHideScrapedPicks());
  applyTennisToggleUI(initHideTennisPicks());
  initSettingsUI();
  followCentralToday = true;
  selectedDate = centralDateKey();
  lastCentralDate = selectedDate;
  if (!calendarMonth) calendarMonth = selectedDate.slice(0, 7);
  const title = document.getElementById('home-title');
  if (title) title.textContent = dateLabel(selectedDate, true);
  void refreshSimulatorResearch();
  setCrossed(side => homeSides.against(fairSideClaim(side)) != null);
  initFairPrices(() => {
    if (!homeTabActive()) return;
    if (JSON.stringify(nightlyBacking(selectedDate)) === nightlyStanding) renderHomeFair();
    else renderHome();
  });
  void refreshFairPrices().then(render);
  await loadAllData({
    onLatest: () => {
      lastCentralDate = centralDateKey();
      updateSyncStatus();
      render();
    },
    onHistory: () => {
      filterLedgerCache = null;
      updateSyncStatus();
      render();
    },
  });
  lastCentralDate = centralDateKey();
  updateSyncStatus();
  render();
  window.setInterval(() => {
    if (latestPicksUpdatedAt) updateSyncStatus();
    if (homeTabActive()) {
      if (document.getElementById('home-reviewed-winners')?.innerHTML) renderHomeSportPrices();
      if (!document.getElementById('home-nfl-prices')?.hidden) renderHomeNflPrices();
      if (document.querySelector('#home-nhl-prices:not([hidden]), #home-nhl-ml-prices:not([hidden]), #home-nhl-totals-prices:not([hidden])')) renderHomeNhlPrices();
    }
  }, 60_000);
  window.setInterval(() => void refreshForCentralClock(), AUTO_REFRESH_MS);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') void refreshForCentralClock();
  });
});
