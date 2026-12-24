import cfbFitReview from '../data/backtests/cfb_retrain.json' with { type: 'json' };
import wnbaFitReview from '../data/backtests/wnba_retrain.json' with { type: 'json' };
import { fetchJsonWithTimeout } from './http';
import { isSimulatorProp, simulatorRecord, simulatorSport, type SimulatorLedger, type SimulatorPick } from './simulator-research';
import { accentColor, findTeam, gameTeams, headshotUrl, pickedTeam, teamInitials, type TeamInfo } from './teams';
import mlbFitReview from '../data/backtests/mlb_retrain.json' with { type: 'json' };
import nhlFitReview from '../data/backtests/nhl_retrain.json' with { type: 'json' };
import nflFitReview from '../data/backtests/nfl_retrain.json' with { type: 'json' };
import nbaFitReview from '../data/backtests/nba_margin.json' with { type: 'json' };
import { marketLabel, priceReview, reviewedMlbTotal, reviewedWinner, reviewedWnbaSpread, reviewStatus, type MarketReview } from './sport-prices';
import { initModelBacktests } from './backtests';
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
  return `<div class="home-player-model-stack">
    <div class="home-player-model-stack-title">${models.length} ACTIVE MODELS</div>
    <div class="home-player-model-list">${models.map(model => `<span title="${escapeHtml(model)}">${escapeHtml(consensusModelName(model))}</span>`).join('')}</div>
  </div>`;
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
  const decision = String(pick.decision || 'PASS').trim().toUpperCase();
  const kellyUnits = pick.kelly_units ?? pick.recommended_units;
  const kelly = kellyUnits ?? pick.kelly;
  const fullKelly = formatPlayerMeasure(pick.full_kelly, true);
  const quarterKelly = formatPlayerMeasure(pick.quarter_kelly, true);
  const kellyText = kellyUnits != null
    ? `${formatPlayerMeasure(kellyUnits)}u`
    : formatPlayerMeasure(kelly, true);
  const confidence = formatPlayerMeasure(pick.confidence, true);
  const { reason, factors } = pickExpandableDetails(pick);
  const modelPanel = activePickMode === 'player' ? consensusModelPanelHtml(pick) : '';
  const modelCount = consensusModelLabels(pick).length;
  const hasExtra = Boolean(reason || factors.length || modelPanel);
  if (!hasExtra && activePickMode !== 'player') return '';
  return `<div class="home-player-details">
    ${activePickMode === 'player' ? `<div class="home-player-metrics">
      <span class="home-player-decision decision-${escapeHtml(decision.toLowerCase())}">${escapeHtml(decision)}</span>
      ${pick.research === true ? '<span class="home-player-decision decision-pass">RESEARCH</span>' : ''}
      ${modelCount ? `<span><strong>Models</strong>${modelCount}</span>` : ''}
      ${quarterKelly ? `<span><strong>Quarter Kelly</strong>${escapeHtml(quarterKelly)}</span>` : ''}
      ${fullKelly ? `<span><strong>Full Kelly</strong>${escapeHtml(fullKelly)}</span>` : ''}
      ${!quarterKelly && !fullKelly && kellyText ? `<span><strong>Kelly</strong>${escapeHtml(kellyText)}</span>` : ''}
      ${confidence ? `<span><strong>Confidence</strong>${escapeHtml(confidence)}</span>` : ''}
    </div>` : ''}
    ${hasExtra ? `<div class="home-player-expand-control"><span data-player-expand-label>${expanded ? 'Hide research details' : 'Show research details'}</span><span class="home-player-expand-icon" aria-hidden="true">&#9662;</span></div>` : ''}
    ${hasExtra ? `<div class="home-player-extra">
      ${modelPanel}
      ${reason ? `<div class="home-player-reason"><strong>Reason</strong><span>${escapeHtml(reason)}</span></div>` : ''}
      ${factors.length ? `<div class="home-player-factors"><strong>Key factors</strong><div>${factors.map(factor => `<span>${escapeHtml(factor)}</span>`).join('')}</div></div>` : ''}
    </div>` : ''}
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

function activePlayerRankingEpochs(): Map<string, string> {
  const latest = new Map<string, { date: string; epoch: string; updatedAt: string }>();
  getAllPicks().forEach(pick => {
    const epoch = playerRankingEpoch(pick);
    if (!epoch) return;
    const date = pickDateKey(pick);
    const updatedAt = String(pick.ranking_updated_at || '').trim();
    const current = latest.get(pick.sport);
    if (!current || date > current.date || (date === current.date && updatedAt >= current.updatedAt)) {
      latest.set(pick.sport, { date, epoch, updatedAt });
    }
  });
  return new Map([...latest.entries()].map(([sport, value]) => [sport, value.epoch]));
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
  if (filter === 'STAKED') return 'BET+LEAN';
  return filter;
}

function dailyDecisionFilterEmptySub(viewLabel: string, fallback: string): string {
  if (dailyDecisionFilter === 'ALL') return fallback;
  return `No ${viewLabel} pick matches ${dailyDecisionFilterLabel(dailyDecisionFilter)}. Try All.`;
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

function rankingSourceNoun(plural = false): string {
  if (activePickMode === 'player') return plural ? 'models' : 'model';
  return plural ? 'sources' : 'source';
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
  if (bucketName === 'MLB Inning') {
    return `SINCE ${dateLabel(MLB_INNING_RANKING_START_DATE).toUpperCase()}`;
  }
  if (LEGACY_RECORD_SOURCES.has(bucketName)) {
    return 'ALL TIME | MLB TEAM CONSENSUS V1';
  }
  if (MLB_TEAM_CONSENSUS_SOURCES.has(bucketName) || WNBA_RESET_SOURCES.has(bucketName)) {
    return `SINCE ${dateLabel(TEAM_RANKING_START_DATE).toUpperCase()}`;
  }
  return 'ALL TIME';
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
  const record = `${stats.wins}-${stats.losses}${stats.pushes ? `-${stats.pushes}` : ''}`;
  return [
    record,
    stats.priced ? signedUnits(stats.net) : '',
    stats.winRate == null ? '' : `${(stats.winRate * 100).toFixed(1)}%`,
    stats.pending ? `${stats.pending} open` : '',
  ].filter(Boolean).join(' | ');
}

function sourceRecordLines(picks: Pick[], anchorDate = centralDateKey()): Array<{ label: string; text: string }> {
  const today = anchorDate || centralDateKey();
  const yesterday = shiftedDateKey(today, -1);
  const lastSevenStart = shiftedDateKey(today, -6);
  const forDate = (key: string): Pick[] => picks.filter(pick => pickDateKey(pick) === key);
  return [
    { label: 'TODAY', text: sourceRecordText(forDate(today)) },
    { label: 'YESTERDAY', text: sourceRecordText(forDate(yesterday)) },
    {
      label: 'LAST 7 DAYS',
      text: sourceRecordText(picks.filter(pick => {
        const key = pickDateKey(pick);
        return key >= lastSevenStart && key <= today;
      })),
    },
    { label: 'ALL TIME', text: sourceRecordText(picks) },
  ];
}

function resultBadge(result: PickResult): string {
  return `<span class="badge badge-${result}">${result === 'pending' ? 'OPEN' : result.toUpperCase()}</span>`;
}

function pickResultBadge(pick: Pick): string {
  if (isUnsupportedPendingPick(pick)) return '<span class="badge badge-pending">UNTRACKED</span>';
  if (pick.result === 'pending' && dailyDecision(pick) === 'PASS') return '<span class="badge badge-pending">PASS</span>';
  return resultBadge(pick.result);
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
  if (filter === 'NBA SUMMER') return 'SUMMER';
  return filter === 'FIFA WC' ? 'FIFA' : filter;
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

function matchesHomeDecision(pick: Pick): boolean {
  if (homeDecisionFilter === 'ALL') return isPostedDecision(pick);
  return dailyDecision(pick) === homeDecisionFilter;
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
    const decision = dailyDecision(pick);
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
  container.innerHTML = HOME_DECISION_FILTERS.map(filter => (
    `<button type="button" class="filter-btn ${homeDecisionFilter === filter ? 'active' : ''}" data-home-decision="${escapeHtml(filter)}" aria-pressed="${homeDecisionFilter === filter}" onclick="setHomeDecisionFilter('${filter}')">${filter}<span class="board-filter-count">${counts[filter]}</span></button>`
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
    const sport = entry[1][0]?.sport || 'OTHER';
    bySport.set(sport, [...(bySport.get(sport) || []), entry]);
  });
  return [...bySport.entries()]
    .sort((left, right) => compareGameStartAsc(left[1][0]?.[1] || [], right[1][0]?.[1] || []))
    .map(([sport, games]) => `
    <section class="home-feed-section">
      <div class="home-feed-section-head"><div><div class="home-feed-section-title">${escapeHtml(sport)}</div><div class="home-feed-section-meta">${countOf(games.reduce((sum, game) => sum + game[1].length, 0), itemLabel)} in ${countOf(games.length, 'matchups')}</div></div></div>
      <div class="home-feed-grid">${games.map(([, gamePicks]) => renderGameCard(gamePicks)).join('')}</div>
    </section>`).join('');
}

function countOf(count: number, word: string): string {
  if (count === 1) return `1 ${word.replace(/s$/, '')}`;
  return `${count} ${word}`;
}

function homeDecisionSectionMeta(decision: string, count: number, itemLabel: string): string {
  if (decision === 'PASS') return `${countOf(count, itemLabel)}, no money on these`;
  return countOf(count, itemLabel);
}

let passBoardOpen = true;

function renderDecisionBoardHtml(picks: Pick[], itemLabel: string): string {
  const tiers: Array<'BET' | 'LEAN' | 'PASS'> = homeDecisionFilter === 'ALL'
    ? (['BET', 'LEAN', 'PASS'] as const).filter(decision => picks.some(pick => dailyDecision(pick) === decision))
    : homeDecisionFilter === 'BET' || homeDecisionFilter === 'LEAN' || homeDecisionFilter === 'PASS'
      ? [homeDecisionFilter]
      : [];
  return tiers.map(decision => {
    const sectionPicks = picks.filter(pick => dailyDecision(pick) === decision);
    if (!sectionPicks.length) return '';
    // Keep research forecasts visible even on a mixed slate.
    if (decision === 'PASS' && tiers.length > 1) {
      const held = sectionPicks.filter(pick => originalCallDecision(pick)).length;
      return `<details class="home-decision-board home-decision-pass home-pass-fold" data-home-decision="PASS"${passBoardOpen ? ' open' : ''}>
      <summary class="home-decision-head">
        <div>
          <div class="home-decision-kicker">Forecast only, no stake</div>
          <div class="home-decision-title">${countOf(sectionPicks.length, 'model predictions')}</div>
          <div class="home-decision-meta">${held ? `${held} were bets at their source. ` : ''}Tap to ${passBoardOpen ? 'hide' : 'show'}</div>
        </div>
        <div class="home-decision-count">${sectionPicks.length}</div>
      </summary>
      ${renderSportFeedHtml(sectionPicks, itemLabel)}
    </details>`;
    }
    return `<section class="home-decision-board home-decision-${decision.toLowerCase()}" data-home-decision="${decision}">
      <div class="home-decision-head">
        <div>
          <div class="home-decision-kicker">${decision === 'BET' ? 'Staked pick' : decision === 'LEAN' ? 'Lean, no stake' : 'Forecast only, no stake'}</div>
          <div class="home-decision-title">${decision === 'BET' ? 'Bets' : decision === 'LEAN' ? 'Leans' : 'Model predictions'}</div>
          <div class="home-decision-meta">${escapeHtml(homeDecisionSectionMeta(decision, sectionPicks.length, itemLabel))}</div>
        </div>
        <div class="home-decision-count">${sectionPicks.length}</div>
      </div>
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
  const filterButton = (filter: string): string => (
    `<button type="button" class="filter-btn ${filterActive(filter) ? 'active' : ''}" data-filter="${escapeHtml(filter)}" aria-pressed="${filterActive(filter)}"${filter === 'CFB' ? ' title="College football"' : ''}>${escapeHtml(filterLabel(filter))}<span class="board-filter-count">${picks.filter(pick => pickDateKey(pick) === selectedDate && (filter === 'ALL' || pick.sport === filter || sourceName(pick) === filter)).length + simulator.filter(pick => pick.date === selectedDate && (filter === 'ALL' || filter === 'Simulator' || simulatorSport(pick) === filter)).length}</span></button>`
  );
  const extraSelected = extraFilters.some(filterActive);
  const primaryFilters = getHideTennisPicks()
    ? PRIMARY_FILTERS.filter(filter => filter !== 'TENNIS')
    : PRIMARY_FILTERS;
  container.innerHTML = `${primaryFilters.map(filterButton).join('')}
    <div class="filter-more-wrap" id="filter-more-wrap">
      <button type="button" class="filter-more-btn ${extraSelected ? 'has-selection' : ''}" id="filter-more-btn" aria-label="Show more sports and sources" aria-expanded="${filterMoreOpen}">Sources +</button>
      <div class="filter-dropdown ${filterMoreOpen ? 'open' : ''}" id="filter-dropdown">
        ${extraFilters.length ? extraFilters.map(filterButton).join('') : '<div class="filter-dropdown-empty">No other sources in this view</div>'}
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
    <div><div class="home-date-popover-label">Calendar View</div><div class="home-date-popover-month">${monthDate.toLocaleDateString('en-US', { month: 'long', year: 'numeric' })}</div></div>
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
  const dateMeta = selectedDate === centralDateKey()
    ? 'Today | CT'
    : `${filteredPicks().filter(pick => pickDateKey(pick) === selectedDate).length} picks`;
  return `<div class="home-date-wrap inline-date-wrap" id="${prefix}-date-wrap">
    <button
      id="${prefix}-date-trigger"
      class="home-date-trigger"
      type="button"
      onclick="${toggle}(event)"
      aria-haspopup="dialog"
      aria-expanded="${open}"
    >
      <span class="home-date-trigger-copy">
        <span class="home-date-trigger-label">${escapeHtml(label)}</span>
        <span class="home-date-trigger-value">${escapeHtml(dateLabel(selectedDate, true))}</span>
      </span>
      <span class="home-date-trigger-meta">${dateMeta}</span>
      <span class="home-date-trigger-caret">&#9662;</span>
    </button>
    <div id="${prefix}-date-popover" class="home-date-popover ${open ? 'open' : ''}" role="dialog" aria-label="Select board date">${open ? calendarHtml() : ''}</div>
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
  renderSimulatorResearch();
  renderHomeProfitDesk();
  renderHomeSportPrices();
  renderHomeNflPrices();
  renderHomeNhlPrices();
  const datedPicks = datedModePicks();
  renderDecisionFilters(datedPicks);
  const picks = boardPicks();
  const stats = statsFor(picks);
  const selectedAll = filteredPicks().filter(pick => pickDateKey(pick) === selectedDate);
  const decisionCounts = homeDecisionCounts(datedPicks);
  const groups = new Map<string, Pick[]>();
  picks.forEach(pick => groups.set(gameKey(pick), [...(groups.get(gameKey(pick)) || []), pick]));

  const title = document.getElementById('home-title');
  const eyebrow = document.getElementById('home-eyebrow');
  const sub = document.getElementById('home-sub');
  const triggerValue = document.getElementById('home-date-trigger-value');
  const triggerMeta = document.getElementById('home-date-trigger-meta');
  const itemLabel = activePickMode === 'player' ? 'props' : 'picks';
  const itemTitle = activePickMode === 'player' ? 'Props' : 'Picks';
  if (eyebrow) eyebrow.textContent = activePickMode === 'player' ? 'Player props' : 'Team picks';
  if (title) title.textContent = activePickMode === 'player'
    ? `${dateLabel(selectedDate, true)} Player Props`
    : `${dateLabel(selectedDate, true)} Picks`;
  const researchCount = filteredResearchPicks().filter(pick => pickDateKey(pick) === selectedDate).length;
  if (sub) {
    const decisionSummary = `${decisionCounts.BET} BET · ${decisionCounts.LEAN} LEAN · ${decisionCounts.PASS} PASS`;
    sub.textContent = `${selectedAll.length} ${activePickMode === 'player' ? 'props' : 'picks'} from ${new Set(selectedAll.map(sourceName)).size} sources · ${decisionSummary}`;
  }
  if (triggerValue) triggerValue.textContent = dateLabel(selectedDate, true);
  if (triggerMeta) triggerMeta.textContent = selectedDate === centralDateKey() ? 'Today | CT' : `${selectedAll.length} picks`;
  document.querySelectorAll<HTMLElement>('[data-home-mode]').forEach(button => {
    button.classList.toggle('active', button.dataset.homeMode === homeMode);
    button.setAttribute('aria-pressed', String(button.dataset.homeMode === homeMode));
  });

  const summary = document.getElementById('home-summary-grid');
  if (summary) summary.innerHTML = [
    [stats.total, homeMode === 'pending' ? `Open ${itemTitle.toLowerCase()}` : itemTitle],
    [groups.size, 'Matchups'],
    [new Set(picks.map(sourceName)).size, 'Sources'],
    [trackedUnits(stats), 'Net units'],
  ].map(([value, label]) => `<div class="home-summary-card"><div class="home-summary-value">${escapeHtml(value)}</div><div class="home-summary-label">${label}</div></div>`).join('');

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
    const modeLabel = homeMode === 'pending' ? 'open' : homeMode === 'settled' ? 'finished' : 'available';
    const explanation = researchCount
      ? `${researchCount} published forecasts are available in Research below. These sources have not qualified for the tracked picks board.`
      : selectedAll.length && homeMode === 'pending'
        ? 'The tracked picks for this date have finished. Open Results to see how they did.'
        : homeDecisionFilter !== 'ALL' && datedPicks.length
          ? `No ${homeDecisionFilter} ${itemLabel} in this view. Choose ALL, BET, LEAN, or PASS above.`
          : 'No tracked picks match this selection. Check source status for missing updates, or choose another sport or date.';
    feed.innerHTML = `<div class="pick-feed-empty"><div class="home-empty-kicker">${homeMode === 'pending' ? `Open ${itemLabel}` : homeMode === 'settled' ? 'Results' : `All ${itemLabel}`} for ${escapeHtml(dateLabel(selectedDate))}</div><div class="home-empty-title">No ${modeLabel} ${itemLabel} in this view</div><div class="home-empty-sub">${escapeHtml(explanation)}</div><div class="board-empty-actions">${selectedAll.length && homeMode === 'pending' ? '<button type="button" onclick="setHomeResultMode(\'settled\')">View results</button>' : ''}${homeDecisionFilter !== 'ALL' ? '<button type="button" onclick="setHomeDecisionFilter(\'ALL\')">Show all decisions</button>' : ''}${activeFilters.size ? '<button type="button" onclick="clearBoardFilters()">Clear filters</button>' : ''}${researchCount ? '<a href="#research-board">View research</a>' : ''}</div></div>`;
    return;
  }
  feed.innerHTML = renderDecisionBoardHtml(picks, itemLabel);
  feed.querySelector<HTMLDetailsElement>('.home-pass-fold')?.addEventListener('toggle', event => {
    const fold = event.currentTarget as HTMLDetailsElement;
    passBoardOpen = fold.open;
    const meta = fold.querySelector('.home-decision-meta');
    if (meta) meta.textContent = meta.textContent?.replace(/tap to (show|hide)$/, `tap to ${fold.open ? 'hide' : 'show'}`) ?? '';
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
  const stateLabels = { ready: 'Published', empty: 'No picks', stale: 'Stale', error: 'Refresh failed', missing: 'Awaiting update' };
  const hidden = activePickMode === 'team' && getHideScrapedPicks();
  container.innerHTML = `${hidden ? '<div class="board-feed-notice"><span>External feed picks are hidden by your saved filter.</span><button type="button" onclick="toggleScrapedPicks()">Show feeds</button></div>' : ''}
    <details class="source-health" ${sourceStatusOpen ? 'open' : ''}>
      <summary><span><strong>Source status</strong><span class="source-health-summary">${published.length} publishing · ${issues.length ? `${issues.length} need attention` : 'no reported feed issues'}</span></span><span class="source-health-indicator ${issues.length ? 'needs-attention' : ''}">${issues.length ? 'Check updates' : 'Details'} <span aria-hidden="true">↗</span></span></summary>
      <p class="source-health-intro">Last published updates for ${escapeHtml(dateLabel(selectedDate, true))}. ${activePickMode === 'player' ? 'A completed refresh may publish no props when none meet the quality rules.' : 'A research forecast is visible below even when a source has not qualified for tracked betting.'}</p>
      <div class="source-health-grid">${statuses.map(source => `<article class="source-health-card state-${source.state}"><div class="source-health-card-top"><strong>${escapeHtml(source.label)}</strong><span>${stateLabels[source.state]}</span></div><p>${escapeHtml(source.detail)}</p><div class="source-health-meta">${escapeHtml(source.sport)} · ${source.pickCount} tracked · ${source.researchCount} research${source.updatedAt ? ` · Updated ${escapeHtml(updatedAgoLabel(source.updatedAt))}` : ''}${source.date && source.date !== selectedDate ? ` · Slate ${escapeHtml(source.date)}` : ''}</div></article>`).join('') || '<p class="source-health-intro">No source update is available for this selection yet.</p>'}</div>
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

function renderHomeSportPrices(): void {
  const section = document.getElementById('home-sport-prices');
  const winners = document.getElementById('home-reviewed-winners');
  if (!section || !winners) return;
  section.hidden = homeMode === 'settled';
  if (section.hidden) return;
  const audit = document.getElementById('home-price-audit');
  if (audit && !audit.dataset.bound) {
    audit.dataset.bound = 'true';
    audit.addEventListener('toggle', renderPriceReview, { once: true });
  }
  const now = Date.now();
  const cards = activePickMode === 'team' ? getTeamPicks().filter(p => p.date === selectedDate && isOpenPick(p))
    .map(p => reviewedWinner(p, now) ?? reviewedMlbTotal(p, now) ?? reviewedWnbaSpread(p, now)).filter(card => card != null).sort((a, b) => b.ev - a.ev) : [];
  winners.innerHTML = cards.length ? `
    <div class="sim-strip-head">
      <div><div class="sim-strip-kicker">Checked against the price before tip-off, no stake</div>
        <h2>Pregame prices worth tracking</h2></div>
      <div class="sim-strip-record"><strong>${escapeHtml(dateLabel(selectedDate))}</strong><span>CFB · MLB · WNBA</span></div>
    </div>
    <div class="sim-strip-grid">${cards.map(({ pick, history, odds, probability, required, quote, limit, ev }) => {
      const day = centralDateKey(new Date(quote));
      const book = String(pick.market_odds_provider || pick.price_source || 'Odds').replace(/^espn_scoreboard:/, '');
      return `<article class="sim-card">
        <div class="sim-card-top"><span class="sim-card-grade">${escapeHtml(pick.sport)} · ${pick.market === 'spread' ? 'Spread' : pick.market === 'totals' ? 'Game total · 50/50 blend' : 'Projected winner'}</span>
          <span class="sim-card-status">${ev < .001 ? '&lt;0.1%' : formatEvValue(ev)} est. EV</span></div>
        <div class="sim-card-pick">${teamLogoHtml(pickedTeam(pick), pick.team, 'md')}
          <div class="sim-card-title">${escapeHtml(pickSelectionText(pick))} · ${formatAmericanOddsValue(odds)}</div>
        </div>
        <div class="sim-card-meta">${escapeHtml(pick.matchup || '')} · ${formatStart(pick.start_time)}</div>
        <div class="sim-card-price">Win <strong>${(100 * probability).toFixed(2)}%</strong> · Break-even ${(100 * required).toFixed(2)}%</div>
        <div class="sim-card-price">Price needed <strong>${formatAmericanOddsValue(limit)}</strong> or better</div>
        <div class="sim-card-meta">${escapeHtml(book)} as of ${day === selectedDate ? '' : escapeHtml(dateLabel(day)) + ' · '}${formatStart(quote)}</div>
        <div class="sim-card-meta">Historical screen · ${history.wins}–${history.losses} · ${signedUnits(history.net)} at 1u each</div>
      </article>`;
    }).join('')}</div>
    <div class="sim-strip-more">Both the first and latest price qualified. MLB totals require 5% estimated EV at -125 or better. Win rates exclude pushes. These estimates are unproven.</div>` : '';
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

  const cards = sides.flatMap(pick => {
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
    const provider = book && book !== 'unknown' ? book : pick.odds_source === 'nflverse_posted_lines' ? 'nflverse' : 'Odds';
    const quoteDate = centralDateKey(new Date(quote));
    const stamp = (quoteDate === selectedDate ? '' : dateLabel(quoteDate) + ' · ') + formatStart(quote);
    return [{ pick, odds, probability, required, provider, stamp, gap: 100 * (probability - required) }];
  }).sort((a, b) => b.gap - a.gap);
  section.innerHTML = `
    <div class="sim-strip-head">
      <div>
        <div class="sim-strip-kicker">NFL model, before kickoff, no stake</div>
        <h2 id="home-nfl-title">NFL picks above break-even</h2>
      </div>
      <div class="sim-strip-record"><strong>${cards.length} of ${sides.length} forecasts</strong>
        <span>Spreads &amp; moneylines · ${escapeHtml(dateLabel(selectedDate))}</span></div>
    </div>
    ${cards.length ? `<div class="sim-strip-grid">${cards.map(({ pick, odds, probability, required, provider, stamp, gap }) => {
      const team = pickedTeam(pick);
      return `<article class="sim-card">
        <div class="sim-card-top">
          <span class="sim-card-grade">${pick.source === 'NFL ML' ? 'Moneyline' : 'Spread'} · LEAN</span>
          <span class="sim-card-status tone-win">${gap < 0.01 ? '&lt;0.01' : '+' + gap.toFixed(2)} pp</span>
        </div>
        <div class="sim-card-pick">${teamLogoHtml(team, team?.name || pick.pick, 'md')}
          <div class="sim-card-title">${escapeHtml(pickSelectionText(pick))} · ${formatAmericanOddsValue(odds)}</div>
        </div>
        <div class="sim-card-meta">${escapeHtml(pick.matchup || '')} · ${formatStart(pick.start_time)}</div>
        <div class="sim-card-price">Model <strong>${(100 * probability).toFixed(2)}%</strong> · Break-even ${(100 * required).toFixed(2)}%</div>
        <div class="sim-card-meta">${escapeHtml(provider)} as of ${escapeHtml(stamp)}</div>
      </article>`;
    }).join('')}</div>
    <div class="sim-strip-more">Ranked by percentage points above break-even. The retrained sides gained at archived pregame prices and lost at historical closing prices. Both are tracking only.</div>`
      : '<div class="sim-card-meta">No upcoming NFL sides beat a verified price. All forecasts remain on the board.</div>'}`;
}

function nhlQuoteStamp(pick: Pick, now: number): string | null {
  const quote = String(pick.market_retrieved_at || '');
  const age = now - Date.parse(quote);
  if (!Number.isFinite(age) || age < -300_000 || age > 86_400_000 ||
      quote !== pick.market_odds_captured_at || Date.parse(quote) >= Date.parse(pick.start_time || '')) return null;
  const quoteDate = centralDateKey(new Date(quote));
  return (quoteDate === selectedDate ? '' : dateLabel(quoteDate) + ' · ') + formatStart(quote);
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
  const teams = upcoming.filter(p => p.source === 'NHL Team Total');
  section.hidden = !games.length && !teams.length;
  if (section.hidden) {
    section.innerHTML = '';
    return;
  }
  const cards = games.flatMap(pick => {
    const offer = nhlTotalOffer(pick);
    const stamp = nhlQuoteStamp(pick, now);
    return offer?.shortlisted && stamp ? [{ pick, stamp, ...offer }] : [];
  }).sort((a, b) => b.ev - a.ev);
  section.innerHTML = `
    <div class="sim-strip-head">
      <div>
        <div class="sim-strip-kicker">NHL, checked against the price, no stake</div>
        <h2 id="home-nhl-totals-title">NHL totals above break-even</h2>
      </div>
      <div class="sim-strip-record"><strong>${cards.length} of ${games.length} games</strong>
        <span>Game totals · ${escapeHtml(dateLabel(selectedDate))}</span></div>
    </div>
    ${cards.length ? `<div class="sim-strip-grid">${cards.map(({ pick, stamp, ev, probability, required, push, limit }) => `
      <article class="sim-card">
        <div class="sim-card-top"><span class="sim-card-grade">Game total</span>
          <span class="sim-card-status">${formatEvValue(ev)} est. EV</span></div>
        <div class="sim-card-title">${pick.direction === 'over' ? 'Over' : 'Under'} ${pick.line} · ${formatOdds(pick)}</div>
        <div class="sim-card-meta">${escapeHtml(pick.matchup || '')} · ${formatStart(pick.start_time)}</div>
        <div class="sim-card-price">Win${push ? ' excluding pushes' : ''} <strong>${(100 * probability).toFixed(2)}%</strong> · Break-even ${(100 * required).toFixed(2)}%</div>
        <div class="sim-card-price">Price needed <strong>${formatAmericanOddsValue(limit)}</strong> or better</div>
        <div class="sim-card-meta">DraftKings as of ${escapeHtml(stamp)}</div>
      </article>`).join('')}</div>`
      : '<div class="sim-card-meta">No upcoming game total clears the price filter.</div>'}
    <div class="sim-strip-more">At least 5% estimated EV at -125 or better. The historical edge is uncertain.
      ${teams.length ? `Team totals · ${teams.length} tracking only. This filter lost money on team totals in the historical test.` : ''}
      All predictions stay on the board.</div>`;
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
  const cards = picks.map(pick => nhlPriceCard(pick, now))
    .filter(card => card != null).sort((a, b) => b.ev - a.ev);
  section.innerHTML = `
    <div class="sim-strip-head">
      <div>
        <div class="sim-strip-kicker">NHL, checked against the price, no stake</div>
        <h2 id="${id}-title">${moneyline ? 'NHL moneylines' : 'Puck lines'} above break-even</h2>
      </div>
      <div class="sim-strip-record"><strong>${cards.length} of ${picks.length} games</strong>
        <span>${moneyline ? 'Projected winners' : 'Both sides checked'} · ${escapeHtml(dateLabel(selectedDate))}</span></div>
    </div>
    ${cards.length ? `<div class="sim-strip-grid">${cards.map(({pick, team, label, limit, odds, probability, required, stamp, opposite, ev}) => `
      <article class="sim-card">
        <div class="sim-card-top"><span class="sim-card-grade">${moneyline ? 'Projected winner' : opposite ? 'Opposite the forecast' : 'Matches forecast'}</span>
          <span class="sim-card-status">${ev < 0.001 ? '&lt;0.1%' : formatEvValue(ev)} est. EV</span></div>
        <div class="sim-card-pick">${teamLogoHtml(findTeam('NHL', team), team, 'md')}
          <div class="sim-card-title">${escapeHtml(team)} ${label} · ${formatAmericanOddsValue(odds)}</div>
        </div>
        <div class="sim-card-meta">${escapeHtml(pick.matchup || '')} · ${formatStart(pick.start_time)}</div>
        <div class="sim-card-price">${moneyline ? 'Win' : 'Cover'} <strong>${(100 * probability).toFixed(2)}%</strong> · Break-even ${(100 * required).toFixed(2)}%</div>
        ${limit == null ? '' : `<div class="sim-card-price">Price needed <strong>${formatAmericanOddsValue(limit)}</strong> or better</div>`}
        <div class="sim-card-meta">${pick.odds_source === 'draftkings' ? 'DraftKings' : 'Odds'} as of ${escapeHtml(stamp)}</div>
      </article>`).join('')}</div>
    <div class="sim-strip-more">${moneyline
      ? 'Only the predicted winner qualifies. The price limit uses the displayed forecast. The historical sample is small.'
      : 'The board predicts the likelier cover. A higher payout can favor the other side. These price estimates are unproven.'}</div>`
      : '<div class="sim-card-meta">No verified price clears break-even. Every forecast stays on the board.</div>'}`;
}

let simulatorLedger: SimulatorLedger | null = null;
let simulatorFetchFailed = false;

async function refreshSimulatorResearch(): Promise<void> {
  const data = await fetchJsonWithTimeout<SimulatorLedger>('./data/simulator_research/ledger.json', 'no-cache');
  simulatorFetchFailed = !Array.isArray(data?.picks);
  if (!simulatorFetchFailed) simulatorLedger = data;
  renderSimulatorResearch();
  renderFilters();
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
    ? { label: 'Awaiting final', tone: 'live' }
    : { label: 'Pregame', tone: 'open' };
}

function renderSimulatorResearch(): void {
  const section = document.getElementById('simulator-research');
  if (!section) return;
  const filtered = simulatorModePicks().filter(pick =>
    !activeFilters.size || activeFilters.has('Simulator') || activeFilters.has(simulatorSport(pick)));
  section.hidden = Boolean(activeFilters.size && !activeFilters.has('Simulator') && !filtered.length);
  if (section.hidden) return;
  // The selected date's card, or the most recent card before it so the
  // strip never sits empty while Simulator has yet to post today.
  const cardDate = filtered.some(pick => pick.date === selectedDate)
    ? selectedDate
    : filtered.map(pick => pick.date).filter(date => date <= selectedDate).sort().at(-1) || '';
  const dated = filtered.filter(pick => pick.date === cardDate)
    .sort((left, right) => left.tip.localeCompare(right.tip) || left.title.localeCompare(right.title));
  const records = [
    ['Published pregame by Simulator', filtered.filter(pick => pick.source_origin === 'pregame')],
    ['Also captured pregame by PickLedger', filtered.filter(pick => pick.ingestion === 'pregame')],
    ['Retrospective source history', filtered.filter(pick => pick.source_origin === 'retrospective')],
  ] as const;
  const heading = activePickMode === 'player' ? 'Simulator props of the day' : 'Simulator bets of the day';
  const message = simulatorFetchFailed ? 'Couldn’t refresh Simulator picks.' : '';
  const empty = !simulatorLedger && !simulatorFetchFailed ? 'Loading Simulator picks…' : 'No Simulator picks yet.';
  const dateNote = !cardDate ? ''
    : cardDate === selectedDate ? dateLabel(cardDate)
      : `Latest card · ${dateLabel(cardDate)}`;
  section.innerHTML = `<div class="sim-strip-head">
      <div><div class="sim-strip-kicker">Simulator${dateNote ? `, ${escapeHtml(dateNote)}` : ''}</div><h2>${heading}</h2></div>
      ${simulatorLedger ? `<div class="sim-strip-record"><span>Record</span><strong>${escapeHtml(simulatorRecord(filtered))}</strong></div>` : ''}
    </div>
    ${message ? `<p class="research-board-note">${message}</p>` : ''}
    <div class="sim-strip-grid">${dated.length ? dated.map(pick => {
      const status = simulatorStatus(pick);
      const odds = pick.odds > 0 ? `+${pick.odds}` : String(pick.odds);
      const origin = pick.source_origin === 'retrospective' ? 'Retrospective source history'
        : pick.ingestion === 'pregame' ? 'Captured pregame by PickLedger' : 'Imported after game start';
      return `<article class="sim-card tone-${status.tone}">
        <div class="sim-card-top"><span class="sim-card-grade">${escapeHtml(simulatorSport(pick))} · ${escapeHtml(simulatorGradeLabel(pick.grade))}</span><span class="sim-card-status tone-${status.tone}">${escapeHtml(status.label)}</span></div>
        <div class="sim-card-pick">${simulatorPickVisual(pick)}<div><div class="sim-card-title">${escapeHtml(pick.title)}</div><div class="sim-card-price"><strong>${escapeHtml(odds)}</strong> at ${escapeHtml(pick.book)}</div></div></div>
        <div class="sim-card-meta">${escapeHtml(pick.matchup)} · ${escapeHtml(formatStart(pick.tip))}</div>
        <details class="research-reason"><summary>Why</summary><p>${escapeHtml(pick.projectionLabel)} · ${(pick.modelProbability * 100).toFixed(1)}% model chance</p>${pick.evidence ? `<p>${escapeHtml(pick.evidence)}</p>` : ''}<p>${origin} · Posted ${escapeHtml(formatStart(pick.posted_at))}</p></details>
      </article>`;
    }).join('') : `<p class="research-empty">${empty}</p>`}</div>
    ${simulatorLedger ? `<details class="research-reason sim-strip-more"><summary>How these are graded</summary><p>Each pick counts as 1 unit at the posted price. PickLedger only tracks them, it doesn't bet them.</p><div class="source-record-list research-period-records">${records.map(([label, picks]) =>
      `<div class="source-record-item"><div class="source-record-label">${label}</div><div class="source-record-value">${simulatorRecord(picks)}</div></div>`).join('')}</div></details>` : ''}`;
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
    : history.some(isOpenPick) ? 'Awaiting results' : 'No settled tips';
  const decisionLabel = researchDecisionFilter === 'STAKED' ? 'Record' : `${researchDecisionFilter} record`;
  const records = sourceRecordLines(history, selectedDate || centralDateKey());
  const groups = new Map<string, Pick[]>();
  picks.forEach(pick => groups.set(gameKey(pick), [...(groups.get(gameKey(pick)) || []), pick]));
  container.innerHTML = `<div class="research-board-head"><div><div class="home-eyebrow">Other sites</div><h2>Tips from outside sites</h2></div><span class="research-count">${picks.length} today · ${escapeHtml(record)} all-time</span></div>
    <p class="research-board-note">Picks from Scores24, Forebet and other tip sites. We track how they do, but they never go into Best Bets or profit. The record covers every graded tip, not just today.</p>
    <div class="research-filter-row" role="group" aria-label="Research decision filter">
      ${RESEARCH_DECISION_FILTERS.map(filter => (
        `<button type="button" class="rank-filter-btn ${researchDecisionFilter === filter ? 'active' : ''}" data-research-decision="${escapeHtml(filter)}" aria-pressed="${researchDecisionFilter === filter}"><span class="rank-filter-label">${escapeHtml(filter === 'STAKED' ? 'BET+LEAN' : filter)}</span><span class="rank-filter-count">${decisionCounts[filter]}</span></button>`
      )).join('')}
    </div>
    <div class="research-stats" aria-label="Research overall stats">
      <span><strong>${escapeHtml(decisionLabel)}</strong></span>
      <span>${stats.wins}–${stats.losses}${stats.pushes ? `–${stats.pushes}` : ''} settled</span>
      <span>${picks.filter(isOpenPick).length} open today</span>
      <span>${stats.priced ? trackedUnits(stats) : 'No prices, so no profit shown'}</span>
    </div>
    <div class="source-record-list research-period-records">${records.map(item => `<div class="source-record-item"><div class="source-record-label">${item.label}</div><div class="source-record-value">${escapeHtml(item.text)}</div></div>`).join('')}</div>
    <div class="research-grid">${[...groups.values()].sort(compareGameStartAsc).map(gamePicks => `<article class="research-game"><div class="research-game-head"><span class="home-sport-pill">${escapeHtml(gamePicks[0].sport)}</span>${homeScoreChipHtml(homeScores.get(gameKey(gamePicks[0])), gamePicks[0].start_time, gameName(gamePicks[0]))}</div><h3>${escapeHtml(gameName(gamePicks[0]))}</h3>${gamePicks.map(pick => {
      const decision = dailyDecision(pick);
      const resultLabel = pick.result === 'pending' ? (decision === 'PASS' ? 'Pass' : 'Open') : pick.result;
      return `<div class="research-forecast decision-${escapeHtml(decision.toLowerCase())} result-${escapeHtml(pick.result)}"><div class="research-forecast-source">${escapeHtml(sourceName(pick))}<span>${escapeHtml(decision)}</span></div><div class="research-forecast-pick">${escapeHtml(pickSelectionText(pick))}</div><div class="research-forecast-meta">${escapeHtml([formatOdds(pick), pick.price_verified === true && decision !== 'PASS' ? `${pick.units}u` : '', resultLabel].filter(Boolean).join(' | '))}</div>${pick.reason || pick.rationale ? `<details class="research-reason"><summary>Why</summary><p>${escapeHtml(pick.reason || pick.rationale)}</p></details>` : ''}</div>`;
    }).join('')}</article>`).join('') || `<div class="research-empty">${getHideScrapedPicks() ? 'Feeds are hidden. Use Show feeds above to include external forecasts.' : researchDecisionFilter !== 'STAKED' || pool.length ? `No ${escapeHtml(decisionLabel)} research forecasts for this selection.` : 'No research forecasts published for this selection. Source status above shows whether feeds are awaiting an update or have no picks.'}</div>`}</div>`;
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
  total: { key: 'total', label: 'Game Total', order: 3, exclusive: true },
  team_total: { key: 'team_total', label: 'Team Total', order: 4, exclusive: true },
  f5_side: { key: 'f5_side', label: 'First 5 Side', order: 5, exclusive: true },
  f5_total: { key: 'f5_total', label: 'First 5 Total', order: 6, exclusive: true },
  inning: { key: 'inning', label: 'Innings', order: 7, exclusive: false },
  prop: { key: 'prop', label: 'Props & Specials', order: 8, exclusive: false },
  other: { key: 'other', label: 'Other Markets', order: 9, exclusive: false },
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
  const text = String(pick.pick || '').trim();
  const stripped = text.replace(/\s*\([^()]*(?:\bvs\.?\b|@)[^()]*\)\s*$/i, '').trim() || text;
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

function playerStatLabel(pick: Pick): string {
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
    if (sources > 1) return { tone: 'consensus', badge: `${sources} AGREE` };
    // One source quoting the same side at several lines is a ladder, not a
    // consensus — say so rather than implying corroboration.
    return { tone: 'solo', badge: picks.length > 1 ? `${picks.length} LINES` : '1 SOURCE' };
  }
  // Two no-run-inning bets are two bets, never two "sides", so non-exclusive
  // lanes are settled before any talk of splits.
  if (!exclusive) return { tone: 'stack', badge: `${sides.length} SELECTIONS` };
  // A model that grades both sides of a market (mlb_new publishes an
  // evaluation for each moneyline) is showing its board, not disagreeing with
  // anyone — a split needs two sources actually taking opposite sides.
  if (sources < 2) return { tone: 'solo', badge: `1 SOURCE | ${sides.length} SIDES` };
  const counts = sides.map(side => distinctSources(side.picks)).sort((left, right) => right - left);
  return { tone: 'split', badge: `SPLIT ${counts.join('–')}` };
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
      : splitGroups ? `${splitGroups} SPLIT` : `${groups.length} ${activePickMode === 'player' ? 'PLAYERS' : 'LINES'}`;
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
  return `<div class="home-lane-side">
    ${showHead ? `<div class="home-lane-side-head"><span class="home-lane-side-label">${escapeHtml(side.label)}</span><span class="home-lane-side-count">${side.picks.length}</span></div>` : ''}
    <div class="home-lane-side-rows">${side.picks.map(renderPickRow).join('')}</div>
  </div>`;
}

function marketGroupHtml(group: MarketGroup, showHead: boolean): string {
  // Exactly two rival sides face each other across a divider; anything else
  // flows into as many equal columns as the lane width allows.
  const versus = group.showSides && group.exclusive && group.sides.length === 2;
  const sides = group.sides.map(side => marketSideHtml(side, group.showSides));
  const columns = versus
    ? [sides[0], '<div class="home-lane-vs" aria-hidden="true"><span>VS</span></div>', sides[1]]
    : sides;
  return `<div class="home-lane-group">
    ${showHead ? `<div class="home-lane-group-head"><span class="home-lane-group-title">${escapeHtml(group.label)}</span><span class="home-lane-badge tone-${group.tone} is-small">${escapeHtml(group.badge)}</span></div>` : ''}
    <div class="home-lane-sides count-${group.showSides ? Math.min(group.sides.length, 3) : 1}${versus ? ' is-versus' : ''}">${columns.join('')}</div>
  </div>`;
}

function marketLaneHtml(lane: MarketLane): string {
  const showGroupHeads = lane.groups.length > 1;
  // A one-pick lane says everything in its badge already; repeating
  // "1 pick | 1 source" underneath is the clutter this view exists to remove.
  const meta = lane.pickCount === 1 ? '' : [
    `${lane.pickCount} picks`,
    `${lane.sourceCount} ${lane.sourceCount === 1 ? 'source' : 'sources'}`,
    lane.mix,
  ].filter(Boolean).join(' | ');
  return `<section class="home-market-lane tone-${lane.tone}${lane.wide ? ' is-wide' : ''}">
    <div class="home-lane-head">
      <div class="home-lane-heading">
        <span class="home-lane-title">${escapeHtml(lane.label)}</span>
        ${meta ? `<span class="home-lane-meta">${escapeHtml(meta)}</span>` : ''}
      </div>
      <span class="home-lane-badge tone-${lane.tone}">${escapeHtml(lane.badge)}</span>
    </div>
    ${lane.groups.map(group => marketGroupHtml(group, showGroupHeads)).join('')}
  </section>`;
}

function laneConsensusPill(lanes: MarketLane[]): string {
  const splits = lanes.filter(lane => lane.tone === 'split').length;
  const agrees = lanes.filter(lane => lane.tone === 'consensus').length;
  if (!splits && !agrees) return '';
  const label = [agrees ? `${agrees} AGREE` : '', splits ? `${splits} SPLIT` : ''].filter(Boolean).join(' | ');
  return `<span class="home-consensus-pill tone-${splits ? 'split' : 'consensus'}">${escapeHtml(label)}</span>`;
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
  if (player) {
    const team = findTeam(sport, pick.team);
    const url = HEADSHOT_SPORTS.has(sport) ? headshotUrl(sport, pick.player_id ?? pick.market_athlete_id) : null;
    return `<div class="pick-who">${playerFaceHtml(url, player)}<span class="pick-who-name">${escapeHtml(player)}</span>${team ? `<span class="pick-who-sub">${teamLogoHtml(team, team.abbr, 'xs')}${escapeHtml(team.abbr)}</span>` : ''}</div>`;
  }
  const team = pickedTeam(pick);
  if (!team) return '';
  return `<div class="pick-who">${teamLogoHtml(team, team.name, 'sm')}<span class="pick-who-name">${escapeHtml(team.name)}</span></div>`;
}

function simulatorGradeLabel(grade: unknown): string {
  const raw = String(grade || '').trim();
  const labels: Record<string, string> = { EDGE: 'Strong edge', THIN: 'Small edge', VALUE: 'Value' };
  return labels[raw.toUpperCase()] || raw;
}

// When a row is posted as PASS or at 0u, the call its model or feed
// actually made, so a held BET no longer reads like nothing happened.
function heldCallHtml(pick: Pick): string {
  const posted = dailyDecision(pick);
  const units = Number(pick.units) || 0;
  if ((posted === 'BET' || posted === 'LEAN') && units > 0) return '';
  const call = originalCallDecision(pick);
  if (!call) return '';
  const why = String(pick.staking_policy || '') === 'awaiting_approved_holdout'
    ? 'No money on it until this model has a track record'
    : pick.scraped === true || pick.scraped_tip_demoted === true
      ? 'Outside tip, tracked for its record only'
      : 'No money on it under the betting rules';
  const label = posted === call ? `${call}, no stake` : `Source said ${call}`;
  return `<div class="held-call"><span class="held-call-badge tone-${call.toLowerCase()}">${label}</span><span class="held-call-why">${escapeHtml(why)}</span></div>`;
}

function gameMatchupHtml(pick: Pick): string {
  const game = gameTeams(pick);
  if (!game || (!game.away && !game.home)) return '';
  const side = (team: TeamInfo | null, label: string, tag: string): string => `<div class="game-side${tag === 'HOME' ? ' is-home' : ''}">
      ${teamLogoHtml(team, label, 'lg')}
      <div class="game-side-copy"><div class="game-side-tag">${tag}</div><div class="game-side-abbr">${escapeHtml(team?.abbr || teamInitials(label))}</div><div class="game-side-name">${escapeHtml(team?.name || label)}</div></div>
    </div>`;
  return `<div class="game-matchup">${side(game.away, game.awayLabel, 'AWAY')}<span class="game-at" aria-hidden="true">@</span>${side(game.home, game.homeLabel, 'HOME')}</div>`;
}

function gamePaletteStyle(pick: Pick): string {
  const game = gameTeams(pick);
  if (!game || (!game.away && !game.home)) return '';
  return ` style="--away:${accentColor(game.away)};--home:${accentColor(game.home)}"`;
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
  const start = picks.map(pick => pick.start_time).filter(Boolean).sort()[0];
  const scoreInfo = homeScores.get(gameKey(picks[0]));
  const scoreChip = homeScoreChipHtml(scoreInfo, start, gameName(picks[0]));
  // Final on the scoreboard but not yet graded here: say so instead of OPEN.
  const grading = pending && scoreInfo?.tone === 'final';
  const itemLabel = activePickMode === 'player' ? 'props' : 'picks';
  const matchup = gameMatchupHtml(picks[0]);
  return `<article class="home-game-card status-${statusClass(picks)}${matchup ? ' has-teams' : ''}"${gamePaletteStyle(picks[0])}>
    <div class="home-game-top">
      <div class="home-game-kicker"><span class="home-sport-pill">${escapeHtml(picks[0]?.sport)}</span><span class="home-status-pill ${statusClass(picks)}">${pending ? grading ? 'FINAL · GRADING' : 'OPEN' : `${stats.wins}-${stats.losses}${stats.pushes ? `-${stats.pushes}` : ''}`}</span>${laneConsensusPill(lanes)}</div>
      <div class="home-game-right-stack">${scoreChip}${pending ? '' : `<div class="home-game-pl ${trackedUnitsClass(stats)}">${trackedUnits(stats)}</div>`}</div>
    </div>
    <div>${matchup || `<div class="home-game-title">${escapeHtml(gameName(picks[0]))}</div>`}<div class="home-game-meta">${picks.length} ${picks.length === 1 ? itemLabel.replace(/s$/, '') : itemLabel} · ${new Set(picks.map(sourceName)).size} ${new Set(picks.map(sourceName)).size === 1 ? 'source' : 'sources'} · ${escapeHtml(formatStart(start))}</div></div>
    <div class="home-game-picks home-market-lanes">${lanes.length ? lanes.map(marketLaneHtml).join('') : sortedPicks.map(renderPickRow).join('')}</div>
  </article>`;
}

// Quarter-Kelly is a display-only stake suggestion on a 100u bankroll; the
// tracked flat records elsewhere stay on their own units.
function quarterKellyLabel(pick: Pick): string {
  if (pick.result !== 'pending') return '';
  const decision = String(pick.decision || '').trim().toUpperCase();
  if (decision !== 'BET' && decision !== 'LEAN') return '';
  const recommended = Number(pick.recommended_units ?? (pick.quarter_kelly != null ? Number(pick.quarter_kelly) * 100 : NaN));
  if (!Number.isFinite(recommended) || recommended <= 0) return '';
  return `suggested ${Number(recommended.toFixed(1))}u`;
}

function renderPickRow(pick: Pick): string {
  const decision = String(pick.decision || '').trim().toUpperCase();
  const isPlayer = activePickMode === 'player';
  const probability = pickProbability(pick);
  const forecast = isPlayer || probability == null ? '' :
    `${formatProbabilityValue(probability)} ${pick.market === 'spread' ? 'to cover' : 'forecast'}`;
  const details = pickExpandableDetails(pick);
  const hasResearch = Boolean(details.reason || details.factors.length);
  const expanded = hasResearch && expandedResearchPickKeys.has(pick.id);
  const researchAttrs = hasResearch
    ? ` data-research-pick-card="${escapeHtml(pick.id)}" role="button" tabindex="0" aria-expanded="${expanded}"`
    : '';
  const pickTextAttrs = isPlayer
    ? ''
    : hasResearch
      ? ' data-home-pick-text'
      : ' data-home-pick-text role="button" tabindex="0" aria-expanded="false"';
  return `<div class="home-feed-row result-${pick.result}${isPlayer ? ' player-row' : ''}${hasResearch ? ' is-expandable' : ''}${expanded ? ' expanded' : ''}"${researchAttrs}>
    ${isPlayer ? '' : `<span class="home-feed-row-sport">${escapeHtml(pick.sport)}</span>`}
    <div class="home-feed-row-body">${pickWhoHtml(pick)}<div class="home-feed-row-source">${escapeHtml(sourceName(pick))}</div><div class="home-feed-row-pick"${pickTextAttrs} title="${escapeHtml(pick.pick)}">${escapeHtml(pickSelectionText(pick))}</div><div class="home-feed-row-meta">${escapeHtml([forecast, formatOdds(pick), decision === 'PASS' || !(Number(pick.units) > 0) ? '' : `${pick.units}u`, quarterKellyLabel(pick), formatStart(pick.start_time)].filter(Boolean).join(' · '))}</div>${heldCallHtml(pick)}${researchDetailsHtml(pick, expanded)}</div>
    <div class="home-feed-row-pl ${pick.pl > 0 ? 'positive' : pick.pl < 0 ? 'negative' : 'neutral'}">${isUnsupportedPendingPick(pick) || (pick.result !== 'pending' && pick.price_verified !== true) ? 'No price' : pick.result === 'pending' ? decision === 'PASS' || !(Number(pick.units) > 0) ? 'No stake' : `${pick.units}u` : signedUnits(pick.pl)}</div>
    <div class="home-feed-row-control">${pickResultBadge(pick)}</div>
  </div>`;
}

function bindHomePickTextExpansion(container: HTMLElement): void {
  container.querySelectorAll<HTMLElement>('[data-home-pick-text]').forEach(pickText => {
    const toggle = (): void => {
      const row = pickText.closest<HTMLElement>('.home-feed-row');
      if (!row) return;
      const expanded = row.classList.toggle('pick-text-expanded');
      pickText.setAttribute('aria-expanded', String(expanded));
    };
    pickText.addEventListener('click', event => {
      event.stopPropagation();
      toggle();
    });
    pickText.addEventListener('keydown', event => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault();
      event.stopPropagation();
      toggle();
    });
  });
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
      if (label) label.textContent = expanded ? 'Hide research details' : 'Show research details';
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
  bindHomePickTextExpansion(container);
  bindResearchDetailCards(container);
}

function updateOverallStats(): void {
  const stats = statsFor(rankingScopedPicks(rankingViewPicks(getAllPicks())));
  const values: Record<string, string | number> = {
    'stat-picks': stats.total,
    'stat-wins': stats.wins,
    'stat-losses': stats.losses,
    'stat-pushes': stats.pushes,
    'stat-pending': stats.pending,
    'stat-acc': stats.winRate == null ? '—' : `${(stats.winRate * 100).toFixed(1)}%`,
    'stat-units': trackedUnits(stats),
    'stat-roi': stats.roi == null ? '—' : `${(stats.roi * 100).toFixed(1)}%`,
  };
  Object.entries(values).forEach(([id, value]) => {
    const element = document.getElementById(id);
    if (element) element.textContent = String(value);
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

  const sub = document.getElementById('rank-filter-sub');
  if (sub) {
    sub.textContent = `Pick a sport, then one or more ${rankingSourceNoun(true)}. Overall Stats and the boards below all follow sport, source, and BET / LEAN / PASS.`;
  }

  container.innerHTML = `<div class="rank-filter-row">
      <div class="rank-filter-row-label">Record</div>
      <div class="rank-filter-pills">
        <button type="button" class="rank-filter-btn ${rankingCallsView ? 'active' : ''}" data-rank-view="calls" aria-pressed="${rankingCallsView}" title="Every pick a source said to bet, counted as 1 unit each"><span class="rank-filter-label">Every pick</span></button>
        <button type="button" class="rank-filter-btn ${rankingCallsView ? '' : 'active'}" data-rank-view="posted" aria-pressed="${!rankingCallsView}" title="Only what PickLedger actually put money on"><span class="rank-filter-label">Our bets</span></button>
      </div>
    </div>
    <div class="rank-filter-row">
      <div class="rank-filter-row-label">Decision</div>
      <div class="rank-filter-pills">
        ${RANKING_DECISION_FILTERS.map(filter => rankingFilterButton(
          'decision',
          filter,
          filter === 'STAKED' ? 'BET+LEAN' : filter,
          decisionCounts[filter],
          rankingDecisionFilter === filter,
        )).join('')}
      </div>
    </div>
    <div class="rank-filter-row">
      <div class="rank-filter-row-label">Sport</div>
      <div class="rank-filter-pills">
        ${rankingFilterButton('sport', 'ALL', 'All Sports', null, rankingSportFilters.size === 0)}
        ${sportNames.map(sport => rankingFilterButton('sport', sport, filterLabel(sport), sports.get(sport) ?? 0, rankingSportFilters.has(sport))).join('')}
      </div>
    </div>
    <div class="rank-filter-row">
      <div class="rank-filter-row-label">${isPlayer ? 'Model' : 'Source'}</div>
      <div class="rank-filter-pills">
        ${rankingFilterButton('source', 'ALL', isPlayer ? 'All Models' : 'All Sources', null, rankingSourceFilters.size === 0)}
        ${sourceNames.length
          ? sourceNames.map(source => rankingFilterButton('source', source, source, sources.get(source) ?? 0, rankingSourceFilters.has(source))).join('')
          : `<span class="rank-filter-empty">No ${rankingSourceNoun(true)} in this scope yet</span>`}
      </div>
    </div>`;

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
  const decisionLabel = rankingCallsView
    ? `Every ${rankingDecisionFilter === 'STAKED' ? 'bet or lean' : rankingDecisionFilter.toLowerCase()} a source called, 1 unit each`
    : rankingDecisionFilter === 'STAKED' ? 'What we posted' : rankingDecisionFilter;
  const tags = [
    decisionLabel,
    ...[...rankingSportFilters].sort().map(filterLabel),
    ...[...rankingSourceFilters].sort(),
  ];
  const scopeText = tags.join(' · ');
  summary.innerHTML = `<span class="rank-scope-eyebrow">Showing</span>
    <span class="rank-scope-value">${escapeHtml(scopeText)}</span>
    <span class="rank-scope-meta">${scopedPool.length} ranked pick${scopedPool.length === 1 ? '' : 's'} · ${scopedSources.size} ${rankingSourceNoun(scopedSources.size !== 1)}</span>`;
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
  const rankingSubtitle = document.getElementById('source-rankings-subtitle');
  const dowSubtitle = document.getElementById('dow-subtitle');
  if (rankingTitle) rankingTitle.textContent = activePickMode === 'player' ? 'Model Rankings' : 'Source Rankings';
  if (rankingSubtitle) {
    rankingSubtitle.textContent = activePickMode === 'player'
      ? 'See how each active player-prop model performed on the latest decided slate.'
      : 'See how every source has performed across the picks and results collected here. Select a source for today, yesterday, last 7 days, and all-time records.';
  }
  if (dowSubtitle) {
    dowSubtitle.textContent = activePickMode === 'player'
      ? 'Player-prop model win rates by weekday. A cell stays gray under 30 priced results. Green needs those 30, a positive priced ROI, and a 55%+ win rate.'
      : 'Source win rates by weekday. A cell stays gray under 30 priced results. Green needs those 30, a positive priced ROI, and a 55%+ win rate.';
  }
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
    leaderboard.innerHTML = ranked.length ? ranked.map((item, index) => {
      const expanded = expandedSourceKeys.has(item.source);
      const records = sourceRecordLines(picksForRankingBucket(scopedPicks, item.source), centralDateKey());
      // A card with nothing decided reads as broken unless it says why, so
      // name the state instead of showing a bare 0-0 line.
      const openPicks = item.picks.filter(isOpenPick).length;
      const decidedLabel = item.stats.total
        ? 'DECIDED PICKS'
        : `AWAITING FIRST RESULT${openPicks ? ` · ${openPicks} OPEN` : ''}`;
      const crowned = item.stats.priced >= 30 && index < 3;
      return `<article class="source-card ${crowned ? `rank-${index + 1}` : ''} ${expanded ? 'expanded' : ''}" data-source-card="${escapeHtml(item.source)}" role="button" tabindex="0" aria-expanded="${expanded}">
        <div class="card-rank">${index + 1}</div><div class="card-name">${escapeHtml(item.source)}</div>
        <div class="score-bar-wrap"><div class="score-label"><span>ACCURACY</span><span class="score-val">${item.stats.winRate == null ? '—' : `${(item.stats.winRate * 100).toFixed(1)}%`} (${item.stats.wins}-${item.stats.losses})</span></div><div class="bar-bg"><div class="bar-fill bar-acc" style="width:${(item.stats.winRate || 0) * 100}%"></div></div></div>
        <div class="score-bar-wrap"><div class="score-label"><span>ROI</span><span class="score-val">${item.stats.priced ? `${item.stats.roi == null ? '—' : `${(item.stats.roi * 100).toFixed(1)}%`} (${signedUnits(item.stats.net)})` : '— (no priced picks)'}</span></div><div class="bar-bg"><div class="bar-fill bar-roi" style="width:${Math.max(0, Math.min(100, 50 + (item.stats.roi || 0) * 100))}%"></div></div></div>
        <div class="algo-score"><div class="algo-score-val">${item.stats.total}</div><div class="algo-score-info">${decidedLabel}<br>${escapeHtml(rankingBucketScopeLabel(item.source))}</div></div>
        <div class="source-expand-control"><span data-source-expand-label>${expanded ? 'Hide period records' : 'View period records'}</span><span class="source-expand-icon" aria-hidden="true">&#9662;</span></div>
        <div class="source-deep-dive">
          <div class="trend-deep-title">PERIOD RECORDS</div>
          <div class="source-record-list">${records.map(record => `<div class="source-record-item"><div class="source-record-label">${record.label}</div><div class="source-record-value">${record.text}</div></div>`).join('')}</div>
        </div>
      </article>`;
    }).join('') : `<div class="empty-state">${scoped ? 'No ranked picks match this filter yet. Try PASS above to see forecasts that did not qualify for a stake.' : 'Source records will appear here as games finish and scores come in.'}</div>`;
    bindSourceCards(leaderboard);
  }

  const bySport = groupPicksBy(rankingPicks, pick => pick.sport);
  const sportBoard = document.getElementById('sport-board');
  if (sportBoard) sportBoard.innerHTML = bySport.size ? [...bySport.entries()]
    .sort((left, right) => right[1].length - left[1].length || left[0].localeCompare(right[0]))
    .map(([sport, picks]) => {
      const stats = statsFor(picks);
      const profitLine = stats.priced
        ? `ROI ${stats.roi == null ? '—' : `${(stats.roi * 100).toFixed(1)}%`} • ${stats.priced} priced pick${stats.priced === 1 ? '' : 's'}`
        : 'No profit shown yet: none of these had a real sportsbook price';
      return `<div class="sport-card"><div class="sport-name">${escapeHtml(sport)}</div><div class="sport-meta">${stats.wins}-${stats.losses}${stats.pushes ? `-${stats.pushes}` : ''} record<br>${stats.total} decided picks</div><div class="sport-units ${trackedUnitsClass(stats)}">${trackedUnits(stats)}</div><div class="sport-meta">${profitLine}</div></div>`;
    }).join('') : `<div class="empty-state" style="grid-column:1/-1">${scoped ? 'No decided picks match this filter yet' : 'No decided picks yet'}</div>`;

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
      const label = card.querySelector<HTMLElement>('[data-source-expand-label]');
      if (label) label.textContent = expanded ? 'Hide period records' : 'View period records';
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
    container.innerHTML = `<div class="empty-state">${scoped ? 'No decided picks match this filter yet' : 'No decided picks yet'}</div>`;
    return;
  }

  container.innerHTML = `<table class="dow-table">
    <thead><tr><th>${activePickMode === 'player' ? 'Model' : 'Source'}</th>${dayLabels.map(day => `<th>${day}</th>`).join('')}</tr></thead>
    <tbody>${sources.map(source => `<tr><td class="dow-model-name">${escapeHtml(source)}</td>${dayOrder.map(day => {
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
      const text = rate == null ? '—' : `${rate.toFixed(0)}% (${stats.wins}-${stats.losses})`;
      return `<td class="${tone}" title="${stats.priced} priced, ${decided} decided">${text}</td>`;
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
  const subjects = activePickMode === 'player' ? 'player, prop, matchup, or source' : 'team, matchup, or source';
  const scope = `${dateLabel(selectedDate, true)} open ${itemLabel} (Central time)`;
  if (!query) {
    meta.textContent = `${pending.length} ${scope.toLowerCase()}`;
    results.innerHTML = `<div class="empty-state">Search for a ${subjects} in the selected date’s open ${itemLabel}</div>`;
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
  meta.textContent = `${picks.length} open ${picks.length === 1 ? itemLabel.slice(0, -1) : itemLabel} for "${input.value.trim()}" | ${scope}`;
  results.innerHTML = picks.length ? picks.map(pick => {
    const details = pickExpandableDetails(pick);
    const hasResearch = Boolean(details.reason || details.factors.length);
    const expanded = hasResearch && expandedResearchPickKeys.has(pick.id);
    return `<article class="search-card ${hasResearch ? 'is-expandable' : ''} ${expanded ? 'expanded' : ''}" ${hasResearch ? `data-research-pick-card="${escapeHtml(pick.id)}" role="button" tabindex="0" aria-expanded="${expanded}"` : ''}>
      <div class="search-card-top">${pickResultBadge(pick)}<span class="badge badge-source">${escapeHtml(sourceName(pick))}</span><div class="search-card-pick">${escapeHtml(pick.pick)}</div><div class="search-card-odds">${escapeHtml(formatOdds(pick))}</div></div>
      <div class="search-card-row"><div class="search-card-field"><span class="search-card-field-label">GAME</span><span class="search-card-field-val">${escapeHtml(gameName(pick))}</span></div><div class="search-card-field"><span class="search-card-field-label">DATE</span><span class="search-card-field-val">${escapeHtml(pick.date)}</span></div><div class="search-card-field"><span class="search-card-field-label">P/L</span><span class="search-card-field-val">${signedUnits(pick.pl)}</span></div></div>
      ${researchDetailsHtml(pick, expanded)}
    </article>`;
  }).join('') : `<div class="empty-state">No open ${itemLabel} match that search for the selected date</div>`;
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

function stakingPolicyNote(pick: Pick): string {
  const policy = String(pick.staking_policy || '').trim();
  if (policy === 'awaiting_approved_holdout') return 'awaiting holdout';
  return '';
}

function isPostedDecision(pick: Pick): boolean {
  const decision = dailyDecision(pick);
  return decision === 'BET' || decision === 'LEAN' || decision === 'PASS';
}

// Every Best Bets card carries its graded result so the record can be
// checked card by card.
function pickResultLabel(pick: Pick): string {
  if (pick.result === 'win') return 'WIN';
  if (pick.result === 'loss') return 'LOSS';
  if (pick.result === 'push') return 'PUSH';
  return isUnsupportedPendingPick(pick) ? 'UNGRADED' : 'OPEN';
}

function pickResultChip(pick: Pick): string {
  return `<span class="daily-bet-result result-${escapeHtml(pick.result)}">${pickResultLabel(pick)}</span>`;
}

function settledResultText(pick: Pick): string {
  return pick.result === 'pending' ? '' : pickResultLabel(pick);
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
  const probability = pickProbability(pick);
  const edge = pickEdgePercent(pick);
  const decision = dailyDecision(pick);
  const pricey = group.picks.some(item => item.odds != null && item.odds <= -300);
  const metric = probability != null
    ? `${(probability * 100).toFixed(1)}%`
    : edge != null ? `${edge >= 0 ? '+' : ''}${edge.toFixed(1)}%` : formatOdds(pick) || 'TRACK';
  const metricLabel = probability != null ? 'MODEL CHANCE' : edge != null ? 'EDGE OVER BOOK' : 'BOOK PRICE';
  const sources = [...new Set(group.picks.map(sourceName))];
  const details = pickExpandableDetails(pick);
  const hasResearch = Boolean(details.reason || details.factors.length);
  const expanded = hasResearch && expandedResearchPickKeys.has(pick.id);
  return `<article class="daily-bet-card decision-${decision.toLowerCase()} ${pricey ? 'is-pricey' : ''} ${hasResearch ? 'is-expandable' : ''} ${expanded ? 'expanded' : ''}" ${hasResearch ? `data-research-pick-card="${escapeHtml(pick.id)}" role="button" tabindex="0" aria-expanded="${expanded}"` : ''}>
    <div class="daily-bet-top"><div><div class="daily-bet-source">${sources.length} ${sources.length === 1 ? 'SOURCE' : 'SOURCES'} | ${escapeHtml(pick.sport)} ${pickResultChip(pick)}</div><div class="daily-bet-pick">${escapeHtml(pick.pick)}</div></div><div class="daily-bet-score"><strong>${escapeHtml(metric)}</strong><span>${metricLabel}</span></div></div>
    <div class="daily-bet-game">${escapeHtml(gameName(pick))} | ${escapeHtml(formatStart(pick.start_time))}</div>
    <div class="daily-bet-tags">${group.tags.map(tag => `<span class="${tag === 'PRICEY FAVORITE' ? 'pricey' : 'daily-qualifier-tag'}">${escapeHtml(tag)}</span>`).join('')}${pricey && !group.tags.includes('PRICEY FAVORITE') ? '<span class="pricey">PRICEY FAVORITE</span>' : ''}</div>
    <div class="daily-pick-source-list">${group.picks.map(sourcePick => {
      const sourceProbability = pickProbability(sourcePick);
      const sourceEdge = pickEdgePercent(sourcePick);
      const sourceMeta = [
        dailyDecision(sourcePick),
        formatOdds(sourcePick),
        sourceProbability == null ? '' : `${(sourceProbability * 100).toFixed(1)}%`,
        sourceEdge == null ? '' : `${sourceEdge >= 0 ? '+' : ''}${sourceEdge.toFixed(1)}% edge`,
        stakingPolicyNote(sourcePick),
        settledResultText(sourcePick),
      ].filter(Boolean).join(' | ');
      return `<div class="daily-pick-source-row"><strong>${escapeHtml(sourceName(sourcePick))}</strong><span>${escapeHtml(sourceMeta)}</span></div>`;
    }).join('')}</div>
    ${researchDetailsHtml(pick, expanded)}
  </article>`;
}

function dailySection(title: string, subtitle: string, body: string, meta = ''): string {
  return `<section class="daily-zone"><div class="daily-section-head"><div><div class="daily-section-title">${escapeHtml(title)}</div><div class="daily-section-sub">${escapeHtml(subtitle)}</div></div>${meta ? `<div class="daily-section-meta">${escapeHtml(meta)}</div>` : ''}</div>${body}</section>`;
}

function dailyPickGrid(
  groups: DailyPickGroup[],
  emptyTitle = 'Nothing qualifies yet',
  emptySub = 'This view fills in when today’s picks meet its rules.',
): string {
  if (!groups.length) {
    return `<div class="daily-empty"><div class="daily-empty-title">${escapeHtml(emptyTitle)}</div><div class="daily-empty-sub">${escapeHtml(emptySub)}</div></div>`;
  }
  return `<div class="daily-bet-grid">${groups.map(dailyPickGroupCard).join('')}</div>`;
}

function dailyHotModelCard(form: DailySourceForm): string {
  const recentDecided = form.recentStats.wins + form.recentStats.losses;
  const lastDecided = form.lastStats.wins + form.lastStats.losses;
  const todays = form.todayCalls.slice(0, 3);
  return `<article class="daily-model-card">
    <div class="daily-model-head"><div><div class="daily-model-kicker">HOT SOURCE</div><div class="daily-model-name">${escapeHtml(form.source)}</div></div><div class="daily-model-rate">${form.recentStats.winRate == null ? '—' : `${(form.recentStats.winRate * 100).toFixed(0)}%`}</div></div>
    <div class="daily-model-records"><span>Last ${form.recentDates.length} slates: ${form.recentStats.wins}-${form.recentStats.losses}${form.recentStats.pushes ? `-${form.recentStats.pushes}` : ''}</span><span>Last slate: ${lastDecided ? `${form.lastStats.wins}-${form.lastStats.losses}${form.lastStats.pushes ? `-${form.lastStats.pushes}` : ''}` : 'No decisions'}</span></div>
    <div class="daily-model-picks">${todays.length ? todays.map(pick => `<div><strong>${escapeHtml(pick.pick)}</strong><span>${escapeHtml([dailyDecision(pick), formatOdds(pick), pickProbability(pick) == null ? '' : `${(pickProbability(pick)! * 100).toFixed(1)}%`, settledResultText(pick)].filter(Boolean).join(' | '))}</span></div>`).join('') : '<div><strong>No open call right now</strong><span>Recent form is hot, but every call for this slate is finished or the model is sitting out.</span></div>'}</div>
    <div class="daily-model-foot">${recentDecided} recent decisions${form.recentStats.priced ? ` | ${signedUnits(form.recentStats.net)}` : ''}</div>
  </article>`;
}

function weekdayRecordText(form: WeekdaySourceForm): string {
  return `${form.stats.wins}-${form.stats.losses}${form.stats.pushes ? `-${form.stats.pushes}` : ''}`;
}

function dailyDayFormCard(form: WeekdaySourceForm, dayName: string): string {
  const rate = form.stats.winRate == null ? null : form.stats.winRate * 100;
  const tone = rate == null ? 'unproven' : rate >= 55 ? 'hot' : rate >= 50 ? 'steady' : 'cold';
  const dayUpper = dayName.toUpperCase();
  const kicker = rate == null
    ? `NO ${dayUpper} DECISIONS YET`
    : tone === 'hot' ? `HOT ON ${dayUpper}S` : tone === 'steady' ? `STEADY ON ${dayUpper}S` : `COLD ON ${dayUpper}S`;
  const todays = form.todayCalls.slice(0, 3);
  const foot = tone === 'cold' && form.todayCalls.length
    ? `Careful: this source loses more than it wins on ${dayName}s.`
    : `${form.decided} decided ${dayName} pick${form.decided === 1 ? '' : 's'} before this slate`;
  return `<article class="daily-model-card daily-dayform-card is-${tone}">
    <div class="daily-model-head"><div><div class="daily-model-kicker">${escapeHtml(kicker)}</div><div class="daily-model-name">${escapeHtml(form.source)}</div></div><div class="daily-model-rate">${rate == null ? '—' : `${rate.toFixed(0)}%`}</div></div>
    <div class="daily-model-records"><span>${escapeHtml(dayName)}s: ${escapeHtml(weekdayRecordText(form))}</span><span>${form.stats.priced ? `${escapeHtml(dayName)} net: ${escapeHtml(signedUnits(form.stats.net))}` : 'No priced results'}</span></div>
    <div class="daily-model-picks">${todays.length ? todays.map(pick => `<div><strong>${escapeHtml(pick.pick)}</strong><span>${escapeHtml([dailyDecision(pick), formatOdds(pick), pickProbability(pick) == null ? '' : `${(pickProbability(pick)! * 100).toFixed(1)}%`, settledResultText(pick)].filter(Boolean).join(' | '))}</span></div>`).join('') : `<div><strong>No open call right now</strong><span>${tone === 'cold' ? 'Sitting out may be for the best on this day.' : 'Every call for this slate is finished, or the source is sitting out.'}</span></div>`}</div>
    <div class="daily-model-foot">${escapeHtml(foot)}</div>
  </article>`;
}

function dailyDayFormBody(date: string, dayForms: WeekdaySourceForm[], formsBySource: Map<string, DailySourceForm>): string {
  const dayName = weekdayLabel(date);
  const qualified = dayForms.filter(form => form.decided >= 3);
  if (!qualified.length) {
    return `<div class="daily-empty"><div class="daily-empty-title">Not enough ${escapeHtml(dayName)} history yet</div><div class="daily-empty-sub">A source needs at least three decided picks on past ${escapeHtml(dayName)}s before it can be ranked here.</div></div>`;
  }
  const actionable = qualified.filter(form => form.todayCalls.length).sort(compareWeekdaySourceForms);
  const benched = qualified.filter(form => !form.todayCalls.length);
  const unproven = dayForms.filter(form => form.decided < 3 && form.todayCalls.length);
  const spotlightForm = [...actionable].sort((a, b) => b.score - a.score).find(form => (form.stats.winRate || 0) >= 0.5) || null;
  let spotlightHtml: string;
  if (spotlightForm) {
    const pick = [...spotlightForm.todayCalls].sort((a, b) => dailyPickScore(b, formsBySource) - dailyPickScore(a, formsBySource))[0];
    const rate = (spotlightForm.stats.winRate || 0) * 100;
    const meta = [dailyDecision(pick), formatOdds(pick), pickProbability(pick) == null ? '' : `${(pickProbability(pick)! * 100).toFixed(1)}%`, settledResultText(pick)].filter(Boolean).join(' | ');
    spotlightHtml = `<article class="daily-dayform-spotlight">
      <div class="daily-dayform-spotlight-kicker">BEST BET FOR ${escapeHtml(dayName.toUpperCase())}</div>
      <div class="daily-dayform-spotlight-pick">${escapeHtml(pick.pick)}</div>
      <div class="daily-dayform-spotlight-game">${escapeHtml(gameName(pick))} | ${escapeHtml(formatStart(pick.start_time))}</div>
      <div class="daily-dayform-spotlight-meta"><span>${escapeHtml(spotlightForm.source)} is ${escapeHtml(weekdayRecordText(spotlightForm))} (${rate.toFixed(0)}%) on ${escapeHtml(dayName)}s</span><span>${escapeHtml(meta)}</span></div>
    </article>`;
  } else if (actionable.length) {
    spotlightHtml = `<div class="daily-dayform-warning"><strong>${escapeHtml(dayName)}s have been rough.</strong> No source with a winning ${escapeHtml(dayName)} record has a published call today, so there is no ${escapeHtml(dayName)} best bet. Treat this slate with extra caution.</div>`;
  } else {
    spotlightHtml = `<div class="daily-dayform-warning"><strong>No ranked source has a call today.</strong> Every source with enough ${escapeHtml(dayName)} history is sitting this slate out.</div>`;
  }
  const unprovenHtml = unproven.length
    ? `<div class="daily-dayform-unproven">Not enough ${escapeHtml(dayName)} history to rank: ${unproven.map(form => `${escapeHtml(form.source)} (${form.decided} decided)`).join(', ')}. Their calls still appear in Top Picks.</div>`
    : '';
  return `${spotlightHtml}<div class="daily-model-grid">${[...actionable, ...benched].map(form => dailyDayFormCard(form, dayName)).join('')}</div>${unprovenHtml}`;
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
    return `take ${direction[1].toLowerCase() === 'over' ? 'Under' : 'Over'}${line != null ? ` ${line}` : ''}`;
  }
  const team = String(pick.team || '').trim();
  if (team && pick.home_team && pick.away_team) {
    const opponent = team === pick.home_team ? pick.away_team : team === pick.away_team ? pick.home_team : '';
    if (opponent) {
      return /\bml\b|moneyline|to win/i.test(text) ? `take ${opponent} ML` : `take ${opponent} (other side)`;
    }
  }
  return 'take the other side';
}

function fadeRetroText(form: WeekdaySourceForm, dayName: string): string {
  // Fading inverts the record: their losses are the fader's wins.
  return `fading ${form.source} on ${dayName}s would be ${form.stats.losses}-${form.stats.wins}`;
}

function dailyFadeCard(candidate: FadeCandidate, dayName: string): string {
  const pick = candidate.pick;
  const fadeResult = pick.result === 'pending' ? '' : `Fade ${pickResultLabel(invertFadePick(pick))}`;
  const meta = [dailyDecision(pick), formatOdds(pick), pickProbability(pick) == null ? '' : `${(pickProbability(pick)! * 100).toFixed(1)}%`, fadeResult].filter(Boolean).join(' | ');
  const sourcesHtml = candidate.coldForms.map(form => `<div><strong>${escapeHtml(form.source)}</strong><span>${escapeHtml(`${dayName}s: ${weekdayRecordText(form)} | ${fadeRetroText(form, dayName)}`)}</span></div>`).join('');
  return `<article class="daily-model-card daily-fade-card">
    <div class="daily-model-head"><div><div class="daily-model-kicker">FADE SIGNAL${candidate.coldForms.length > 1 ? ` × ${candidate.coldForms.length} COLD SOURCES` : ''}</div><div class="daily-model-name">${escapeHtml(pick.pick)}</div></div><div class="daily-model-rate daily-fade-rate">FADE</div></div>
    <div class="daily-model-records"><span>${escapeHtml(gameName(pick))}</span><span>${escapeHtml(formatStart(pick.start_time))}</span></div>
    <div class="daily-model-picks">${sourcesHtml}</div>
    <div class="daily-model-foot">Cold call | ${escapeHtml(meta)} | Fade = ${escapeHtml(fadeOppositeText(pick))}</div>
  </article>`;
}

function dailyFadeBody(date: string, board: FadeBoard): string {
  const dayName = weekdayLabel(date);
  const suppressedNote = board.suppressed
    ? `<div class="daily-dayform-unproven">${board.suppressed} cold-source pick${board.suppressed === 1 ? '' : 's'} hidden: an in-form source is on the same selection, so the signal is mixed and there is no clean fade.</div>`
    : '';
  if (!board.coldSources.length) {
    return `<div class="daily-empty"><div class="daily-empty-title">No qualifying cold source today</div><div class="daily-empty-sub">A source only enters the fade pool when it is under ${(FADE_DAY_MAX_RATE * 100).toFixed(0)}% on past ${escapeHtml(dayName)}s (${FADE_DAY_MIN_DECIDED}+ decided) AND losing over the last ${FADE_RECENT_DAYS} days.</div></div>`;
  }
  if (!board.candidates.length) {
    return `${suppressedNote || ''}<div class="daily-empty"><div class="daily-empty-title">No clean fade on this slate</div><div class="daily-empty-sub">Cold sources are publishing, but every one of their picks is either shared by an in-form source or already started.</div></div>`;
  }
  return `<div class="daily-dayform-warning daily-fade-intro"><strong>Fading is betting the other side.</strong> These picks come only from sources that are bad on ${escapeHtml(dayName)}s and bad recently, with no in-form source agreeing. A losing signal can be as useful as a winning one.</div>
    <div class="daily-model-grid">${board.candidates.map(candidate => dailyFadeCard(candidate, dayName)).join('')}</div>${suppressedNote}`;
}

function dailyConsensusCards(picks: Pick[], emptySub = 'Two independent sources must make the same market selection.'): string {
  const games = new Map<string, Pick[]>();
  picks.forEach(pick => games.set(gameKey(pick), [...(games.get(gameKey(pick)) || []), pick]));
  const matching = [...games.values()].flatMap(gamePicks => trendSignalGroups(gamePicks)
    .filter(signal => signal.matching)
    .map(signal => ({ signal, game: gamePicks[0] })))
    .sort(compareDailyConsensusSignal);
  if (!matching.length) return `<div class="daily-empty"><div class="daily-empty-title">No true consensus yet</div><div class="daily-empty-sub">${escapeHtml(emptySub)}</div></div>`;
  return `<div class="daily-consensus-grid">${matching.map(({ signal, game }) => {
    const details = pickExpandableDetails(game);
    const hasResearch = Boolean(details.reason || details.factors.length);
    const expanded = hasResearch && expandedResearchPickKeys.has(game.id);
    return `<article class="daily-consensus-card ${hasResearch ? 'is-expandable' : ''} ${expanded ? 'expanded' : ''}" ${hasResearch ? `data-research-pick-card="${escapeHtml(game.id)}" role="button" tabindex="0" aria-expanded="${expanded}"` : ''}><div class="daily-consensus-count">${new Set(signal.picks.map(sourceName)).size} SOURCES ${pickResultChip(signal.picks[0])}</div><div class="daily-consensus-pick">${escapeHtml(signal.label)}</div><div class="daily-consensus-game">${escapeHtml(gameName(game))}</div><div class="trend-source-row">${[...new Set(signal.picks.map(sourceName))].map(source => `<span class="trend-source-pill">${escapeHtml(source)}</span>`).join('')}</div>${researchDetailsHtml(game, expanded)}</article>`;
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

function parlayRecordText(record: { wins?: number; losses?: number; pushes?: number } | null | undefined): string {
  if (!record || typeof record !== 'object') return '0-0';
  const wins = Number((record as { wins?: number }).wins || 0);
  const losses = Number((record as { losses?: number }).losses || 0);
  const pushes = Number((record as { pushes?: number }).pushes || 0);
  return `${wins}-${losses}${pushes ? `-${pushes}` : ''}`;
}

function parlayResultBadge(result: PickResult): string {
  return `<span class="daily-slate-result ${escapeHtml(result)}">${result === 'pending' ? 'OPEN' : result.toUpperCase()}</span>`;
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

function parlayUniqueLegCount(cards: ParlayCard[]): number {
  return new Set(cards.flatMap(card => card.legs.map(leg => leg.legId))).size;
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
  const sourceMeta = [
    leg.source,
    leg.decision,
    formatAmericanOddsValue(leg.oddsAmerican),
    formatProbabilityValue(leg.estimatedProbability),
  ].filter(Boolean).join(' | ');
  const gameLine = [
    leg.game || leg.player || leg.market || 'Market',
    leg.startTime ? formatStart(leg.startTime) : '',
  ].filter(Boolean).join(' | ');
  return `<div class="parlay-leg result-${escapeHtml(leg.result)}">
    <div class="parlay-leg-main">${escapeHtml(leg.pick)}</div>
    <div class="parlay-leg-meta">${escapeHtml(sourceMeta)}</div>
    <div class="parlay-leg-sub">${escapeHtml(gameLine)}</div>
    ${parlayResultBadge(leg.result)}
  </div>`;
}

function parlayCardHtml(card: ParlayCard): string {
  const projectedPayout = card.oddsAmerican == null
    ? '--'
    : signedUnits(card.oddsAmerican > 0 ? card.oddsAmerican / 100 : 100 / Math.abs(card.oddsAmerican));
  const result = card.result || 'pending';
  const resultClass = result === 'win' ? 'win' : result === 'loss' ? 'loss' : result === 'push' ? 'push' : 'pending';
  return `<article class="parlay-card result-${resultClass}">
    <div class="parlay-header">
      <div>
        <div class="parlay-title">${escapeHtml(card.categoryShortLabel || card.categoryLabel)}</div>
        <div class="parlay-subtitle">${escapeHtml(card.sportMix)} | ${card.legCount} legs${card.fallback ? ' | fallback' : ''}</div>
      </div>
      <div class="parlay-meta"><strong>${escapeHtml(formatAmericanOddsValue(card.oddsAmerican))}</strong><span>${escapeHtml(projectedPayout)} on 1u</span></div>
    </div>
    <div class="parlay-metrics">
      <div><span>Hit Prob</span><strong>${escapeHtml(formatProbabilityValue(card.estimatedProbability))}</strong></div>
      <div><span>EV</span><strong class="${Number(card.parlayEv || 0) >= 0 ? 'positive' : 'negative'}">${escapeHtml(formatEvValue(card.parlayEv))}</strong></div>
      <div><span>Fair</span><strong>${escapeHtml(formatAmericanOddsValue(card.fairOdds))}</strong></div>
      <div><span>Result</span><strong class="${resultClass}">${result === 'pending' ? 'OPEN' : result.toUpperCase()}</strong></div>
    </div>
    <div class="parlay-leg-list">${card.legs.map(parlayLegHtml).join('')}</div>
    <div class="parlay-warn">${escapeHtml(card.whyQualified || 'Qualified by parlay engine rules.')}</div>
  </article>`;
}

function parlayGrid(cards: ParlayCard[]): string {
  if (!cards.length) {
    return '<div class="daily-empty"><div class="daily-empty-title">No qualified slips</div><div class="daily-empty-sub">The engine leaves weak slates blank instead of forcing action.</div></div>';
  }
  return `<div class="parlay-grid">${cards.map(parlayCardHtml).join('')}</div>`;
}

function parlaySections(cards: ParlayCard[], view: ParlayView, payload?: ParlayCardsPayload | null): string {
  if (view !== 'all') {
    const option = parlayFilterOptions(cards, payload).find(item => item.key === view);
    const filtered = cards.filter(card => card.category === view);
    return dailySection(option?.label || 'Parlays', option?.description || 'Qualified parlay cards.', parlayGrid(filtered), `${filtered.length} slips`);
  }
  return parlayFilterOptions(cards, payload)
    .filter(option => option.key !== 'all')
    .map(option => {
      const filtered = cards.filter(card => card.category === option.key);
      if (!filtered.length) return '';
      return dailySection(option.label, option.description, parlayGrid(filtered), `${filtered.length} slips`);
    })
    .join('') || parlayGrid([]);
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
  if (!rankings.length) {
    return dailySection('Parlay Rankings', 'Whole-slip category records appear after generated cards settle.', '<div class="daily-empty"><div class="daily-empty-title">No settled slips yet</div><div class="daily-empty-sub">Rankings update as parlay cards are graded.</div></div>');
  }
  const rows = rankings.map((row, index) => {
    const hitRate = row.hitRate == null ? '--' : `${(row.hitRate * 100).toFixed(1)}%`;
    const roi = row.roi == null ? '--' : `${(row.roi * 100).toFixed(1)}%`;
    const averageOdds = formatAmericanOddsValue(row.averageOdds);
    const slips = row.settled + row.pushes + row.pending;
    const netClass = row.netUnits > 0 ? 'positive' : row.netUnits < 0 ? 'negative' : 'neutral';
    return `<div class="daily-ranking-row rank-${index + 1}">
      <div class="daily-ranking-rank">${index + 1}</div>
      <div class="daily-ranking-source">${escapeHtml(row.label)}</div>
      <div class="daily-ranking-metric">${slips}</div>
      <div class="daily-ranking-metric">${row.wins}-${row.losses}${row.pushes ? `-${row.pushes}` : ''}</div>
      <div class="daily-ranking-metric daily-ranking-hide-sm">${escapeHtml(hitRate)}</div>
      <div class="daily-ranking-metric ${netClass}">${escapeHtml(signedUnits(row.netUnits))}</div>
      <div class="daily-ranking-metric daily-ranking-hide-sm">${escapeHtml(roi)}</div>
      <div class="daily-ranking-metric daily-ranking-hide-sm">${escapeHtml(averageOdds)}</div>
      <div class="daily-ranking-metric daily-ranking-hide-sm">${escapeHtml(row.recentForm || '--')}</div>
    </div>`;
  }).join('');
  return dailySection(
    'Parlay Rankings',
    'Whole-card records, units, ROI, average odds, and recent form from generated 1u slip tracking.',
    `<div class="daily-ranking-list"><div class="daily-ranking-row header"><div>#</div><div>Category</div><div>Slips</div><div>Record</div><div class="daily-ranking-hide-sm">Hit Rate</div><div>Units</div><div class="daily-ranking-hide-sm">ROI</div><div class="daily-ranking-hide-sm">Avg Odds</div><div class="daily-ranking-hide-sm">Form</div></div>${rows}</div>`,
  );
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

function profitSummaryMetric(label: string, value: string | number, tone = '', detail = ''): string {
  return `<div class="profit-summary-metric ${escapeHtml(tone)}"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong>${detail ? `<small>${escapeHtml(detail)}</small>` : ''}</div>`;
}

function profitDeskPriceQualityLabel(value: unknown): string {
  const labels: Record<string, string> = {
    verified_two_sided: 'Verified two-sided',
    verified_no_vig: 'Verified no-vig',
    one_sided: 'One-sided only',
    assumed: 'Assumed price',
    missing: 'Price missing',
    stale: 'Stale price',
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

function profitDeskBlockersHtml(blockers: Array<ProfitDeskBlocker | string> | undefined): string {
  if (!Array.isArray(blockers) || !blockers.length) {
    return '<div class="profit-candidate-clear"><span aria-hidden="true">✓</span> Nothing blocking it</div>';
  }
  return `<div class="profit-blockers"><div class="profit-blockers-label">WHY IT IS BLOCKED</div><ul>${blockers.map(blocker => {
    const reason = profitDeskBlockerText(blocker);
    return `<li><strong>${escapeHtml(reason.label)}</strong>${reason.detail ? `<span>${escapeHtml(reason.detail)}</span>` : ''}</li>`;
  }).join('')}</ul></div>`;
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
  const segmentSamples = numericSummary(evidence.segmentSamples, 0);
  const distinctDates = numericSummary(evidence.sourceDistinctDates ?? evidence.distinctDates, 0);
  const wins = numericSummary(evidence.sourceWins ?? evidence.wins, 0);
  const losses = numericSummary(evidence.sourceLosses ?? evidence.losses, 0);
  const flatNet = evidence.sourceFlatNetUnits ?? evidence.flatNetUnits;
  const flatRoi = evidence.sourceFlatRoi ?? evidence.flatRoi;
  const age = price.ageHours == null || !Number.isFinite(Number(price.ageHours)) ? '--' : `${Number(price.ageHours).toFixed(Number(price.ageHours) < 10 ? 1 : 0)}h`;
  const freshLabel = price.fresh ? 'Fresh' : price.quality === 'missing' ? 'Missing' : 'Not fresh';
  const consensus = Array.isArray(candidate.consensusSources) ? candidate.consensusSources.filter(Boolean) : [];
  const meta = [candidate.game, candidate.player, candidate.market, candidate.startTime ? formatStart(candidate.startTime) : ''].filter(Boolean).join(' • ');
  const evidenceTone = evidence.priorOnly ? 'PRIOR-DATED EVIDENCE' : 'DATED FLAT-STAKE EVIDENCE';
  const stake = Number(candidate.stakeUnits || 0);
  const isLive = candidate.liveQualified === true && stake > 0;
  const stakeTier = String(candidate.lane || candidate.tier || 'watch').toUpperCase();
  return `<article class="profit-candidate tier-${escapeHtml(candidate.tier || 'watch')}" aria-label="${escapeHtml(candidate.pick || 'Profit Desk candidate')}">
    <div class="profit-candidate-head">
      <div><div class="profit-candidate-kicker">${candidate.rank == null ? '' : `#${escapeHtml(candidate.rank)} • `}${escapeHtml(candidate.sport || 'SPORT')} • ${escapeHtml(candidate.source || 'UNKNOWN SOURCE')}</div><h3>${escapeHtml(candidate.pick || 'Unnamed candidate')}</h3><p>${escapeHtml(meta || 'Game details unavailable')}</p></div>
      <div class="profit-shadow-stake ${isLive ? 'is-live' : ''}"><span>${escapeHtml(stakeTier)}</span><strong>${escapeHtml(`${stake}u`)}</strong><small>${isLive ? 'LIVE STAKE' : 'NOT LIVE'}</small></div>
    </div>
    <div class="profit-price-row"><span>${escapeHtml(formatAmericanOddsValue(candidate.oddsAmerican))} price</span><span class="quality-${escapeHtml(price.quality || 'missing')}">${escapeHtml(profitDeskPriceQualityLabel(price.quality))}</span><span>${escapeHtml(freshLabel)} • ${escapeHtml(age)}</span></div>
    <div class="profit-metric-grid">
      <div><span>Needs to win</span><strong>${escapeHtml(formatProbabilityValue(price.breakEvenProbability))}</strong></div>
      <div><span>Book's chance</span><strong>${escapeHtml(formatProbabilityValue(marketProbability))}</strong></div>
      <div class="primary"><span>Our careful guess</span><strong>${escapeHtml(formatProbabilityValue(conservativeProbability))}</strong></div>
      <div class="primary"><span>Expected profit</span><strong>${escapeHtml(formatEvValue(laneEstimate.expectedValue))}</strong></div>
      <div><span>Chance it's a good bet</span><strong>${escapeHtml(formatProbabilityValue(positiveEvProbability))}</strong></div>
      <div><span>Beats the book by</span><strong>${escapeHtml(formatEvValue(laneEstimate.alpha))}</strong></div>
    </div>
    <div class="profit-evidence-row">
      <div><span>${escapeHtml(evidenceTone)}</span><strong>${sourceSamples} past picks from this source</strong></div>
      <div><span>Coverage</span><strong>${distinctDates} distinct dates • ${wins}-${losses}</strong></div>
      <div><span>Past profit</span><strong>${escapeHtml(flatNet == null ? '--' : signedUnits(Number(flatNet)))} • ${escapeHtml(formatEvValue(flatRoi))} ROI</strong></div>
    </div>
    <div class="profit-price-source"><strong>PRICE FROM</strong><span>${escapeHtml(price.source || 'No observed price source')} • updated ${escapeHtml(formatProfitDeskGeneratedAt(price.updatedAt || undefined))} • ${price.twoSided ? 'both sides priced' : 'one side priced'}</span></div>
    ${candidate.closing && candidate.closing.oddsAmerican != null ? `<div class="profit-price-source profit-closing ${Number(candidate.closing.clv || 0) >= 0 ? 'is-positive' : 'is-negative'}"><strong>CLOSING LINE</strong><span>closed ${escapeHtml(formatAmericanOddsValue(candidate.closing.oddsAmerican))}${candidate.closing.clv == null ? '' : ` • CLV ${escapeHtml(formatEvValue(candidate.closing.clv))}`}${candidate.closing.noVigProbability == null ? '' : ` • closing no-vig ${escapeHtml(formatProbabilityValue(candidate.closing.noVigProbability))}`}</span></div>` : ''}
    ${consensus.length ? `<div class="profit-consensus"><span>ALSO LIKED BY</span>${consensus.map(source => `<strong>${escapeHtml(source)}</strong>`).join('')}</div>` : ''}
    ${profitDeskBlockersHtml(candidate.blockers)}
    <div class="profit-shadow-warning">${isLive
      ? `${escapeHtml(stakeTier)}: ${candidate.lane === 'edge' ? 'this exact kind of bet has beaten the book' : 'this type of bet has made money at posted prices'}. Stake: ${escapeHtml(`${stake}u`)}.`
      : 'For reading only. No money on it.'}</div>
  </article>`;
}

function profitDeskCandidateSection(
  title: string,
  subtitle: string,
  candidates: ProfitDeskCandidate[],
  emptyTitle: string,
  emptyDetail: string,
): string {
  return `<section class="profit-section"><div class="profit-section-head"><div><div class="profit-section-kicker">PRECOMPUTED DECISION OUTPUT</div><h2>${escapeHtml(title)}</h2><p>${escapeHtml(subtitle)}</p></div><span>${candidates.length} CANDIDATE${candidates.length === 1 ? '' : 'S'}</span></div>${candidates.length
    ? `<div class="profit-candidate-grid">${candidates.map(profitDeskCandidateCard).join('')}</div>`
    : `<div class="profit-empty"><strong>${escapeHtml(emptyTitle)}</strong><span>${escapeHtml(emptyDetail)}</span></div>`}</section>`;
}

function humanizeProfitGate(value: string): string {
  return value.replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').replace(/^./, first => first.toUpperCase());
}

function formatProfitGateValue(value: unknown): string {
  if (value == null || value === '') return 'Not set';
  if (typeof value === 'boolean') return value ? 'Required' : 'Not required';
  if (Array.isArray(value)) return value.map(item => String(item)).join(', ');
  if (typeof value === 'object') return Object.entries(value as Record<string, unknown>)
    .map(([key, nested]) => `${humanizeProfitGate(key)}: ${formatProfitGateValue(nested)}`)
    .join(' • ');
  return String(value);
}

const PROFIT_RESEARCH_LABEL = 'For reading only, no money on these';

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
  const shortlist = payload?.desk_research_shortlist_props;
  const label = shortlist?.label || PROFIT_RESEARCH_LABEL;
  return `<section class="profit-section"><div class="profit-section-head"><div><div class="profit-section-kicker">${escapeHtml(label)}</div><h2>Player props worth a look</h2><p>The safest priced player props from our own models, where the model agrees with or beats the book. One per player. No money on any of them, and they never go into parlays.</p></div><span>${rows.length} PROP${rows.length === 1 ? '' : 'S'} • 0U</span></div>${rows.length
    ? `<div class="profit-candidate-grid">${rows.map(profitDeskResearchCard).join('')}</div>`
    : `<div class="profit-empty"><strong>No prop research rows on this slate</strong><span>${payload ? (shortlist ? 'No priced pregame prop cleared the research filters.' : 'This list started after this date.') : 'No Profit Desk list was published for this date.'}</span></div>`}</section>`;
}

function profitDeskResearchCard(row: ProfitDeskResearchRow): string {
  const meta = [row.game, row.player, marketWords(row.market), row.startTime ? formatStart(row.startTime) : ''].filter(Boolean).join(', ');
  const baselineLabel = row.baselineKind === 'no_vig' ? 'Market no-vig' : 'Break-even (vig)';
  const edgePp = row.edgePp == null || !Number.isFinite(Number(row.edgePp)) ? '--' : `${Number(row.edgePp) >= 0 ? '+' : ''}${Number(row.edgePp).toFixed(1)} pp`;
  const notes = (Array.isArray(row.notes) ? row.notes.filter(Boolean) : [])
    .map(note => String(note).split(/(?<=\.)\s+/).filter(part => !/\.json|staking_approvals/i.test(part)).join(' ').trim())
    .filter(Boolean);
  const support = Array.isArray(row.variantsSupporting) && row.variantsSupporting.length
    ? `Variants agreeing: ${row.variantsSupporting.join(', ')}${row.variantsScored ? ` of ${row.variantsScored}` : ''}.`
    : '';
  if (support) notes.unshift(support);
  return `<article class="profit-candidate tier-watch profit-research" aria-label="${escapeHtml(row.pick || 'Research shortlist row')}">
    <div class="profit-candidate-head">
      <div><div class="profit-candidate-kicker">${row.rank == null ? '' : `#${escapeHtml(row.rank)}, `}${escapeHtml(row.sport || 'Sport')}, ${escapeHtml(plainWords(row.source || row.sourceKey) || 'our own model')}</div><h3>${escapeHtml(row.pick || 'Unnamed row')}</h3><p>${escapeHtml(meta || 'Game details unavailable')}</p></div>
      <div class="profit-shadow-stake"><span>Stake</span><strong>0u</strong><small>Research only</small></div>
    </div>
    <div class="profit-research-label">${escapeHtml(plainWords(row.label) || PROFIT_RESEARCH_LABEL)}</div>
    ${(row.shadowLabel || row.researchLabel) ? `<div class="profit-research-label profit-research-shadow">${escapeHtml(row.shadowLabel || row.researchLabel || '')}${row.singleOnly || row.nhlShadow ? ' • SINGLE ONLY' : ''} • NEVER IN PARLAYS</div>` : ''}
    <div class="profit-price-row"><span>${escapeHtml(formatAmericanOddsValue(row.oddsAmerican))} price</span><span>${escapeHtml(plainWords(bookName(row.priceSource) || row.priceSource) || 'observed price')}</span><span>${row.singleOnly ? 'Single only, never a filler leg' : 'Site call: ' + escapeHtml((row.websiteDecision || 'PASS').toLowerCase())}</span></div>
    <div class="profit-metric-grid">
      <div class="primary"><span>Model probability</span><strong>${escapeHtml(formatProbabilityValue(row.modelProbability))}</strong></div>
      <div><span>${escapeHtml(baselineLabel)}</span><strong>${escapeHtml(formatProbabilityValue(row.baselineProbability))}</strong></div>
      <div><span>Model gap</span><strong>${escapeHtml(edgePp)}</strong></div>
    </div>
    ${notes.length ? `<div class="profit-shadow-warning">${notes.map(note => escapeHtml(note)).join(' ')}</div>` : ''}
  </article>`;
}

function profitDeskResearchSection(payload: ProfitDeskPayload | null, rows: ProfitDeskResearchRow[]): string {
  const shortlist = payload?.desk_research_shortlist;
  const label = shortlist?.label || PROFIT_RESEARCH_LABEL;
  return `<section class="profit-section"><div class="profit-section-head"><div><div class="profit-section-kicker">${escapeHtml(label)}</div><h2>Picks worth a look</h2><p>Our own models' most likely picks where the model agrees with or beats the book. No money on any of them. Outside tip sites, NHL and tennis are left out.</p></div><span>${rows.length} ROW${rows.length === 1 ? '' : 'S'} • 0U</span></div>${rows.length
    ? `<div class="profit-candidate-grid">${rows.map(profitDeskResearchCard).join('')}</div>`
    : `<div class="profit-empty"><strong>No research rows on this slate</strong><span>${payload ? (shortlist ? 'No priced pregame in-house row cleared the research filters.' : 'This list started after this date.') : 'No Profit Desk list was published for this date.'}</span></div>`}</section>`;
}

function profitDeskMethodHtml(payload: ProfitDeskPayload | null): string {
  const gates = payload?.policy?.gates && typeof payload.policy.gates === 'object' ? Object.entries(payload.policy.gates) : [];
  const notes = Array.isArray(payload?.policy?.notes) ? payload.policy.notes : [];
  const policyStatus = payload?.policy?.status || payload?.policy?.mode || payload?.phase || 'artifact unavailable';
  return `<section class="profit-section profit-method">
    <div class="profit-section-head"><div><div class="profit-section-kicker">HOW PICKS GET MONEY</div><h2>How a pick earns a stake</h2><p>Every bet starts from a real sportsbook price. A pick only gets money if that kind of bet has beaten the book before, and small samples count for less. Strong picks get 1 unit, value picks half a unit, and the source has to be approved first. Everything else gets nothing.</p></div><span>${escapeHtml(String(policyStatus).toUpperCase())}</span></div>
    <div class="profit-policy-grid">
      <div><div class="profit-policy-title">Promotion requirements</div>${gates.length ? `<dl>${gates.map(([key, value]) => `<div><dt>${escapeHtml(humanizeProfitGate(key))}</dt><dd>${escapeHtml(formatProfitGateValue(value))}</dd></div>`).join('')}</dl>` : '<p>No policy gates were published for this date. That is itself a blocker; nothing can be promoted.</p>'}</div>
      <div><div class="profit-policy-title">Where to see the evidence</div><p>The promotion requirements beside this note are the full rule set. Each source&rsquo;s settled record, ROI, and weekday form live under Rankings &mdash; filter that page to a single source to read the evidence behind any candidate. Live recordkeeping begins only after promotion${payload?.policy?.firstLiveDate ? ` on ${escapeHtml(dateLabel(payload.policy.firstLiveDate, true))}` : ''}.</p>${notes.length ? `<ul>${notes.map(note => `<li>${escapeHtml(note)}</li>`).join('')}</ul>` : ''}</div>
    </div>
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
  featured: 'Featured Picks',
  picks: 'Top Picks',
  consensus: 'Consensus',
  sources: 'Active Sources',
  dayform: 'Day Form',
  fade: 'Fade',
  research: 'Research',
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
  return `${row.wins}-${row.losses}${row.pushes ? `-${row.pushes}` : ''}`;
}

function dailyFilterRecordsHtml(): string {
  const cache = getDailyCache();
  if (!cache.buckets) {
    if (!cache.running) void computeDailyFilterBuckets(cache);
    return '<div class="daily-filter-records" role="status">Calculating filter records…</div>';
  }
  const rows = computeDailyFilterLedger(cache.buckets);
  const historyNote = isPickHistoryIncomplete()
    ? 'Some historical records could not load. These records are incomplete; use Refresh to retry.'
    : isPickHistoryLoading()
    ? 'History is still loading, so these records will fill in.'
    : 'Every card each view showed, replayed from the full slate with the same rules and ranking cutovers. Research replays its strongest sit-outs and pricey favorites, not every PASS. Fade counts the other side.';
  const filterNote = dailyDecisionFilter === 'ALL'
    ? 'Records follow the BET / LEAN / PASS filter above.'
    : `Showing ${dailyDecisionFilterLabel(dailyDecisionFilter)} cards only.`;
  return `<section class="daily-filter-records" aria-label="Best Bets filter records">
    <div class="daily-filter-records-copy">
      <div class="daily-filter-records-kicker">FILTER RECORDS${dailyDecisionFilter === 'ALL' ? '' : ` · ${escapeHtml(dailyDecisionFilterLabel(dailyDecisionFilter).toUpperCase())}`}</div>
      <div class="daily-filter-records-title">How each view has done</div>
      <p>${escapeHtml(historyNote)} ${escapeHtml(filterNote)} Unique markets only. Open picks stay out of the win-loss until they grade.</p>
    </div>
    <div class="daily-filter-records-grid">${rows.map(row => {
      const tone = row.decided === 0 ? 'is-empty' : (row.winRate != null && row.winRate >= 0.5 ? 'is-up' : 'is-down');
      const rate = row.winRate == null ? '—' : `${(row.winRate * 100).toFixed(0)}%`;
      const pending = row.pending ? ` • ${row.pending} open` : '';
      return `<article class="daily-filter-record ${tone}">
        <div class="daily-filter-record-label">${escapeHtml(row.label)}</div>
        <div class="daily-filter-record-line">${escapeHtml(dailyFilterRecordText(row))}</div>
        <div class="daily-filter-record-meta">${escapeHtml(rate)} • ${row.dates} slate${row.dates === 1 ? '' : 's'}${escapeHtml(pending)}</div>
      </article>`;
    }).join('')}</div>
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
    stats,
    featuredGroups,
    topGroups,
    researchGroups,
    hotForms,
    dayForms,
    fadeBoard,
    consensusPicks,
    priceyCount,
  } = board;
  if (activePickMode === 'player' && dailyView === 'consensus') dailyView = 'featured';
  const dayName = weekdayLabel(key) || 'Day';
  const dayFormCount = dayForms.filter(form => form.decided >= 3 && form.todayCalls.length).length;
  const consensusCount = consensusPicks.length;
  const viewOptionsBase: DailyViewOption[] = [
    { key: 'featured', label: 'Featured Picks', count: featuredGroups.length, description: 'In-house card at playable prices' },
    { key: 'picks', label: 'Top Picks', count: topGroups.length, description: 'Unique actionable markets' },
    { key: 'consensus', label: 'Consensus', count: consensusCount, description: 'All matching market signals' },
    { key: 'sources', label: 'Active Sources', count: hotForms.length, description: 'Sources issuing BET/LEAN calls today' },
    { key: 'dayform', label: 'Day Form', count: dayFormCount, description: `How sources do on ${dayName}s` },
    { key: 'fade', label: 'Fade', count: fadeBoard.candidates.length, description: `Cold-source picks to bet against` },
    { key: 'research', label: 'Research', count: researchGroups.length, description: activePickMode === 'player' ? 'Next-best prop candidates' : 'Strong sit-outs at playable prices' },
  ];
  const viewOptions = viewOptionsBase.filter(option => activePickMode !== 'player' || option.key !== 'consensus');
  const activeView = viewOptions.find(option => option.key === dailyView) || viewOptions[0];
  const sortOptions: Array<{ key: DailySort; label: string; description: string }> = [
    { key: 'time', label: 'By Time', description: 'Upcoming first' },
    { key: 'percentage', label: 'By Percentage', description: 'Highest model % first' },
  ];
  const activeSort = sortOptions.find(option => option.key === dailySort) || sortOptions[0];
  const researchSubtitle = activePickMode === 'player'
    ? 'Next-best player prop candidates and pass research, excluding anything already in Top Picks.'
    : 'The slate’s strongest in-house sit-outs at a playable price (better than -300), excluding anything already in Top Picks. Heavy favorites are not added to fill the card.';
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
  const dailyDecisionFilterHtml = `<div class="research-filter-row daily-decision-filter" role="group" aria-label="Best Bets decision filter">
      ${DAILY_DECISION_FILTERS.map(filter => (
        `<button type="button" class="rank-filter-btn ${dailyDecisionFilter === filter ? 'active' : ''}" data-daily-decision="${escapeHtml(filter)}" aria-pressed="${dailyDecisionFilter === filter}"><span class="rank-filter-label">${escapeHtml(dailyDecisionFilterLabel(filter))}</span><span class="rank-filter-count">${decisionCounts[filter]}</span></button>`
      )).join('')}
    </div>`;
  const featuredEmptyTitle = live
    ? 'Sit this one out'
    : 'No featured picks on this date';
  const featuredEmptySub = dailyDecisionFilter === 'ALL'
    ? 'Featured only publishes MLB Total, MLB Team Total, MLB ML, WNBA ML, WNBA Total, and MLS Total at posted prices, in the same ranking windows those sources actually print. WNBA ML may keep heavy juice; everything else skips -150 or worse. An empty Featured card is not an empty slate. Profit Desk shows the research shortlist when nothing is staked.'
    : `No Featured pick matches ${dailyDecisionFilterLabel(dailyDecisionFilter)}. Try All.`;
  const featuredIntro = featuredVisible.length
    ? '<div class="daily-dayform-warning daily-featured-intro"><strong>This is not a stake.</strong> Profit Desk is the only place a unit is greater than zero, and it sits out until an approval names the source, market, and model. Featured is a research shortlist. Do not parlay it to manufacture action.</div>'
    : '';
  const activeBody = dailyView === 'featured'
    ? dailySection(
      'Featured Picks',
      'MLB Total, MLB Team Total, MLB ML, WNBA ML, WNBA Total, and MLS Total. Posted price required. Same ranking cutovers as the source records. Juice allowed only on WNBA ML.',
      `${featuredIntro}${dailyPickGrid(featuredVisible, featuredEmptyTitle, featuredEmptySub)}`,
      `${featuredVisible.length} playable pick${featuredVisible.length === 1 ? '' : 's'}`,
    )
    : dailyView === 'picks'
    ? dailySection('Top Picks', 'Greenlights, value, and high-probability BET/LEAN calls merged into one card per market.', dailyPickGrid(topVisible, 'Nothing qualifies yet', dailyDecisionFilterEmptySub('Top Picks', 'This view fills in when today’s picks meet its rules.')), `${topVisible.length} unique markets`)
    : dailyView === 'consensus'
      ? dailySection('Consensus Signals', 'Same market selection from at least two independent sources.', dailyConsensusCards(consensusVisible, dailyDecisionFilterEmptySub('Consensus', 'Two independent sources must make the same market selection.')), `${consensusVisible.length} matching signals`)
      : dailyView === 'sources'
        ? dailySection('Hot Sources', 'Recent three-slate form plus each source’s unique BET/LEAN calls today.', hotFormsVisible.length ? `<div class="daily-model-grid">${hotFormsVisible.map(dailyHotModelCard).join('')}</div>` : `<div class="daily-empty"><div class="daily-empty-title">No hot source has a published call in this filter</div><div class="daily-empty-sub">${escapeHtml(dailyDecisionFilterEmptySub('Hot Sources', 'This view appears when a source has enough recent decisions and a current greenlight.'))}</div></div>`, `${hotFormsVisible.length} active sources`)
        : dailyView === 'dayform'
          ? dailySection(`For ${dayName}s`, `Every source publishing today, ranked by its record on past ${dayName}s only. Some days of the week are simply weaker — this shows who has actually delivered on this one.`, !dayFormsVisible.length && dailyDecisionFilter !== 'ALL' ? `<div class="daily-empty"><div class="daily-empty-title">No Day Form pick in this filter</div><div class="daily-empty-sub">${escapeHtml(dailyDecisionFilterEmptySub('Day Form', ''))}</div></div>` : dailyDayFormBody(key, dayFormsVisible, board.formsBySource), `${dayFormsVisible.filter(form => form.decided >= 3 && form.todayCalls.length).length} ranked source${dayFormsVisible.filter(form => form.decided >= 3 && form.todayCalls.length).length === 1 ? '' : 's'} with calls today`)
          : dailyView === 'fade'
            ? dailySection(`Fade Board for ${dayName}s`, `The inverse of Day Form: picks published today by sources that are cold on ${dayName}s AND cold over the last ${FADE_RECENT_DAYS} days, with any in-form agreement cancelling the fade.`, !fadeVisible.candidates.length && dailyDecisionFilter !== 'ALL' ? `<div class="daily-empty"><div class="daily-empty-title">No fade candidate in this filter</div><div class="daily-empty-sub">${escapeHtml(dailyDecisionFilterEmptySub('Fade', ''))}</div></div>` : dailyFadeBody(key, fadeVisible), `${fadeVisible.candidates.length} clean fade${fadeVisible.candidates.length === 1 ? '' : 's'}`)
            : dailySection('Research Queue', researchSubtitle, dailyPickGrid(researchVisible, 'Nothing qualifies yet', dailyDecisionFilterEmptySub('Research', 'This view fills in when today’s picks meet its rules.')), `${researchVisible.length} unique markets`);

  container.innerHTML = `<div class="daily-hero"><div class="daily-hero-row"><div><div class="daily-eyebrow">TODAY'S QUICK READ</div><div class="daily-title">The Shortlist</div><div class="daily-sub">${escapeHtml(dateLabel(key, true))} | For reading. Real bets are on Profit Desk.</div></div><div class="daily-clock-wrap"><div class="daily-clock-label">PICKS FOR</div><div class="daily-clock">${escapeHtml(key)}</div></div></div></div>
    <div class="daily-view-shell">
      <div class="daily-view-copy"><div class="daily-view-eyebrow">CHOOSE A VIEW</div><div class="daily-view-title">${escapeHtml(activeView.label)}</div><div class="daily-view-description">Sorted ${escapeHtml(activeSort.label.toLowerCase())}; ${stats.pending} picks remain open and ${priceyCount} are pricey favorites.</div></div>
      <div class="daily-view-nav" role="tablist" aria-label="Daily shortlist categories">${viewOptions.map(option => `<button class="daily-view-tab ${option.key === 'featured' ? 'is-featured' : ''} ${dailyView === option.key ? 'active' : ''}" type="button" role="tab" aria-selected="${dailyView === option.key}" onclick="setDailyView('${option.key}')"><span class="daily-view-tab-count">${option.count}</span><span class="daily-view-tab-label">${option.label}</span><span class="daily-view-tab-desc">${option.description}</span></button>`).join('')}</div>
      <div class="daily-controls-row">
        ${inlineDatePickerHtml('daily', dailyCalendarOpen, 'Best Bets Date')}
        <label class="daily-view-select-wrap"><span>Daily category</span><select class="daily-view-select" onchange="setDailyView(this.value)">${viewOptions.map(option => `<option value="${option.key}" ${dailyView === option.key ? 'selected' : ''}>${option.label} (${option.count})</option>`).join('')}</select></label>
        <div class="daily-sort-control" role="group" aria-label="Sort best bets">${sortOptions.map(option => `<button type="button" class="${dailySort === option.key ? 'active' : ''}" onclick="setDailySort('${option.key}')"><span>${escapeHtml(option.label)}</span><small>${escapeHtml(option.description)}</small></button>`).join('')}</div>
        ${dailyDecisionFilterHtml}
      </div>
    </div>
    <div class="daily-active-content">${activeBody}</div>
    <div class="daily-disclaimer"><strong>Quick read, not a blind card.</strong> Model probability estimates the chance of winning. Edge compares that chance with the market price. Recent records and consensus add context, but none guarantees the next result. Duplicate market cards are merged, with every contributing source shown inside the card.</div>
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
  const viewOptions: Array<{ key: ProfitView; label: string; count: number; description: string }> = [
    { key: 'card', label: 'Card', count: cardCandidates.length, description: 'Qualified picks with real stakes' },
    { key: 'watchlist', label: 'Watchlist', count: watchCandidates.length, description: 'Picks that almost made it, and why they didn\'t' },
    { key: 'research', label: 'Research', count: researchRows.length + researchPropRows.length, description: 'Picks worth a look, with no money on them' },
    { key: 'method', label: 'Method', count: 4, description: 'How a pick earns a stake' },
  ];
  const activeView = viewOptions.find(option => option.key === profitView) || viewOptions[0];
  const cardSection = profitDeskCandidateSection(
    'Live Card',
    'Only picks with a proven record behind them. Strong ones get 1 unit, value ones half a unit, and only once the source is approved.',
    cardCandidates,
    'No candidate qualified for a stake',
    payload
      ? (researchRows.length + researchPropRows.length) > 0
        ? 'Nothing is worth betting today. The list below is for reading only, with no money on it.'
        : 'Nothing passed the checks today, so sit this one out.'
      : 'No Profit Desk list was published for this date.',
  );
  const researchOnEmptyCard = cardCandidates.length === 0 && (researchRows.length + researchPropRows.length) > 0
    ? profitDeskResearchSection(payload, researchRows) + profitDeskResearchPropSection(payload, researchPropRows)
    : '';
  const activeBody = profitView === 'card'
    ? cardSection + researchOnEmptyCard
    : profitView === 'watchlist'
      ? profitDeskCandidateSection(
        'Almost made it',
        'Each pick here shows what kept it off the card.',
        watchCandidates,
        'No blocked candidates in this scope',
        payload ? 'Try All Sports or clear a Home sport/source filter.' : 'Nothing published for this date yet.',
      )
      : profitView === 'research'
        ? profitDeskResearchSection(payload, researchRows) + profitDeskResearchPropSection(payload, researchPropRows)
        : profitDeskMethodHtml(payload);
  const summary = payload?.summary;
  const record = summary?.liveRecordToDate || summary?.liveRecord;
  const decisionTitle = liveQualified > 0 ? `${liveQualified} live pick${liveQualified === 1 ? '' : 's'}` : 'Sit out';
  const decisionDetail = liveQualified > 0
    ? 'These have real money on them. Strong picks are 1 unit, value picks half a unit.'
    : researchQualified > 0
      ? `${researchQualified} pick${researchQualified === 1 ? ' looks' : 's look'} good but ${researchQualified === 1 ? 'is' : 'are'} still being tested, so no money yet.`
      : (researchRows.length + researchPropRows.length) > 0
      ? 'Nothing is worth betting today. The list here is for reading only.'
      : 'No position, no forced action, and no fallback to unpriced picks.';
  const pipelineState = payload
    ? `${String(payload.policy?.status || payload.policy?.mode || payload.phase || 'live').toUpperCase()} • ${escapeHtml(payload.engineVersion || 'profit desk')} • generated ${escapeHtml(formatProfitDeskGeneratedAt(payload.generatedAt))}`
    : 'MISSING ARTIFACT • PIPELINE HAS NOT PUBLISHED THIS DATE';
  const evaluated = numericSummary(modeSummary?.candidatesEvaluated ?? modeSummary?.candidateCount, modeCandidates.length);
  const observed = numericSummary(modeSummary?.observedPriceCandidates, modeCandidates.filter(candidate => Boolean(candidate.price?.source)).length);
  const selected = numericSummary(modeSummary?.portfolioCandidates ?? modeSummary?.selected, cardCandidates.length);

  container.innerHTML = `<div class="profit-desk-shell">
    <section class="profit-decision ${payload ? 'has-data' : 'is-missing'}" aria-labelledby="profit-desk-decision">
      <div class="profit-decision-copy">
        <div class="profit-kicker">${payload ? 'TODAY\'S CALL' : 'NOT PUBLISHED'}</div>
        <h1 class="profit-decision-title" id="profit-desk-decision">${payload ? escapeHtml(decisionTitle) : 'No recommendation'}</h1>
        <p class="profit-decision-detail">${payload ? escapeHtml(decisionDetail) : `No Profit Desk list was published for ${escapeHtml(key)}, so there's nothing to bet.`}</p>
        <div class="profit-decision-badges"><span class="profit-status-badge">${payload && liveQualified > 0 ? `${liveQualified} WITH MONEY` : payload && researchQualified > 0 ? 'NO MONEY YET' : 'SIT OUT'}</span><span>${pipelineState}</span></div>
      </div>
      <div class="profit-decision-date">${inlineDatePickerHtml('profit', profitCalendarOpen, 'Profit Desk Date')}</div>
    </section>
    <section class="profit-summary" aria-label="Profit Desk summary">
      ${profitSummaryMetric('Checked', evaluated)}
      ${profitSummaryMetric('Had a price', observed)}
      ${profitSummaryMetric('Look good', researchQualified, 'accent')}
      ${profitSummaryMetric('Picked', selected)}
      ${profitSummaryMetric('Betting', liveQualified, liveQualified ? 'positive' : 'neutral')}
      ${profitSummaryMetric('Record', record ? `${Number(record.wins || 0)}-${Number(record.losses || 0)}${record.pushes ? `-${record.pushes}` : ''}` : '0-0', '', record ? `${signedUnits(Number(record.netUnits || 0))} • ${formatEvValue(record.roi)}${record.avgClv == null ? '' : ` • CLV ${formatEvValue(record.avgClv)}`}` : 'No real bets yet')}
    </section>
    <section class="profit-controls" aria-label="Profit Desk controls">
      <div><div class="profit-control-kicker">SHOWING</div><div class="profit-control-title">${escapeHtml(activeView.label)}</div><p>${escapeHtml(activeView.description)}</p></div>
      <div class="profit-view-tabs" role="tablist" aria-label="Profit Desk views">${viewOptions.map(option => `<button type="button" role="tab" aria-selected="${profitView === option.key}" class="${profitView === option.key ? 'active' : ''}" onclick="setProfitView('${option.key}')"><strong>${option.count}</strong><span>${escapeHtml(option.label)}</span></button>`).join('')}</div>
      <div class="profit-sport-filter" role="group" aria-label="Filter Profit Desk candidates by sport"><span>SPORT</span>${['ALL', ...sports].map(sport => `<button type="button" data-profit-sport="${escapeHtml(sport)}" aria-pressed="${profitDeskSport === sport}" class="${profitDeskSport === sport ? 'active' : ''}">${escapeHtml(sport === 'ALL' ? 'All Sports' : sport)}</button>`).join('')}</div>
    </section>
    <div class="profit-active-view">${activeBody}</div>
    <aside class="profit-proof-note">A pick only gets money when it has a real sportsbook price and that kind of bet has beaten the book before. If it stops doing that, it goes back to no money.</aside>
  </div>`;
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
  favorite_parlay: 'Favorite parlay',
  multiplier_parlay: 'Multiplier parlay',
  priced_side: 'Priced side',
  prop_pair: 'Prop pair',
  streak_candidate: 'Streak candidate',
};

const TRACK_SHAPE_AUDIENCES: Record<TrackResearchShapeId, string> = {
  favorite_parlay: 'Polymarket US and Rebet research',
  multiplier_parlay: 'Fliff research',
  priced_side: 'Novig cash research',
  prop_pair: 'Underdog research',
  streak_candidate: 'Streaks research',
};

function isTrackResearchCard(value: unknown): value is TrackResearchCard {
  return Boolean(value) && typeof value === 'object' && Array.isArray((value as TrackResearchCard).legs);
}

const MARKET_WORDS: Record<string, string> = {
  h2h: 'moneyline',
  moneyline: 'moneyline',
  spread: 'spread',
  spreads: 'spread',
  total: 'total',
  totals: 'total',
};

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

function marketWords(market?: string | null): string {
  if (!market) return '';
  return MARKET_WORDS[market.toLowerCase()] || market;
}

function bookName(quoteSource?: string | null): string {
  if (!quoteSource) return '';
  const parts = quoteSource.split(':');
  return (parts[parts.length - 1] || '').trim();
}

function trackLegHtml(leg: TrackResearchLeg): string {
  const book = bookName(leg.quoteSource);
  const meta = [
    leg.sport,
    `${formatAmericanOddsValue(leg.oddsAmerican)}${book ? ` at ${book}` : ''}`,
  ].filter(Boolean).join(', ');
  const screen = leg.viggedImpliedProbability == null
    ? ''
    : `That price implies ${formatProbabilityValue(leg.viggedImpliedProbability)} with the book's cut still in it, so it is not a win chance.`;
  const detail = [leg.game, marketWords(leg.market), leg.player, leg.team, leg.startTime ? formatStart(leg.startTime) : ''].filter(Boolean).join(', ');
  const sub = [detail, screen].filter(Boolean).join(' ');
  return `<div class="parlay-leg">
    <div class="parlay-leg-main">${escapeHtml(leg.pick)}</div>
    <div class="parlay-leg-meta">${escapeHtml(meta)}</div>
    <div class="parlay-leg-sub">${escapeHtml(sub)}</div>
  </div>`;
}

function trackCardHtml(card: TrackResearchCard, label: string, audience: string): string {
  const combined = Number(card.combinedDecimalOdds);
  const combinedText = Number.isFinite(combined) ? combined.toFixed(4) : '--';
  return `<article class="parlay-card">
    <div class="parlay-header">
      <div>
        <div class="parlay-title">${escapeHtml(label)}</div>
        <div class="parlay-subtitle">${escapeHtml(audience)}, ${card.legs.length} legs</div>
      </div>
      <div class="parlay-meta"><strong>${escapeHtml(combinedText)}</strong><span>estimated combined price, no stake</span></div>
    </div>
    <div class="parlay-leg-list">${card.legs.map(trackLegHtml).join('')}</div>
    <div class="parlay-warn">That combined price is worked out from quoted prices, not a ticket a book would take, and no money is on it.</div>
  </article>`;
}

function trackShapeBody(shapeId: TrackResearchShapeId, items: unknown[], label: string, audience: string): string {
  const cards = items.filter(isTrackResearchCard);
  const legs = items.filter((item): item is TrackResearchLeg => Boolean(item) && typeof item === 'object' && !isTrackResearchCard(item));
  if (!cards.length && !legs.length) {
    return '<div class="daily-empty"><div class="daily-empty-title">None</div><div class="daily-empty-sub">Empty shape. Research can publish with no picks.</div></div>';
  }
  const cardHtml = cards.map(card => trackCardHtml(card, label, audience)).join('');
  const legHtml = legs.length
    ? `<article class="parlay-card"><div class="parlay-header"><div><div class="parlay-title">${escapeHtml(label)}</div><div class="parlay-subtitle">${escapeHtml(audience)} | ${legs.length} posted | research | quote basis comparison | 0u</div></div></div><div class="parlay-leg-list">${legs.map(trackLegHtml).join('')}</div><div class="parlay-warn">Posted comparison quotes. Not placed tickets. Not verified edge. Units are 0.</div></article>`
    : '';
  return `<div class="parlay-grid">${cardHtml}${legHtml}</div>`;
}

function trackResearchSection(block: TrackResearchBlock, shapeId: TrackResearchShapeId): string {
  const shape = block.shapes?.[shapeId];
  const items = Array.isArray(shape) ? shape : [];
  const label = TRACK_SHAPE_LABELS[shapeId];
  const audience = block.audiences?.[shapeId] || TRACK_SHAPE_AUDIENCES[shapeId];
  const note = block.notes?.[shapeId] || (shapeId === 'streak_candidate' ? 'Not a daily requirement.' : '');
  const subtitle = [audience, note].filter(Boolean).join('. ');
  return dailySection(label, subtitle, trackShapeBody(shapeId, items, label, audience), `${items.length}`);
}

function homeResearchHistory(): string {
  const published = [
    ...(getParlayCardsPayload(selectedDate)?.researchHistory ?? []),
    ...(getProfitDeskPayload(selectedDate)?.researchHistory ?? []),
  ].sort((a, b) => a.publishedAt.localeCompare(b.publishedAt));
  if (!published.length) return '';
  const rows = published.map(entry => {
    const item = entry.selection;
    const parlay = 'legs' in item;
    const legs = parlay ? item.legs : [item];
    const label = parlay ? 'Multiplier parlay' : entry.kind === 'props' ? 'Player prop' : 'Picks worth a look';
    const price = parlay ? ` · ${item.combinedDecimalOdds}× estimate` : '';
    const picks = legs.map((leg, i) => {
      const grade = parlay ? ` · ${entry.legResults[i]}` : '';
      return `<div>${escapeHtml(leg.pick || '')} · ${escapeHtml(formatAmericanOddsValue(leg.oddsAmerican))}${escapeHtml(grade)}</div>`;
    }).join('');
    return `<li><strong>${escapeHtml(entry.result.toUpperCase())} · ${label}</strong>${escapeHtml(price)}
      <span class="sim-card-meta"> · ${escapeHtml(formatStart(entry.publishedAt))}</span>${picks}</li>`;
  });
  return `<details class="home-research-history"${selectedDate < centralDateKey() ? ' open' : ''}>
    <summary>Pregame history · ${rows.length} picks and cards · 0u</summary>
    <p class="sim-card-meta">First posted price per pick or combination. Cards can share legs.</p>
    <ul>${rows.join('')}</ul></details>`;
}

function renderHomeProfitDesk(): void {
  const section = document.getElementById('home-profit-desk');
  if (!section) return;
  // Both lists are slate-wide in Profit Desk. Keep mixed-sport parlays intact
  // and never substitute a previous day's picks for an unpublished slate.
  const block = getParlayCardsPayload(selectedDate)?.trackResearch;
  const multiplier = block?.shapes?.multiplier_parlay;
  const payload = getProfitDeskPayload(selectedDate);
  const rows = profitDeskResearchRows(payload);
  const history = homeResearchHistory();
  const parlay = block && Array.isArray(multiplier) && multiplier.length
    ? trackResearchSection(block, 'multiplier_parlay')
    : '';
  const picks = rows.length ? profitDeskResearchSection(payload, rows) : '';
  let empty = '';
  if (!parlay && !picks) {
    empty = isPickHistoryLoading() ? 'Loading Profit Desk picks…' : 'No Profit Desk research picks for this date.';
  } else if (!parlay) {
    empty = 'No multiplier parlay for this date.';
  } else if (!picks) {
    empty = 'No individual research picks for this date.';
  }
  section.hidden = false;
  section.innerHTML = `<div class="sim-strip-head">
      <div><div class="sim-strip-kicker">Research for ${escapeHtml(dateLabel(selectedDate))}, no stake</div>
        <h2 id="home-profit-title">Profit Desk’s Pick of the Day</h2>
      </div>
    </div>
    ${parlay || picks ? `<div class="home-profit-grid">${parlay}${picks}</div>` : ''}
    ${empty && !history ? `<p class="sim-card-meta">${empty}</p>` : ''}${history}`;
}

function trackResearchHtml(payload: ParlayCardsPayload | null): string {
  const block = payload?.trackResearch;
  if (!block || typeof block !== 'object') return '';
  const shapes = block.shapes || {};
  const anyPicks = TRACK_SHAPE_ORDER.some(shapeId => Array.isArray(shapes[shapeId]) && (shapes[shapeId]?.length || 0) > 0);
  const intro = anyPicks
    ? 'Separate from All and from parlay rankings. Quote basis: comparison. Units: 0.'
    : 'No research picks for this slate. Quote basis: comparison. Units: 0.';
  const sections = TRACK_SHAPE_ORDER.map(shapeId => trackResearchSection(block, shapeId)).join('');
  return `<div class="track-research" data-track-research="true">${dailySection(
    'Research',
    `${intro} Not placed tickets. Not verified edge. Combined prices are estimates, not an executable parlay price. ${block.screen || 'The 90% screen is the vigged implied probability of the posted price, not a true win probability.'}`,
    sections,
  )}</div>`;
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
  const record = parlayRecordForCards(modeCards);
  const twoLegCards = visibleCards.filter(card => card.legCount === 2).length;
  const averageOdds = formatAmericanOddsValue(parlayAverageOdds(visibleCards));
  const boardLabel = activePickMode === 'player' ? 'Player Prop' : 'Team';
  const boardDescription = activePickMode === 'player'
    ? 'Disciplined 2-leg slips from consensus-qualified, market-priced player props.'
    : 'Disciplined 2-leg slips from sources with proven trailing edge over market prices.';
  const generatedAt = payload?.generatedAt ? formatStart(payload.generatedAt) : 'TBD';
  const resultOptions: Array<{ key: ResultMode; label: string; description: string }> = [
    { key: 'pending', label: 'Open', description: 'Unsettled slips' },
    { key: 'all', label: 'All', description: 'Every slip' },
    { key: 'settled', label: 'Results', description: 'Settled slips' },
  ];
  const emptyModeBody = !modeCards.length && otherModeCount
    ? dailySection(
      `No ${boardLabel} Slips`,
      `${otherMode === 'team' ? 'Team' : 'Player'} mode has ${otherModeCount} slip${otherModeCount === 1 ? '' : 's'} for this date.`,
      `<div class="daily-empty"><div class="daily-empty-title">Switch to ${otherMode === 'team' ? 'Team' : 'Player'} mode for this slate</div><div class="daily-empty-sub">The parlay engine keeps Team and Player boards separate so one side cannot crowd out the other.</div></div>`,
    )
    : '';
  const noDatePayloadBody = !payload
    ? dailySection(
      'No Parlay Payload',
      'No generated parlay-card file exists for the selected date.',
      '<div class="daily-empty"><div class="daily-empty-title">No slips generated for this date</div><div class="daily-empty-sub">Pick another date or wait for the next parlay-card refresh.</div></div>',
    )
    : '';
  const activeBody = noDatePayloadBody || emptyModeBody || parlaySections(visibleCards, parlayView, payload);
  const rankingsPanel = payload ? parlayRankingsPanel(parlayRankingsForCards(parlayRankingCardsForDate(key, modeCards, payload.engineVersion), payload)) : '';
  const researchPanel = trackResearchHtml(payload);

  container.innerHTML = `<div class="daily-hero"><div class="daily-hero-row"><div><div class="daily-eyebrow">PARLAY BOARD</div><div class="daily-title">${escapeHtml(boardLabel)} Parlays</div><div class="daily-sub">${escapeHtml(dateLabel(key, true))} | ${escapeHtml(boardDescription)}</div></div><div class="daily-clock-wrap"><div class="daily-clock-label">SLATE</div><div class="daily-clock">${escapeHtml(key)}</div><div class="daily-countdown">Updated ${escapeHtml(generatedAt)}</div></div></div></div>
    <div class="daily-stats-strip">
      <div class="daily-stat"><div class="daily-stat-val accent">${twoLegCards}</div><div class="daily-stat-label">Shown 2-Leg Slips</div></div>
      <div class="daily-stat"><div class="daily-stat-val">${visibleCards.length}</div><div class="daily-stat-label">Shown Slips</div></div>
      <div class="daily-stat"><div class="daily-stat-val accent3">${escapeHtml(averageOdds)}</div><div class="daily-stat-label">Shown Avg Odds</div></div>
      <div class="daily-stat"><div class="daily-stat-val neutral">${escapeHtml(parlayRecordText(record))}</div><div class="daily-stat-label">Card Record</div></div>
      <div class="daily-stat"><div class="daily-stat-val">${teamCardCount}/${playerCardCount}</div><div class="daily-stat-label">Team / Player</div></div>
    </div>
    <div class="daily-view-shell">
      <div class="daily-view-copy"><div class="daily-view-eyebrow">FILTER PARLAYS</div><div class="daily-view-title">${escapeHtml(activeView.label)}</div><div class="daily-view-description">Records count each whole parlay slip once; leg results only decide whether the card wins, loses, pushes, or stays open.</div></div>
      <div class="daily-view-nav" role="tablist" aria-label="Parlay board filters">${viewOptions.map(option => `<button class="daily-view-tab ${parlayView === option.key ? 'active' : ''}" type="button" role="tab" aria-selected="${parlayView === option.key}" onclick="setParlayView(${escapeHtml(JSON.stringify(option.key))})"><span class="daily-view-tab-count">${option.count}</span><span class="daily-view-tab-label">${option.label}</span><span class="daily-view-tab-desc">${option.description}</span></button>`).join('')}</div>
      <div class="daily-controls-row">
        ${inlineDatePickerHtml('parlay', parlayCalendarOpen, 'Parlay Date')}
        <label class="daily-view-select-wrap"><span>Parlay filter</span><select class="daily-view-select" onchange="setParlayView(this.value)">${viewOptions.map(option => `<option value="${escapeHtml(option.key)}" ${parlayView === option.key ? 'selected' : ''}>${escapeHtml(option.label)} (${option.count})</option>`).join('')}</select></label>
        <div class="daily-sort-control" role="group" aria-label="Parlay result filter">${resultOptions.map(option => `<button type="button" class="${parlayResultMode === option.key ? 'active' : ''}" onclick="setParlayResultMode('${option.key}')"><span>${escapeHtml(option.label)}</span><small>${escapeHtml(option.description)}</small></button>`).join('')}</div>
      </div>
    </div>
    <div class="daily-active-content">${activeBody}${rankingsPanel}${researchPanel}</div>
    <div class="daily-disclaimer"><strong>Parlay tracking, not a forced ticket.</strong> Odds are multiplied from individual American prices, hit probability is anchored to market-implied leg probabilities plus each source's proven trailing edge, and every generated slip is tracked at 1u as one card for rankings.</div>`;
  bindInlineDatePicker('parlay');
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

function findEspnGame(pick: Pick, events: unknown[]): Record<string, unknown> | null {
  return findEspnEventForPick(pick, events)?.game || null;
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
  const score = hasScore ? `${teamCode(away)} ${awayScore} - ${teamCode(home)} ${homeScore}` : '';
  const startTime = String(game.date || event.date || '');
  const tone: HomeScoreInfo['tone'] = delayed ? 'delayed' : final ? 'final' : live ? 'live' : 'pregame';
  const text = delayed
    ? detail || 'Delayed'
    : final ? score ? `Final | ${score}` : 'Final'
      : live ? score ? `${score} | ${detail || 'Live'}` : detail || 'Live'
        : startTime ? `Starts ${formatStart(startTime)}` : detail || 'Scheduled';
  return { eventId: String(event.id || ''), sport, tone, text, startTime };
}

function homeScoreChipHtml(info: HomeScoreInfo | undefined, fallbackStart: unknown, gameLabel: string): string {
  if (!info) {
    return fallbackStart ? `<span class="home-score-chip pregame">${escapeHtml(`Starts ${formatStart(fallbackStart)}`)}</span>` : '';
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
  setRefreshStatus('Checking for fresh picks and final scores...');
  const button = document.getElementById('refresh-btn') as HTMLButtonElement | null;
  if (button) button.disabled = true;
  try {
    void refreshSimulatorResearch();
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
      ? `Couldn’t load fresh picks — showing saved data for ${dateLabel(status.date)}`
      : 'Couldn’t load picks. Use Refresh to try again.', 'error');
    return;
  }
  const syncStatus = document.getElementById('sync-status');
  if (!syncStatus) return;
  const base = status.updatedAt
    ? `Picks updated ${updatedAgoLabel(status.updatedAt)}${status.runTime ? ` • ${status.runTime}` : ''}`
    : 'Latest pick update time unavailable';
  syncStatus.classList.remove('ok', 'error');
  syncStatus.textContent = isPickHistoryIncomplete()
    ? `${base} • incomplete history — Refresh to retry`
    : isPickHistoryLoading() ? `${base} • loading records` : base;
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
      ? 'Find a player, prop, matchup, or source in the selected date’s open props...'
      : 'Find a team, matchup, or source in the selected date’s open picks...';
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
  const button = document.getElementById('scraped-mode-toggle');
  const label = document.getElementById('scraped-mode-label');
  if (button) {
    button.setAttribute('aria-pressed', hidden ? 'true' : 'false');
    button.setAttribute(
      'title',
      hidden ? 'Scraped feed picks hidden — click to show' : 'Hide picks from scraped tipster feeds',
    );
  }
  if (label) label.textContent = hidden ? 'FEEDS OFF' : 'FEEDS ON';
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
  const button = document.getElementById('tennis-mode-toggle');
  const label = document.getElementById('tennis-mode-label');
  if (button) {
    button.setAttribute('aria-pressed', hidden ? 'true' : 'false');
    button.setAttribute(
      'title',
      hidden ? 'Tennis picks hidden — click to show' : 'Hide tennis picks from the board and rankings',
    );
  }
  if (label) label.textContent = hidden ? 'NO TENNIS' : 'TENNIS';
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
  const triggerValue = document.getElementById('home-date-trigger-value');
  const triggerMeta = document.getElementById('home-date-trigger-meta');
  if (triggerValue) triggerValue.textContent = dateLabel(selectedDate, true);
  if (triggerMeta) triggerMeta.textContent = 'Today | CT';
  void refreshSimulatorResearch();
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
