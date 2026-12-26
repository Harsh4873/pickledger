export interface SimulatorPick {
  date: string;
  category: 'prop' | 'spread' | 'nfl_spread' | 'nhl_spread' | 'nhl_prop' | 'cbb_spread';
  eventId: string;
  title: string;
  matchup: string;
  grade: string;
  evidence?: string;
  book: string;
  odds: number;
  modelProbability: number;
  projectionLabel: string;
  tip: string;
  posted_at: string;
  first_seen_at: string;
  source_origin: 'pregame' | 'retrospective';
  ingestion: 'pregame' | 'after_start';
  result: { outcome: 'win' | 'loss' | 'push' | 'void'; units: number; reason?: string } | null;
  settle?: { athlete_id?: string; kind?: string; side?: string; line?: number; market?: string };
}

export function isSimulatorProp(pick: Pick<SimulatorPick, 'category'>): boolean {
  return pick.category === 'prop' || pick.category === 'nhl_prop';
}

/** Net units across settled picks at Simulator's one-unit stake. */
export function simulatorUnits(picks: SimulatorPick[]): number {
  return Number(picks.reduce((sum, pick) => sum + (pick.result?.units ?? 0), 0).toFixed(2));
}

export interface SimulatorLedger {
  imported_at: string;
  picks: SimulatorPick[];
}

export function simulatorSport(pick: SimulatorPick): string {
  switch (pick.category) {
    case 'nfl_spread': return 'NFL';
    case 'nhl_spread':
    case 'nhl_prop': return 'NHL';
    case 'cbb_spread': return 'CBB';
    default: return 'NBA';
  }
}

export function simulatorRecord(picks: SimulatorPick[]): string {
  const totals = { win: 0, loss: 0, push: 0, void: 0, pending: 0 };
  let units = 0;
  for (const pick of picks) {
    totals[pick.result?.outcome ?? 'pending']++;
    units += pick.result?.units ?? 0;
  }
  const parts = [`${totals.win}\u2013${totals.loss}${totals.push ? `\u2013${totals.push}` : ''}`, `${units >= 0 ? '+' : ''}${units.toFixed(2)}u`];
  if (totals.void) parts.push(`${totals.void} void`);
  if (totals.pending) parts.push(`${totals.pending} open`);
  return parts.join(', ');
}

const GRADES: Record<string, string> = { EDGE: 'untested edge', THIN: 'small edge', TOP: 'no edge' };

/**
 * A grade says how far Simulator's chance beat the price, not whether picks like it have won, so their record goes with
 * it. Counts only picks posted before their games.
 */
export function simulatorGradeNote(grade: string, picks: SimulatorPick[]): string {
  const name = GRADES[grade.toUpperCase()] ?? grade.toLowerCase();
  const same = picks.filter(pick => pick.grade === grade && pick.source_origin === 'pregame' && pick.result);
  return `Simulator’s grade: ${name}.${same.length ? ` Picks with that grade are ${simulatorRecord(same)}.` : ''}`;
}
