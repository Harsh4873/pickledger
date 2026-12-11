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
  const parts = [`${totals.win}W–${totals.loss}L`];
  if (totals.push) parts.push(`${totals.push} push`);
  if (totals.void) parts.push(`${totals.void} void`);
  if (totals.pending) parts.push(`${totals.pending} pending`);
  parts.push(`${units >= 0 ? '+' : ''}${units.toFixed(2)}u`);
  return parts.join(' · ');
}
