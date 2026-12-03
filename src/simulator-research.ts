export interface SimulatorPick {
  date: string;
  category: 'prop' | 'spread' | 'nfl_spread';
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
}

export interface SimulatorLedger {
  imported_at: string;
  picks: SimulatorPick[];
}

export function simulatorSport(pick: SimulatorPick): string {
  return pick.category === 'nfl_spread' ? 'NFL' : 'NBA';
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
