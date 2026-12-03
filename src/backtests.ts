import { fetchJsonWithTimeout } from './http';

type BacktestGroup = {
  model_key: string;
  market: string;
  samples: number;
  events: number;
  native_brier: number;
  market_brier: number;
  challenger_brier: number;
  challenger_picks: { wins: number; losses: number; pushes: number; picks: number; net_units: number };
};

type GradeGroup = {
  model_key: string;
  market: string;
  result_counts: Record<string, number>;
  projection_samples: number;
  projection_mae: number | null;
};

const labels: Record<string, string> = {
  h2h: 'Moneyline', spread: 'Spread', totals: 'Total', total: 'Total',
  mlb_new: 'MLB', mlb_first_five: 'MLB first five', mlb_team_total: 'MLB team total',
  mlb_inning: 'MLB inning', other: 'Unspecified',
  nfl_player_props: 'NFL props', cfb_player_props: 'CFB props',
  mlb_player_props: 'MLB props', wnba_player_props: 'WNBA props', tennis_moneyline: 'Moneyline',
};

function scoreTable(name: string, headings: string[]): HTMLTableElement {
  const table = document.createElement('table');
  table.setAttribute('aria-label', name);
  const heading = table.createTHead().insertRow();
  for (const title of headings) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = title;
    heading.append(th);
  }
  table.createTBody();
  return table;
}

function modelRow(table: HTMLTableElement, group: { model_key: string; market: string }): HTMLTableRowElement {
  const row = table.tBodies[0].insertRow();
  row.insertCell().textContent = labels[group.model_key] || group.model_key.toUpperCase();
  row.insertCell().textContent = labels[group.market] || group.market.replaceAll('_', ' ');
  return row;
}

function buildTable(groups: BacktestGroup[]): HTMLTableElement {
  const table = scoreTable('Walk-forward probability scores by model and market',
    ['Model', 'Market', 'Forecasts', 'Games', 'Native Brier', 'Market Brier', 'Challenger Brier', 'Paper W–L–P', 'Paper units']);
  for (const group of groups) {
    const row = modelRow(table, group);
    row.insertCell().textContent = group.samples.toLocaleString();
    row.insertCell().textContent = group.events.toLocaleString();
    for (const score of [group.native_brier, group.market_brier, group.challenger_brier]) {
      row.insertCell().textContent = Number.isFinite(score) ? score.toFixed(4) : '—';
    }
    const record = group.challenger_picks;
    row.insertCell().textContent = record.picks ? `${record.wins}–${record.losses}–${record.pushes}` : '—';
    row.insertCell().textContent = record.picks ? record.net_units.toFixed(2) : '—';
  }
  return table;
}

function buildGradeTable(groups: GradeGroup[]): HTMLTableElement {
  const table = scoreTable('Frozen forecast grades',
    ['Model', 'Market', 'Wins', 'Losses', 'Pushes', 'Voids', 'Pending', 'Projections graded', 'Avg. absolute error']);
  for (const group of groups) {
    const row = modelRow(table, group);
    for (const key of ['win', 'loss', 'push', 'void', 'pending']) {
      row.insertCell().textContent = (group.result_counts[key] ?? 0).toLocaleString();
    }
    row.insertCell().textContent = group.projection_samples ? group.projection_samples.toLocaleString() : '—';
    row.insertCell().textContent = group.projection_mae != null ? group.projection_mae.toFixed(2) : '—';
  }
  return table;
}

type Report<Group> = { schema_version: number; groups: Group[]; as_of?: string; forward_since?: string };

function initPanel<Group>(id: string, url: string, render: (groups: Group[]) => HTMLTableElement): void {
  const panel = document.querySelector<HTMLDetailsElement>(id);
  const status = panel?.querySelector<HTMLElement>('[role=status]');
  const results = panel?.querySelector<HTMLElement>('.backtest-scroll');
  if (!panel || !status || !results) return;
  let loading = false;
  panel.addEventListener('toggle', async () => {
    if (!panel.open || loading || results.childElementCount) return;
    loading = true;
    status.textContent = 'Loading results…';
    try {
      const report = await fetchJsonWithTimeout<Report<Group>>(url);
      if (report?.schema_version !== 1 || !Array.isArray(report.groups)) {
        status.textContent = 'Results are unavailable. Reopen this panel to retry.';
        return;
      }
      if (!report.groups.length) {
        status.textContent = 'Awaiting eligible forecasts.';
        return;
      }
      results.replaceChildren(render(report.groups));
      status.textContent = report.forward_since
        ? `Forecasts since ${report.forward_since.slice(0, 10)}`
        : `All models · Report date ${report.as_of} (UTC)`;
    } finally {
      loading = false;
    }
  });
}

export function initModelBacktests(): void {
  initPanel('#model-backtests', './data/backtests/walk_forward.json', buildTable);
  initPanel('#forecast-grades', './data/backtests/forecast_grades.json', buildGradeTable);
}
