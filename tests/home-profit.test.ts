import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { loadAllData } from '../src/data.ts';

test('Home mirrors only the selected date’s multiplier and research picks under Simulator', async t => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  assert.match(html, /id="simulator-research"[^>]*><\/section>\s*<section id="home-profit-desk"/);

  const section = { hidden: true, innerHTML: '' };
  const ui = {} as { switchTab: (tab: string) => void };
  const button = {
    dataset: { date: '2026-12-14' },
    click() {},
    addEventListener(_event: string, handler: () => void) { this.click = handler; },
  };
  const calendar = {
    classList: { toggle() {} },
    querySelectorAll: (selector: string) => selector === '[data-date]' ? [button] : [],
  };
  Object.assign(globalThis, {
    window: ui,
    document: {
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: () => [],
      getElementById: (id: string) => id === 'home-profit-desk' ? section : id === 'home-date-popover' ? calendar : null,
    },
  });
  t.after(() => {
    Reflect.deleteProperty(globalThis, 'window');
    Reflect.deleteProperty(globalThis, 'document');
  });

  const date = button.dataset.date;
  const shapes = {
    multiplier_parlay: [{ combinedDecimalOdds: 2.5, legs: [
      { pick: 'First leg', sport: 'NBA', oddsAmerican: -200 },
      { pick: 'Second leg', sport: 'NFL', oddsAmerican: -150 },
    ] }],
    favorite_parlay: [{ legs: [{ pick: 'Unrelated parlay' }] }],
  };
  const history: unknown[] = [];
  const rows = [{ pick: 'First single', oddsAmerican: 115 }, { pick: 'Second single', oddsAmerican: -120 }];
  t.mock.method(globalThis, 'fetch', async (path: string) => {
    if (path === './data/parlay_cards/latest.json') return Response.json({ date, trackResearch: { shapes }, researchHistory: history });
    if (path === './data/profit_desk/latest.json') return Response.json({
      date, desk_research_shortlist: { rows }, desk_research_shortlist_props: { rows: [{ pick: 'Unrelated prop' }] },
    });
    return new Response(null, { status: 404 });
  });
  await import('../src/main.ts');
  await loadAllData({ includeHistory: false });
  ui.switchTab('home');
  button.click();
  assert.equal(section.hidden, false);
  for (const text of ['Parlay of the day', 'about +150', '2.50 times your stake', 'First leg', 'Second leg',
    'Picks worth a look', 'First single', 'Second single', '+115', 'No money on']) {
    assert.ok(section.innerHTML.includes(text), text);
  }
  assert.doesNotMatch(section.innerHTML, /Unrelated/);

  shapes.multiplier_parlay = [];
  await loadAllData({ includeHistory: false });
  ui.switchTab('home');
  assert.match(section.innerHTML, /First single/);
  assert.doesNotMatch(section.innerHTML, /First leg/);

  history.push({
    kind: 'multiplier', publishedAt: '2026-12-14T18:00:00Z', result: 'loss', legResults: ['loss', 'win'],
    selection: { combinedDecimalOdds: 2.6, legs: [
      { pick: 'Original <leg>', oddsAmerican: -115 }, { pick: 'Second leg', oddsAmerican: -235 },
    ] },
  });
  await loadAllData({ includeHistory: false });
  ui.switchTab('home');
  assert.match(section.innerHTML, /Original &lt;leg&gt; -115 \(lost\); Second leg -235 \(won\)<span>Parlay, posted/);
  assert.match(section.innerHTML, /class="negative">Lost</);

  button.dataset.date = '2026-12-15';
  button.click();
  assert.equal(section.hidden, true);
  assert.doesNotMatch(section.innerHTML, /First single|First leg|posted for this day/);
});
