import { test } from 'node:test';
import assert from 'node:assert/strict';
import { gradeablePickText } from '../src/grading';

test('Scores24 handicaps read as spreads', () => {
  assert.equal(gradeablePickText('Chicago Bulls Handicap (+9,5) (Chicago Bulls @ Orlando Magic)'), 'Chicago Bulls +9.5');
  assert.equal(gradeablePickText('Minnesota Vikings Handicap (-3,5)'), 'Minnesota Vikings -3.5');
  assert.equal(gradeablePickText('Arsenal Handicap (0)'), 'Arsenal +0');
});

test('Scores24 totals read as game or team totals', () => {
  assert.equal(gradeablePickText('Total Over (212,5) (Detroit Pistons @ Philadelphia 76ers)'), 'over 212.5');
  assert.equal(gradeablePickText('Total Under (233,5)'), 'under 233.5');
  assert.equal(gradeablePickText('Houston Rockets Total Over (114,5)'), 'Houston Rockets team total over 114.5');
});

test('quarter handicaps stay ungraded', () => {
  assert.equal(gradeablePickText('Arsenal Handicap (-0,25)'), '');
});

test('other picks keep the old trimming', () => {
  assert.equal(gradeablePickText('Bulls +8.5'), 'Bulls +8.5');
  assert.equal(gradeablePickText('Portland Trail Blazers ML (Portland Trail Blazers @ Dallas Mavericks)'), 'Portland Trail Blazers ML');
  assert.equal(gradeablePickText('Over 207.5 Points'), 'Over 207.5 Points');
});
