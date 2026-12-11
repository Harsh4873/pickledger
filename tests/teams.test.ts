import { test } from 'node:test';
import assert from 'node:assert/strict';
import { accentColor, findTeam, gameTeams, headshotUrl, pickedTeam, splitMatchup, teamInitials } from '../src/teams';

test('team lookup takes full names, nicknames, cities and book abbreviations', () => {
  assert.equal(findTeam('NBA', 'Orlando Magic')?.abbr, 'ORL');
  assert.equal(findTeam('NBA', 'Knicks')?.abbr, 'NY');
  assert.equal(findTeam('NBA', 'GSW')?.abbr, 'GS');
  assert.equal(findTeam('NHL', 'LAK')?.name, 'Los Angeles Kings');
  assert.equal(findTeam('NHL', 'Montréal Canadiens')?.abbr, 'MTL');
  assert.equal(findTeam('NBA SUMMER', 'Celtics')?.abbr, 'BOS');
  assert.equal(findTeam('TENNIS', 'Sinner'), null);
  assert.match(findTeam('NFL', 'Jets')?.logo || '', /^https:\/\/a\.espncdn\.com\/i\/teamlogos\/nfl\/500\/scoreboard\/nyj\.png$/);
});

test('picked team comes from the selection, limited to the game when it is known', () => {
  assert.equal(pickedTeam({ sport: 'NBA', pick: 'Magic ML', matchup: 'Orlando Magic @ Miami Heat' })?.abbr, 'ORL');
  assert.equal(pickedTeam({ sport: 'NBA', pick: 'Charlotte Hornets Handicap (+8,5) (New York Knicks @ Charlotte Hornets)', away_team: 'New York Knicks', home_team: 'Charlotte Hornets' })?.abbr, 'CHA');
  assert.equal(pickedTeam({ sport: 'NHL', pick: 'LA Kings -1.5', matchup: 'Kings @ Ducks' })?.abbr, 'LA');
  assert.equal(pickedTeam({ sport: 'NHL', pick: 'ANA Ducks team total under 3.5', away_abbrev: 'LAK', home_abbrev: 'ANA' })?.abbr, 'ANA');
  assert.equal(pickedTeam({ sport: 'NBA', pick: 'Over 221.5', matchup: 'Orlando Magic @ Miami Heat' }), null);
  assert.equal(pickedTeam({ sport: 'NBA', pick: 'Utah Jazz +10.5', matchup: 'UTAH at POR' })?.abbr, 'UTAH');
});

test('matchups split on @, at and vs', () => {
  assert.deepEqual(splitMatchup('UTAH at POR'), ['UTAH', 'POR']);
  assert.deepEqual(splitMatchup('A Team vs B Team'), ['A Team', 'B Team']);
  assert.equal(splitMatchup('Solo'), null);
  const game = gameTeams({ sport: 'NBA', matchup: 'Chicago Bulls @ Orlando Magic' });
  assert.equal(game?.away?.abbr, 'CHI');
  assert.equal(game?.home?.abbr, 'ORL');
});

test('headshots need a numeric id and a known sport, and initials stay short', () => {
  assert.equal(headshotUrl('NBA', '3149673'), 'https://a.espncdn.com/i/headshots/nba/players/full/3149673.png');
  assert.equal(headshotUrl('NBA', 'abc'), null);
  assert.equal(headshotUrl('CRICKET', '1'), null);
  assert.equal(teamInitials('Pascal Siakam'), 'PS');
  assert.equal(teamInitials('UTAH'), 'UTA');
});

test('accent colors avoid near-black and near-white team colors', () => {
  assert.equal(accentColor(findTeam('NBA', 'Chicago Bulls')), '#ce1141');
  assert.notEqual(accentColor(findTeam('NBA', 'Brooklyn Nets')), '#000000');
  assert.equal(accentColor(null), 'var(--accent)');
});
