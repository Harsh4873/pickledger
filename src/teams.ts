// Team directory for logos, colors and names on pick cards. Logos and
// headshots load from ESPN's image CDN, the same images the Simulator site
// shows; anything that fails to load falls back to the team's initials.

export interface TeamInfo {
  sport: string;
  abbr: string;
  name: string;
  nickname: string;
  color: string;
  alternateColor: string;
  logo: string | null;
}

type Row = [abbr: string, name: string, nickname: string, color: string, alternate: string, aliases?: string[]];

const ESPN = 'https://a.espncdn.com/';

const LOGO_PATHS: Record<string, string> = {
  NBA: 'i/teamlogos/nba/500/scoreboard/',
  NHL: 'i/teamlogos/nhl/500/scoreboard/',
  NFL: 'i/teamlogos/nfl/500/scoreboard/',
  MLB: 'i/teamlogos/mlb/500/scoreboard/',
  WNBA: 'i/teamlogos/wnba/500/',
};

const HEADSHOT_PATHS: Record<string, string> = {
  NBA: 'i/headshots/nba/players/full/',
  WNBA: 'i/headshots/wnba/players/full/',
  NHL: 'i/headshots/nhl/players/full/',
  NFL: 'i/headshots/nfl/players/full/',
  MLB: 'i/headshots/mlb/players/full/',
  CFB: 'i/headshots/college-football/players/full/',
};

const TABLE: Record<string, Row[]> = {
  NBA: [
    ["ATL", "Atlanta Hawks", "Hawks", "#e03a3e", ""],
    ["BOS", "Boston Celtics", "Celtics", "#007a33", ""],
    ["BKN", "Brooklyn Nets", "Nets", "#000000", "#ffffff", ["BRK", "BKN"]],
    ["CHA", "Charlotte Hornets", "Hornets", "#008ca8", "#1d1060", ["CHO"]],
    ["CHI", "Chicago Bulls", "Bulls", "#ce1141", "#000000"],
    ["CLE", "Cleveland Cavaliers", "Cavaliers", "#860038", "#bc945c"],
    ["DAL", "Dallas Mavericks", "Mavericks", "#0064b1", "#bbc4ca"],
    ["DEN", "Denver Nuggets", "Nuggets", "#0e2240", "#fec524"],
    ["DET", "Detroit Pistons", "Pistons", "#1d428a", "#c8102e"],
    ["GS", "Golden State Warriors", "Warriors", "#fdb927", "#1d428a", ["GSW"]],
    ["HOU", "Houston Rockets", "Rockets", "#ce0e2d", "#000000"],
    ["IND", "Indiana Pacers", "Pacers", "#0c2340", "#ffd520"],
    ["LAC", "LA Clippers", "Clippers", "#12173f", "#c8102e", ["Los Angeles Clippers"]],
    ["LAL", "Los Angeles Lakers", "Lakers", "#552583", "#fdb927"],
    ["MEM", "Memphis Grizzlies", "Grizzlies", "#5d76a9", ""],
    ["MIA", "Miami Heat", "Heat", "#98002e", "#000000"],
    ["MIL", "Milwaukee Bucks", "Bucks", "#00471b", "#eee1c6"],
    ["MIN", "Minnesota Timberwolves", "Timberwolves", "#266092", "#79bc43"],
    ["NO", "New Orleans Pelicans", "Pelicans", "#0a2240", "#b4975a", ["NOP"]],
    ["NY", "New York Knicks", "Knicks", "#1d428a", "#f58426", ["NYK"]],
    ["OKC", "Oklahoma City Thunder", "Thunder", "#007ac1", "#ef3b24"],
    ["ORL", "Orlando Magic", "Magic", "#0150b5", "#9ca0a3"],
    ["PHI", "Philadelphia 76ers", "76ers", "#1d428a", "#e01234"],
    ["PHX", "Phoenix Suns", "Suns", "#29127a", "#e56020", ["PHO"]],
    ["POR", "Portland Trail Blazers", "Trail Blazers", "#e03a3e", "#000000"],
    ["SAC", "Sacramento Kings", "Kings", "#5a2d81", "#6a7a82"],
    ["SA", "San Antonio Spurs", "Spurs", "#8a8d8f", "", ["SAS"]],
    ["TOR", "Toronto Raptors", "Raptors", "#d91244", "#000000"],
    ["UTAH", "Utah Jazz", "Jazz", "#4e008e", "#79a3dc", ["UTA"]],
    ["WSH", "Washington Wizards", "Wizards", "#e31837", "#002b5c", ["WAS"]],
  ],
  NHL: [
    ["ANA", "Anaheim Ducks", "Ducks", "#fc4c02", "#000000"],
    ["BOS", "Boston Bruins", "Bruins", "#231f20", "#fdb71a"],
    ["BUF", "Buffalo Sabres", "Sabres", "#00468b", "#fdb71a"],
    ["CAR", "Carolina Hurricanes", "Hurricanes", "#e30426", "#000000"],
    ["CBJ", "Columbus Blue Jackets", "Blue Jackets", "#002d62", "#e31937"],
    ["CGY", "Calgary Flames", "Flames", "#dd1a32", "#000000"],
    ["CHI", "Chicago Blackhawks", "Blackhawks", "#e31937", "#000000"],
    ["COL", "Colorado Avalanche", "Avalanche", "#6f263d", ""],
    ["DAL", "Dallas Stars", "Stars", "#20864c", "#000000"],
    ["DET", "Detroit Red Wings", "Red Wings", "#e30526", "#ffffff"],
    ["EDM", "Edmonton Oilers", "Oilers", "#00205b", "#ff4c00"],
    ["FLA", "Florida Panthers", "Panthers", "#e51937", "#002d62"],
    ["LA", "Los Angeles Kings", "Kings", "#121212", "#a2aaad", ["LAK"]],
    ["MIN", "Minnesota Wild", "Wild", "#124734", "#ae122a"],
    ["MTL", "Montreal Canadiens", "Canadiens", "#c41230", "#013a81", ["Montr\u00e9al Canadiens"]],
    ["NJ", "New Jersey Devils", "Devils", "#e30b2b", "#000000", ["NJD"]],
    ["NSH", "Nashville Predators", "Predators", "#fdba31", "#002d62"],
    ["NYI", "New York Islanders", "Islanders", "#00529b", "#f47d31"],
    ["NYR", "New York Rangers", "Rangers", "#0056ae", "#e51937"],
    ["OTT", "Ottawa Senators", "Senators", "#dd1a32", "#b79257"],
    ["PHI", "Philadelphia Flyers", "Flyers", "#fe5823", "#000000"],
    ["PIT", "Pittsburgh Penguins", "Penguins", "#000000", "#fdb71a"],
    ["SEA", "Seattle Kraken", "Kraken", "#000d33", "#a3dce4"],
    ["SJ", "San Jose Sharks", "Sharks", "#00788a", "#070707", ["SJS"]],
    ["STL", "St. Louis Blues", "Blues", "#0070b9", "#fdb71a"],
    ["TB", "Tampa Bay Lightning", "Lightning", "#003e7e", "#ffffff", ["TBL"]],
    ["TOR", "Toronto Maple Leafs", "Maple Leafs", "#003e7e", "#ffffff"],
    ["UTA", "Utah Mammoth", "Mammoth", "#000000", "#7ab2e1", ["Utah Hockey Club", "UTAH"]],
    ["VAN", "Vancouver Canucks", "Canucks", "#003e7e", "#008752"],
    ["VGK", "Vegas Golden Knights", "Golden Knights", "#344043", "#b4975a"],
    ["WPG", "Winnipeg Jets", "Jets", "#002d62", "#c41230"],
    ["WSH", "Washington Capitals", "Capitals", "#d71830", "#0b1f41", ["WAS"]],
  ],
  NFL: [
    ["ARI", "Arizona Cardinals", "Cardinals", "#97233f", ""],
    ["ATL", "Atlanta Falcons", "Falcons", "#a71930", "#000000"],
    ["BAL", "Baltimore Ravens", "Ravens", "#29126f", "#000000"],
    ["BUF", "Buffalo Bills", "Bills", "#00338d", "#d50a0a"],
    ["CAR", "Carolina Panthers", "Panthers", "#0085ca", "#000000"],
    ["CHI", "Chicago Bears", "Bears", "#0b1c3a", "#e64100"],
    ["CIN", "Cincinnati Bengals", "Bengals", "#fb4f14", "#000000"],
    ["CLE", "Cleveland Browns", "Browns", "#472a08", "#ff3c00"],
    ["DAL", "Dallas Cowboys", "Cowboys", "#003594", ""],
    ["DEN", "Denver Broncos", "Broncos", "#0a2343", "#fc4c02"],
    ["DET", "Detroit Lions", "Lions", "#0076b6", "#bbbbbb"],
    ["GB", "Green Bay Packers", "Packers", "#204e32", "#ffb612"],
    ["HOU", "Houston Texans", "Texans", "#021018", "#eb0028"],
    ["IND", "Indianapolis Colts", "Colts", "#003b75", "#ffffff"],
    ["JAX", "Jacksonville Jaguars", "Jaguars", "#007487", "#d7a22a", ["JAC"]],
    ["KC", "Kansas City Chiefs", "Chiefs", "#e31837", "#ffb612"],
    ["LAC", "Los Angeles Chargers", "Chargers", "#0080c6", "#ffc20e"],
    ["LAR", "Los Angeles Rams", "Rams", "#003594", "#ffd100", ["LA"]],
    ["LV", "Las Vegas Raiders", "Raiders", "#000000", "#a5acaf"],
    ["MIA", "Miami Dolphins", "Dolphins", "#008e97", "#fc4c02"],
    ["MIN", "Minnesota Vikings", "Vikings", "#4f2683", "#ffc62f"],
    ["NE", "New England Patriots", "Patriots", "#002a5c", "#c60c30"],
    ["NO", "New Orleans Saints", "Saints", "#d3bc8d", "#000000"],
    ["NYG", "New York Giants", "Giants", "#003c7f", "#c9243f"],
    ["NYJ", "New York Jets", "Jets", "#115740", "#ffffff"],
    ["PHI", "Philadelphia Eagles", "Eagles", "#06424d", "#000000"],
    ["PIT", "Pittsburgh Steelers", "Steelers", "#000000", "#ffb612"],
    ["SEA", "Seattle Seahawks", "Seahawks", "#002a5c", "#69be28"],
    ["SF", "San Francisco 49ers", "49ers", "#aa0000", "#b3995d"],
    ["TB", "Tampa Bay Buccaneers", "Buccaneers", "#bd1c36", "#3e3a35"],
    ["TEN", "Tennessee Titans", "Titans", "#4495d2", "#001532"],
    ["WSH", "Washington Commanders", "Commanders", "#5a1414", "#ffb612", ["WAS"]],
  ],
  MLB: [
    ["ARI", "Arizona Diamondbacks", "Diamondbacks", "#a71930", ""],
    ["ATL", "Atlanta Braves", "Braves", "#ce1141", ""],
    ["BAL", "Baltimore Orioles", "Orioles", "#df4601", ""],
    ["BOS", "Boston Red Sox", "Red Sox", "#bd3039", ""],
    ["CHC", "Chicago Cubs", "Cubs", "#0e3386", ""],
    ["CHW", "Chicago White Sox", "White Sox", "#27251f", "", ["CWS"]],
    ["CIN", "Cincinnati Reds", "Reds", "#c6011f", ""],
    ["CLE", "Cleveland Guardians", "Guardians", "#00385d", ""],
    ["COL", "Colorado Rockies", "Rockies", "#333366", ""],
    ["DET", "Detroit Tigers", "Tigers", "#0c2340", ""],
    ["HOU", "Houston Astros", "Astros", "#eb6e1f", ""],
    ["KC", "Kansas City Royals", "Royals", "#004687", "", ["KCR"]],
    ["LAA", "Los Angeles Angels", "Angels", "#ba0021", ""],
    ["LAD", "Los Angeles Dodgers", "Dodgers", "#005a9c", ""],
    ["MIA", "Miami Marlins", "Marlins", "#00a3e0", ""],
    ["MIL", "Milwaukee Brewers", "Brewers", "#12284b", ""],
    ["MIN", "Minnesota Twins", "Twins", "#002b5c", ""],
    ["NYM", "New York Mets", "Mets", "#002d72", ""],
    ["NYY", "New York Yankees", "Yankees", "#003087", ""],
    ["ATH", "Athletics", "Athletics", "#003831", "", ["OAK", "Oakland Athletics", "A's"]],
    ["PHI", "Philadelphia Phillies", "Phillies", "#e81828", ""],
    ["PIT", "Pittsburgh Pirates", "Pirates", "#fdb827", ""],
    ["SD", "San Diego Padres", "Padres", "#2f241d", "", ["SDP"]],
    ["SF", "San Francisco Giants", "Giants", "#fd5a1e", "", ["SFG"]],
    ["SEA", "Seattle Mariners", "Mariners", "#0c2c56", ""],
    ["STL", "St. Louis Cardinals", "Cardinals", "#c41e3a", ""],
    ["TB", "Tampa Bay Rays", "Rays", "#092c5c", "", ["TBR"]],
    ["TEX", "Texas Rangers", "Rangers", "#003278", ""],
    ["TOR", "Toronto Blue Jays", "Blue Jays", "#134a8e", ""],
    ["WSH", "Washington Nationals", "Nationals", "#ab0003", "", ["WSN", "WAS"]],
  ],
  WNBA: [
    ["ATL", "Atlanta Dream", "Dream", "#e31837", ""],
    ["CHI", "Chicago Sky", "Sky", "#418fde", ""],
    ["CONN", "Connecticut Sun", "Sun", "#f05023", "", ["CON"]],
    ["DAL", "Dallas Wings", "Wings", "#0c2340", ""],
    ["GS", "Golden State Valkyries", "Valkyries", "#4a2c80", "", ["GSV"]],
    ["IND", "Indiana Fever", "Fever", "#002d62", ""],
    ["LV", "Las Vegas Aces", "Aces", "#a7a8aa", "", ["LVA"]],
    ["LA", "Los Angeles Sparks", "Sparks", "#552583", "", ["LAS"]],
    ["MIN", "Minnesota Lynx", "Lynx", "#236192", ""],
    ["NY", "New York Liberty", "Liberty", "#86cebc", "", ["NYL"]],
    ["PHX", "Phoenix Mercury", "Mercury", "#cb6015", ""],
    ["POR", "Portland Fire", "Fire", "#c8102e", ""],
    ["SEA", "Seattle Storm", "Storm", "#2c5235", ""],
    ["TOR", "Toronto Tempo", "Tempo", "#a6192e", ""],
    ["WSH", "Washington Mystics", "Mystics", "#c8102e", "", ["WAS"]],
  ],
};

const SPORT_ALIASES: Record<string, string> = { 'NBA SUMMER': 'NBA' };

const BY_SPORT = new Map<string, { teams: TeamInfo[]; keys: Map<string, TeamInfo> }>();

function normalizeKey(value: string): string {
  return value
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
}

function directory(sport: string): { teams: TeamInfo[]; keys: Map<string, TeamInfo> } | null {
  const key = SPORT_ALIASES[sport] || sport;
  const cached = BY_SPORT.get(key);
  if (cached) return cached;
  const rows = TABLE[key];
  if (!rows) return null;
  const teams: TeamInfo[] = rows.map(([abbr, name, nickname, color, alternate]) => ({
    sport: key,
    abbr,
    name,
    nickname,
    color,
    alternateColor: alternate,
    logo: LOGO_PATHS[key] ? `${ESPN}${LOGO_PATHS[key]}${abbr.toLowerCase()}.png` : null,
  }));
  const keys = new Map<string, TeamInfo>();
  rows.forEach(([abbr, name, nickname, , , aliases], index) => {
    const team = teams[index];
    [name, nickname, abbr, ...(aliases || [])].forEach(alias => {
      const normalized = normalizeKey(alias);
      if (normalized && !keys.has(normalized)) keys.set(normalized, team);
    });
    const city = normalizeKey(name.slice(0, name.length - nickname.length));
    if (city && !keys.has(city)) keys.set(city, team);
  });
  const entry = { teams, keys };
  BY_SPORT.set(key, entry);
  return entry;
}

/** Look up one team by its full name, nickname, city or abbreviation. */
export function findTeam(sport: string, label: unknown): TeamInfo | null {
  const text = typeof label === 'string' ? label.trim() : '';
  if (!text) return null;
  const dir = directory(String(sport || '').toUpperCase());
  if (!dir) return null;
  return dir.keys.get(normalizeKey(text)) ?? null;
}

/** Split "Away @ Home" or "Away vs Home" into its two names. */
export function splitMatchup(matchup: unknown): [string, string] | null {
  const text = typeof matchup === 'string' ? matchup.replace(/\s*\([^)]*\)\s*$/, '').trim() : '';
  const match = text.match(/^(.+?)\s+(?:@|at|vs\.?|v)\s+(.+)$/i);
  return match ? [match[1].trim(), match[2].trim()] : null;
}

export interface GameTeams {
  away: TeamInfo | null;
  home: TeamInfo | null;
  awayLabel: string;
  homeLabel: string;
}

/** The two sides of a pick's game, from its team fields or its matchup text. */
export function gameTeams(pick: Record<string, unknown>): GameTeams | null {
  const sport = String(pick.sport || '').toUpperCase();
  let awayLabel = String(pick.away_team || pick.away || pick.away_abbrev || '').trim();
  let homeLabel = String(pick.home_team || pick.home || pick.home_abbrev || '').trim();
  if (!awayLabel || !homeLabel) {
    const split = splitMatchup(pick.matchup || pick.game);
    if (split) [awayLabel, homeLabel] = split;
  }
  if (!awayLabel || !homeLabel) return null;
  return { away: findTeam(sport, awayLabel), home: findTeam(sport, homeLabel), awayLabel, homeLabel };
}

/**
 * The team a pick backs, when its text names one. Totals and props that
 * name no team return null. Only the two teams in the game are considered
 * when the game is known, so "Kings" never resolves to the wrong league.
 */
export function pickedTeam(pick: Record<string, unknown>): TeamInfo | null {
  const sport = String(pick.sport || '').toUpperCase();
  const dir = directory(sport);
  if (!dir) return null;
  const explicit = findTeam(sport, pick.team);
  if (explicit) return explicit;
  const text = normalizeKey(String(pick.tip || pick.pick || '').replace(/\([^)]*@[^)]*\)/g, ' '));
  if (!text || /^(over|under|o|u)\b/.test(text)) return null;
  const game = gameTeams(pick);
  const candidates = game && (game.away || game.home)
    ? [game.away, game.home].filter((team): team is TeamInfo => Boolean(team))
    : dir.teams;
  const padded = ` ${text} `;
  let best: { team: TeamInfo; index: number; length: number } | null = null;
  candidates.forEach(team => {
    const index = dir.teams.indexOf(team);
    const rows = TABLE[team.sport][index];
    const aliases = [team.name, team.nickname, team.abbr, ...(rows[5] || [])];
    aliases.forEach(alias => {
      const key = normalizeKey(alias);
      if (!key) return;
      const at = padded.indexOf(` ${key} `);
      if (at < 0) return;
      if (!best || at < best.index || (at === best.index && key.length > best.length)) {
        best = { team, index: at, length: key.length };
      }
    });
  });
  return (best as { team: TeamInfo } | null)?.team ?? null;
}

export function teamInitials(label: string): string {
  const words = label.replace(/[^A-Za-z0-9 ]+/g, ' ').trim().split(/\s+/).filter(Boolean);
  if (!words.length) return '?';
  if (words.length === 1) return words[0].slice(0, 3).toUpperCase();
  return words.slice(0, 2).map(word => word[0]).join('').toUpperCase();
}

/** ESPN headshot for a numeric athlete id, or null when the sport or id is unknown. */
export function headshotUrl(sport: string, playerId: unknown): string | null {
  const id = String(playerId ?? '').trim();
  const path = HEADSHOT_PATHS[SPORT_ALIASES[sport] || sport];
  if (!path || !/^\d+$/.test(id)) return null;
  return `${ESPN}${path}${id}.png`;
}

type Rgb = [number, number, number];

function rgbOf(hex: string): Rgb {
  return [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)) as Rgb;
}

function channel(value: number): number {
  const s = value / 255;
  return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
}

function luminance([r, g, b]: Rgb): number {
  return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
}

/** A team color that stays visible as an accent in both light and dark themes. */
export function accentColor(team: TeamInfo | null): string {
  if (!team) return 'var(--accent)';
  const valid = (hex: string): boolean => /^#[0-9a-f]{6}$/i.test(hex);
  const usable = (hex: string): boolean => valid(hex) && luminance(rgbOf(hex)) >= 0.03 && luminance(rgbOf(hex)) <= 0.6;
  if (usable(team.color)) return team.color;
  if (usable(team.alternateColor)) return team.alternateColor;
  return valid(team.color) && luminance(rgbOf(team.color)) > 0.6 ? '#5a6b80' : '#7b8a9c';
}
