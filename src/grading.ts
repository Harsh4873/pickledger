// Turns a posted pick into the plain form the score grader reads.
// Scores24 writes "Chicago Bulls Handicap (+9,5)" and "Total Over (212,5)",
// with the line in brackets and a comma for the decimal point.

function decimal(raw: string): string {
  return raw.replace(',', '.').replace(/\s+/g, '');
}

export function gradeablePickText(raw: string): string {
  const text = String(raw || '')
    .replace(/\s*\([^()]*(?:@|\bvs\.?\b)[^()]*\)\s*$/i, '')
    .trim();

  const handicap = text.match(/^(.*?)\s+handicap\s*\(\s*([+-]?\s*\d+(?:[.,]\d+)?)\s*\)/i);
  if (handicap) {
    const line = Number(decimal(handicap[2]));
    // Quarter lines settle as half wins and half pushes, which the grader can't score.
    if (!Number.isFinite(line) || Math.abs(line * 4) % 2 === 1) return '';
    return `${handicap[1].trim()} ${line >= 0 ? '+' : ''}${line}`;
  }

  const total = text.match(/^(.*?)\s*\btotal\s+(over|under)\s*\(\s*(\d+(?:[.,]\d+)?)\s*\)/i);
  if (total) {
    const side = total[2].toLowerCase();
    const line = decimal(total[3]);
    const team = total[1].trim();
    return team ? `${team} team total ${side} ${line}` : `${side} ${line}`;
  }

  return text.split('(', 1)[0].trim();
}
