// Nigerian market names shown to staff ↔ the values the fraud model was trained on.

// Cover type: staff see "Third Party" / "Comprehensive"; the model knows
// Liability / Collision / All Perils. Collision isn't sold in Nigeria, so it is
// not offered in the form.
export const COVER_TO_MODEL = { 'Third Party': 'Liability', Comprehensive: 'All Perils' }

const COVER_ALIASES = {
  liability: 'Third Party', 'third party': 'Third Party', 'third-party': 'Third Party', tp: 'Third Party',
  'all perils': 'Comprehensive', comprehensive: 'Comprehensive',
  collision: 'Collision', // older assessments only
}
export const normaliseCover = v => (v && COVER_ALIASES[String(v).trim().toLowerCase()]) || v

// Model value → what staff see, for results and saved claim details
const DISPLAY = {
  BasePolicy: { Liability: 'Third Party', 'All Perils': 'Comprehensive' },
  VehicleCategory: { Sedan: 'Saloon' },
}
export const displayValue = (feature, value) => DISPLAY[feature]?.[value] ?? value

// An assessment's outcome, read from its title ("Toyota — Refer to investigation").
// Older titles say "HIGH RISK" etc. Only the part after the dash is read, so a
// make such as "Highlander" can't be mistaken for a risk level.
export function riskOf(title = '') {
  const parts = String(title).split(' — ')
  if (parts.length < 2) return null
  const t = parts[parts.length - 1].toUpperCase()
  if (t.includes('REFER TO INVESTIGATION')) return 'HIGH'
  if (t.includes('REVIEW BEFORE PAYING')) return 'MEDIUM'
  if (t.includes('NO RED FLAGS')) return 'LOW'
  if (t.includes('LOW-MEDIUM')) return 'LOW-MEDIUM'
  if (t.includes('HIGH')) return 'HIGH'
  if (t.includes('MEDIUM')) return 'MEDIUM'
  if (t.includes('LOW')) return 'LOW'
  return null
}
