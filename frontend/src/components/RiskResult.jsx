// Fraud risk result panel, shared by the Fraud tool and the Dashboard.

// Risk tones (orange scale for risk; never red/green alone)
export const RISK_TONE = {
  HIGH:         { text: 'var(--risk)',    fill: 'var(--risk-fill)', word: 'High' },
  MEDIUM:       { text: 'var(--warning)', fill: 'var(--risk-soft)', word: 'Medium' },
  'LOW-MEDIUM': { text: 'var(--ink-2)',   fill: 'var(--line-strong)', word: 'Low–medium' },
  LOW:          { text: 'var(--ok)',      fill: 'var(--ok)',        word: 'Low' },
}
// Model inputs that don't apply in Nigeria: the backend always uses its default,
// so they aren't listed as "filled with defaults".
const HIDDEN_DEFAULTS = ['DriverRating']

export const REVIEW_THRESHOLD_PCT = 20 // matches FRAUD_THRESHOLD in backend/api/fraud.py


// Plain-language names for the model's inputs (never show raw column names)
export const FEATURE_LABELS = {
  Fault: 'Who was at fault', BasePolicy: 'Cover type', VehicleCategory: 'Vehicle category',
  Month: 'Accident month', Age: 'Claimant age', DayOfWeek: 'Accident day',
  DayOfWeekClaimed: 'Day the claim was made', MonthClaimed: 'Month the claim was made',
  WeekOfMonth: 'Week of the month (accident)', WeekOfMonthClaimed: 'Week of the month (claim)',
  Make: 'Vehicle make', AgeOfPolicyHolder: 'Policyholder age', Year: 'Claim year',
  NumberOfSuppliments: 'Repair supplements', AgeOfVehicle: 'Vehicle age',
  PastNumberOfClaims: 'Past claims', VehiclePrice: 'Vehicle value band',
  Sex: 'Policyholder sex', PoliceReportFiled: 'Police report filed', MaritalStatus: 'Marital status',
  Days_Policy_Accident: 'Days between policy start and loss', Days_Policy_Claim: 'Days between policy start and claim',
  WitnessPresent: 'Independent witness', AccidentArea: 'Accident area', AgentType: 'Agent type',
  AddressChange_Claim: 'Address change before the claim', NumberOfCars: 'Cars insured',
  DriverRating: 'Driver rating', Deductible: 'Deductible',
}

/**
 * The model score card: the score, the bar and one status line (see
 * backend/services/verdict.py). The full breakdown isn't shown here; it is saved
 * in the audit trail for every scored claim. statusLine comes from the claim's verdict,
 * so this card, the verdict card and the past-assessments list always agree.
 */
export default function RiskResult({ result, statusLine }) {
  if (result.scored === false) {
    return (
      <section aria-label="Model score" style={{ border: '1px solid var(--line)', background: 'var(--surface)', padding: 'clamp(16px, 2.5vw, 24px)' }}>
        <p style={{ margin: 0, fontSize: 15 }}>{statusLine || 'Not scored yet. Upload the policy schedule to get a fraud score.'}</p>
      </section>
    )
  }
  const tone = RISK_TONE[result.risk_level] || RISK_TONE.LOW
  const pct = Number(result.probability_pct) || 0
  const filled = Math.max(0, Math.min(10, Math.round(pct / 10)))

  return (
    <section aria-label="Model score" className="flex flex-col gap-4" style={{ border: '1px solid var(--line)', background: 'var(--surface)', padding: 'clamp(16px, 2.5vw, 24px)' }}>
      <div className="flex items-baseline justify-between gap-4">
        <span className="serif" style={{ fontSize: 52, fontWeight: 500, lineHeight: 1, letterSpacing: '-0.02em' }}>{pct.toFixed(1)}%</span>
        <span className="serif" style={{ fontSize: 22, color: tone.text }}>{tone.word} risk</span>
      </div>
      <div role="img" aria-label={`${pct.toFixed(1)} percent fraud probability`} className="grid gap-[3px]" style={{ gridTemplateColumns: 'repeat(10, minmax(0, 1fr))' }}>
        {Array.from({ length: 10 }, (_, i) => (
          <span key={i} style={{ height: 8, background: i < filled ? tone.fill : 'var(--line-soft)' }} />
        ))}
      </div>
      {statusLine && <p style={{ margin: 0, fontSize: 15, lineHeight: 1.5 }}>{statusLine}</p>}
    </section>
  )
}
