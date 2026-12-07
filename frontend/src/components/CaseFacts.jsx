// The key facts read from the claim documents, shown at the top of Claim details
// so the operator checks the inputs against the claim in one place.
export default function CaseFacts({ caseFile }) {
  const cf = caseFile?.claim_form
  if (!cf) return null
  const facts = [
    ['Claim no.', cf.claim_no], ['Insured', cf.insured_name], ['Policy no.', cf.policy_no || caseFile.policy?.policy_no],
    ['Driver', [cf.driver_name, cf.driver_age && `${cf.driver_age} yrs`].filter(Boolean).join(', ')],
    ['Vehicle', [cf.vehicle_make, cf.vehicle_model, cf.vehicle_year_of_manufacture, cf.vehicle_reg_no].filter(Boolean).join(' · ')],
    ['Loss', [cf.date_of_loss, cf.time_of_loss, cf.accident_location].filter(Boolean).join(' · ')],
    ['Damage', cf.damage_extent],
  ].filter(([, v]) => v)
  return (
    <div className="flex flex-col gap-2" style={{ fontSize: 13.5 }}>
      <span className="eyebrow pb-2" style={{ borderBottom: '1px solid var(--ink)' }}>From the claim documents</span>
      <dl className="grid gap-x-6 sm:grid-cols-2" style={{ margin: 0 }}>
        {facts.map(([k, v]) => (
          <div key={k} className="flex justify-between gap-3 py-1.5" style={{ borderBottom: '1px solid var(--line-soft)' }}>
            <dt style={{ color: 'var(--ink-2)' }}>{k}</dt><dd style={{ margin: 0, textAlign: 'right' }}>{v}</dd>
          </div>
        ))}
      </dl>
      {cf.narrative && (
        <p style={{ margin: '4px 0 0', color: 'var(--ink)' }}><span style={{ color: 'var(--ink-2)', fontWeight: 500 }}>How it happened: </span>“{cf.narrative}”</p>
      )}
    </div>
  )
}
