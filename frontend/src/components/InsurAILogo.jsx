export default function InsurAILogo({ size = 40, className = '' }) {
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" role="img" aria-label="InsurAI logo" className={className} style={{ flex: 'none' }}>
      <rect x="0.75" y="0.75" width="38.5" height="38.5" rx="10" fill="#0F2040" stroke="#5B6170" strokeWidth="1.5" />
      <path d="M20 11.5l7.2 2.6v5.6c0 4.6-3 8.1-7.2 9.6-4.2-1.5-7.2-5-7.2-9.6v-5.6z" fill="#C9A84C" />
      <text x="20" y="23.2" textAnchor="middle" fontFamily="IBM Plex Sans, Arial, sans-serif" fontSize="7" fontWeight="700" fill="#0F2040">AI</text>
    </svg>
  )
}
