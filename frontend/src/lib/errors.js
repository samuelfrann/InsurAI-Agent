// Plain-language errors for staff. The server already sends friendly text for
// problems it catches (see backend/services/errors.py); this covers the cases
// where the server can't be reached at all or answers with an HTTP error.

/** An error whose message is already written for staff (e.g. from the server). */
export class UserFacingError extends Error {}

export function httpError(status) {
  if (status === 401) return new UserFacingError('Your session has ended. Please sign in again.')
  if (status === 429) return new UserFacingError('InsurAI is very busy right now. Please wait a minute and try again.')
  if (status >= 500) return new UserFacingError("InsurAI's assistant is temporarily unavailable. Please try again shortly.")
  return new UserFacingError('That request could not be completed. Please try again.')
}

export function friendlyMessage(err) {
  if (err instanceof UserFacingError) return err.message
  // fetch() throws TypeError when the server can't be reached
  if (err instanceof TypeError) return "Can't reach InsurAI right now. Check your connection and try again."
  return 'Something went wrong. Please try again.'
}
