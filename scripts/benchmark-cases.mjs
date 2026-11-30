export const chatChecks = [
  ['arithmetic', 'What is 17 plus 25? Reply with only the number.', /^42$/i],
  ['extraction', 'From "Order ID: ZK-482; status: shipped", return only the order ID.', /^ZK-482$/i],
  ['geography', 'What is the capital of France? Reply with the city only.', /^Paris$/i],
  ['classification', 'Is a refund request about Billing or Account access? Reply with only the category.', /^Billing$/i],
  ['sequence', 'What comes next: 2, 4, 8, 16? Reply with only the number.', /^32$/i],
  ['literal', 'Write only the letters MAP in reverse order.', /^PAM$/i],
  ['conversion', 'How many centimeters are in one meter? Reply with only the number.', /^100$/i],
  ['sentiment', 'Classify "I loved it" as positive or negative. Reply with one word.', /^positive$/i],
]

export const chatWorkloads = [
  'In 120 words, explain to a beginner how a browser can use a GPU to run an AI model.',
  'Write a 120-word scene about a lighthouse keeper on the Pacific coast during the first storm of the year.',
  'Explain in 120 words how a local cache makes an application faster on later visits. Include an everyday example.',
]

export const choices = [
  { label: 'Billing', description: 'Invoices, prices, payments, charges, or refunds.' },
  { label: 'Account access', description: 'Sign-in, credentials, password resets, account lockouts, or multi-factor authentication.' },
  { label: 'Technical issue', description: 'A bug in a feature, a crash, upload problem, or incorrect behavior.' },
]

export const supportCases = [
  ['I was charged twice for the same renewal.', 'Billing'],
  ['The invoice lists the wrong tax amount.', 'Billing'],
  ['My refund has not reached my credit card.', 'Billing'],
  ['Can I move my payment date to the 15th?', 'Billing'],
  ['We canceled in May but got billed again in June.', 'Billing'],
  ['I need an itemized receipt for our last payment.', 'Billing'],
  ['Our nonprofit discount disappeared from this bill.', 'Billing'],
  ['Which card did you charge for the yearly plan?', 'Billing'],
  ['The password reset email never arrives.', 'Account access'],
  ['My account is locked after three login attempts.', 'Account access'],
  ['I replaced my phone and lost access to my authenticator codes.', 'Account access'],
  ['I signed up with the wrong email and cannot verify it.', 'Account access'],
  ['My backup sign-in codes have all been used.', 'Account access'],
  ['The sign-in page says my username is unknown.', 'Account access'],
  ['I forgot my password and need to get back into my workspace.', 'Account access'],
  ['Can support restore access for a teammate who left and returned?', 'Account access'],
  ['The CSV export crashes after I click Download.', 'Technical issue'],
  ['Uploading a JPEG freezes the project editor.', 'Technical issue'],
  ['A saved draft disappears when I reopen the browser tab.', 'Technical issue'],
  ['Search ignores the date filter and shows the wrong results.', 'Technical issue'],
  ['The app opens a blank screen when I click Settings.', 'Technical issue'],
  ['The dashboard shows yesterday’s values after a successful refresh.', 'Technical issue'],
  ['The new version fails to save footnotes in exported PDFs.', 'Technical issue'],
  ['Keyboard navigation skips the last row in the table.', 'Technical issue'],
]

export const imagePrompts = [
  'A red lighthouse on a rocky Pacific coast at sunrise, documentary photograph',
  'A passenger ferry approaching Vancouver under overcast skies, editorial photograph',
  'A blue ceramic mug on a wooden desk beside an open book, soft window light',
  'A snowy mountain trail at dawn, evergreen trees and a clear sky',
  'A quiet public library, tall windows and rows of wooden shelves, film photography',
]
