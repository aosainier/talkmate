export { parseBlocks } from '../src/views/talkmate/formatMessage'

// Keep visitor input as plain text, even if it includes a URL.
export const parseUserLinks = (text) => [{ text }]
