export interface UserLinkPart {
  text: string
  url?: string
}

export type InlineRun =
  | { type: 'text' | 'code' | 'bold' | 'italic'; text: string }
  | { type: 'link'; text: string; url: string }

export type TableAlignment = 'left' | 'center' | 'right'

export type MessageBlock =
  | { type: 'code'; lang: string; text: string }
  | { type: 'heading'; level: number; runs: InlineRun[] }
  | { type: 'quote'; lines: InlineRun[][] }
  | { type: 'ul'; items: InlineRun[][] }
  | { type: 'ol'; items: InlineRun[][] }
  | { type: 'table'; header: InlineRun[][]; alignments: TableAlignment[]; rows: InlineRun[][][] }
  | { type: 'paragraph'; lines: InlineRun[][] }

const USER_LINKS_RE =
  /\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()\u3000-\u303f\uff00-\uffef]+?)(?=[.,;!?]*(?:[\s<>()\u3000-\u303f\uff00-\uffef]|$))/g

const INLINE_RE =
  /\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()\u3000-\u303f\uff00-\uffef]+?)(?=[.,;!?]*(?:[\s<>()\u3000-\u303f\uff00-\uffef]|$))|`([^`\n]+)`|\*\*([^*\n]+(?:\*(?!\*)[^*\n]*)*)\*\*|\*([^*\s][^*\n]*?)\*/g

export function parseUserLinks(content: string | null | undefined): UserLinkPart[] {
  if (!content) return []
  const parts: UserLinkPart[] = []
  let offset = 0
  for (const match of content.matchAll(USER_LINKS_RE)) {
    const index = match.index ?? 0
    if (offset < index) parts.push({ text: content.slice(offset, index) })
    const url = match[2] || match[3]
    parts.push({ text: match[1] || url, url })
    offset = index + match[0].length
  }
  if (offset < content.length) parts.push({ text: content.slice(offset) })
  return parts
}

export function parseInline(text: string | null | undefined): InlineRun[] {
  if (!text) return []
  const tokens: InlineRun[] = []
  let offset = 0
  for (const match of text.matchAll(INLINE_RE)) {
    const index = match.index ?? 0
    if (offset < index) {
      tokens.push({ type: 'text', text: text.slice(offset, index) })
    }
    if (match[2] || match[3]) {
      const url = match[2] || match[3]
      tokens.push({ type: 'link', text: match[1] || url, url })
    } else if (match[4] !== undefined) {
      tokens.push({ type: 'code', text: match[4] })
    } else if (match[5] !== undefined) {
      tokens.push({ type: 'bold', text: match[5] })
    } else if (match[6] !== undefined) {
      tokens.push({ type: 'italic', text: match[6] })
    }
    offset = index + match[0].length
  }
  if (offset < text.length) {
    tokens.push({ type: 'text', text: text.slice(offset) })
  }
  return tokens
}

// 流式回复可能暂时停在 "# " 等片段上，只有能识别的块起始行才能截断段落。
const FENCE_RE = /^\s*```([A-Za-z0-9_+-]*)\s*$/
const HEADING_RE = /^\s*(#{1,4})\s+(.+?)\s*$/
const QUOTE_RE = /^\s*>\s?/
const UNORDERED_ITEM_RE = /^\s*[-*•]\s+/
const ORDERED_ITEM_RE = /^\s*\d+(?:[.)]\s+|、\s*)/
const TABLE_DELIMITER_LINE_RE = /^[\t |:-]+$/
const TABLE_DELIMITER_CELL_RE = /^:?-+:?$/

function startsBlock(line: string): boolean {
  return (
    FENCE_RE.test(line) ||
    HEADING_RE.test(line) ||
    QUOTE_RE.test(line) ||
    UNORDERED_ITEM_RE.test(line) ||
    ORDERED_ITEM_RE.test(line)
  )
}

function splitTableRow(line: string): { cells: string[]; hasSeparator: boolean } {
  const row = line.trim()
  const cells: string[] = []
  let cell = ''
  let lastSeparator = -1

  for (let index = 0; index < row.length; index++) {
    const char = row[index]
    const next = row[index + 1]
    if (char === '\\' && (next === '\\' || next === '|')) {
      cell += next === '|' ? next : char + next
      index++
    } else if (char === '|') {
      if (index > 0) cells.push(cell.trim())
      cell = ''
      lastSeparator = index
    } else {
      cell += char
    }
  }
  if (lastSeparator !== row.length - 1) cells.push(cell.trim())
  return { cells, hasSeparator: lastSeparator >= 0 }
}

function readTableHeader(
  line: string,
  delimiterLine: string | undefined
): { cells: string[]; alignments: TableAlignment[] } | null {
  if (!delimiterLine || !TABLE_DELIMITER_LINE_RE.test(delimiterLine)) return null

  const delimiter = splitTableRow(delimiterLine)
  if (!delimiter.cells.length || !delimiter.cells.every((cell) => TABLE_DELIMITER_CELL_RE.test(cell))) {
    return null
  }
  const header = splitTableRow(line)
  if ((!header.hasSeparator && !delimiter.hasSeparator) || header.cells.length !== delimiter.cells.length) {
    return null
  }

  const alignments: TableAlignment[] = delimiter.cells.map((cell) => {
    if (cell.endsWith(':')) return cell.startsWith(':') ? 'center' : 'right'
    return 'left'
  })
  return { cells: header.cells, alignments }
}

export function parseBlocks(content: string | null | undefined): MessageBlock[] {
  if (!content) return []
  const lines = String(content).replace(/\r\n?/g, '\n').split('\n')
  const blocks: MessageBlock[] = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i]
    const trimmed = line.trim()

    if (!trimmed) {
      i++
      continue
    }

    // Fenced code block
    const fenceMatch = line.match(FENCE_RE)
    if (fenceMatch) {
      const lang = fenceMatch[1] || ''
      const codeLines: string[] = []
      i++
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
        codeLines.push(lines[i])
        i++
      }
      if (i < lines.length) i++
      blocks.push({ type: 'code', lang, text: codeLines.join('\n') })
      continue
    }

    // Heading (# .. ####)
    const headingMatch = line.match(HEADING_RE)
    if (headingMatch) {
      blocks.push({
        type: 'heading',
        level: headingMatch[1].length,
        runs: parseInline(headingMatch[2]),
      })
      i++
      continue
    }

    // Blockquote (> ...)
    if (QUOTE_RE.test(line)) {
      const quoteLines: InlineRun[][] = []
      while (i < lines.length && QUOTE_RE.test(lines[i])) {
        quoteLines.push(parseInline(lines[i].replace(QUOTE_RE, '')))
        i++
      }
      blocks.push({ type: 'quote', lines: quoteLines })
      continue
    }

    // Unordered list (- / * / •)
    if (UNORDERED_ITEM_RE.test(line)) {
      const items: InlineRun[][] = []
      while (i < lines.length && UNORDERED_ITEM_RE.test(lines[i])) {
        items.push(parseInline(lines[i].replace(UNORDERED_ITEM_RE, '')))
        i++
      }
      blocks.push({ type: 'ul', items })
      continue
    }

    // Ordered list (1. / 1、 / 1))
    if (ORDERED_ITEM_RE.test(line)) {
      const items: InlineRun[][] = []
      while (i < lines.length && ORDERED_ITEM_RE.test(lines[i])) {
        items.push(parseInline(lines[i].replace(ORDERED_ITEM_RE, '')))
        i++
      }
      blocks.push({ type: 'ol', items })
      continue
    }

    const tableHeader = readTableHeader(line, lines[i + 1])
    if (tableHeader) {
      const header = tableHeader.cells.map(parseInline)
      const rows: InlineRun[][][] = []
      i += 2
      while (i < lines.length && lines[i].trim() && !startsBlock(lines[i])) {
        const { cells } = splitTableRow(lines[i])
        rows.push(cells.slice(0, header.length).map(parseInline))
        i++
      }
      blocks.push({ type: 'table', header, alignments: tableHeader.alignments, rows })
      continue
    }

    // Paragraph (consecutive non-block lines)
    const paraLines: InlineRun[][] = [parseInline(line)]
    i++
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !startsBlock(lines[i]) &&
      !readTableHeader(lines[i], lines[i + 1])
    ) {
      paraLines.push(parseInline(lines[i]))
      i++
    }
    blocks.push({ type: 'paragraph', lines: paraLines })
  }

  return blocks
}
