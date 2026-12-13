import { describe, expect, it } from 'vitest'
import { parseBlocks, parseInline, parseUserLinks } from '../../src/views/talkmate/formatMessage'

const plain = (text) => ({ type: 'text', text })

describe('parseBlocks', () => {
  it.each([
    ['# 开场', 1, [plain('开场')]],
    ['  ## **关键点**  ', 2, [{ type: 'bold', text: '关键点' }]],
    ['#### 示例', 4, [plain('示例')]],
  ])('parses the heading %s', (input, level, runs) => {
    expect(parseBlocks(input)).toEqual([{ type: 'heading', level, runs }])
  })

  it('parses a fenced code block and leaves its contents literal', () => {
    expect(parseBlocks('```js\n  **原样**\n\n  run()\n```')).toEqual([
      { type: 'code', lang: 'js', text: '  **原样**\n\n  run()' },
    ])
  })

  it('supports a fence without a language tag', () => {
    expect(parseBlocks('```\n示例\n```')).toEqual([{ type: 'code', lang: '', text: '示例' }])
  })

  it('keeps content in an unclosed fence', () => {
    expect(parseBlocks('```text\n还没结束\n下一行')).toEqual([
      { type: 'code', lang: 'text', text: '还没结束\n下一行' },
    ])
  })

  it('groups consecutive quote lines and parses their inline runs', () => {
    expect(parseBlocks('> 先问候\n> **再说明**')).toEqual([
      { type: 'quote', lines: [[plain('先问候')], [{ type: 'bold', text: '再说明' }]] },
    ])
  })

  it('groups the supported unordered list markers', () => {
    expect(parseBlocks('- 第一项\n* 第二项\n• 第三项')).toEqual([
      { type: 'ul', items: [[plain('第一项')], [plain('第二项')], [plain('第三项')]] },
    ])
  })

  it.each(['1. ', '1) ', '1、'])('supports ordered marker %s', (marker) => {
    expect(parseBlocks(marker + '首先\n2、然后')).toEqual([
      { type: 'ol', items: [[plain('首先')], [plain('然后')]] },
    ])
  })

  it('keeps partial block syntax as text while streaming', () => {
    expect(parseBlocks('第一行\n# ')).toEqual([
      { type: 'paragraph', lines: [[plain('第一行')], [plain('# ')]] },
    ])
  })

  it.each(['', ' \r\n\t ', null])('returns no blocks for empty input %j', (input) => {
    expect(parseBlocks(input)).toEqual([])
  })

  it('normalizes CRLF across mixed blocks', () => {
    expect(parseBlocks('前言\r\n第二行\r\n\r\n> 引用\r\n\r\n- 列表\r\n```txt\r\n原样\r\n```')).toEqual([
      { type: 'paragraph', lines: [[plain('前言')], [plain('第二行')]] },
      { type: 'quote', lines: [[plain('引用')]] },
      { type: 'ul', items: [[plain('列表')]] },
      { type: 'code', lang: 'txt', text: '原样' },
    ])
  })

  it('recognizes aligned tables and escaped pipe characters', () => {
    expect(parseBlocks('| 列\\|一 | 列二 |\n| :-: | ---: |\n| **甲** | `a\\|b` |')).toEqual([
      {
        type: 'table',
        alignments: ['center', 'right'],
        header: [[plain('列|一')], [plain('列二')]],
        rows: [[[{ type: 'bold', text: '甲' }], [{ type: 'code', text: 'a|b' }]]],
      },
    ])
  })

  it('keeps short table rows compact and discards excess cells', () => {
    const [table] = parseBlocks('| 甲 | 乙 |\n| --- | --- |\n| 短行 |\n| 1 | 2 | 3 |')
    expect(table.rows).toEqual([[[plain('短行')]], [[plain('1')], [plain('2')]]])
  })

  it('leaves a table-like block with mismatched columns as a paragraph', () => {
    expect(parseBlocks('| 甲 | 乙 |\n| --- |')).toEqual([
      { type: 'paragraph', lines: [[plain('| 甲 | 乙 |')], [plain('| --- |')]] },
    ])
  })
})

describe('parseInline', () => {
  it('preserves surrounding text and distinguishes bold, italic, and inline code', () => {
    expect(parseInline('先**加粗**，再*斜体*，最后`<code>`。')).toEqual([
      plain('先'),
      { type: 'bold', text: '加粗' },
      plain('，再'),
      { type: 'italic', text: '斜体' },
      plain('，最后'),
      { type: 'code', text: '<code>' },
      plain('。'),
    ])
  })

  it('supports named Markdown links', () => {
    expect(parseInline('[查看](https://example.com/help)')).toEqual([
      { type: 'link', text: '查看', url: 'https://example.com/help' },
    ])
  })

  it('ends a bare URL before Chinese punctuation', () => {
    expect(parseInline('参考 https://example.com/帮助，继续。')).toEqual([
      plain('参考 '),
      { type: 'link', text: 'https://example.com/帮助', url: 'https://example.com/帮助' },
      plain('，继续。'),
    ])
  })

  it('keeps javascript: Markdown targets as text', () => {
    const input = '[示例](javascript:example)'
    expect(parseInline(input)).toEqual([plain(input)])
  })

  it('returns no runs for empty input', () => {
    expect(parseInline('')).toEqual([])
  })
})

describe('parseUserLinks', () => {
  it('preserves non-link text and named links', () => {
    expect(parseUserLinks('看[说明](http://example.com/help)即可')).toEqual([
      { text: '看' },
      { text: '说明', url: 'http://example.com/help' },
      { text: '即可' },
    ])
  })

  it('keeps Chinese and ASCII sentence punctuation outside bare URLs', () => {
    expect(parseUserLinks('https://example.com/a。http://example.com/b!')).toEqual([
      { text: 'https://example.com/a', url: 'https://example.com/a' },
      { text: '。' },
      { text: 'http://example.com/b', url: 'http://example.com/b' },
      { text: '!' },
    ])
  })

  it('links neither bare nor Markdown javascript: URLs', () => {
    const input = 'javascript:example [示例](javascript:example)'
    expect(parseUserLinks(input)).toEqual([{ text: input }])
  })

  it('returns no parts for empty input', () => {
    expect(parseUserLinks('')).toEqual([])
  })
})
