import { useState } from 'react'
import { Newspaper } from 'lucide-react'
import { useNewsDecisions, useNewsFeed } from '../lib/hooks'
import { Badge, Card, Empty, Segmented, StaleNote } from './ui'

const SHOW = {
  moving: (i) => i.importance !== 'low',
  results: (i) => i.kind === 'earnings' || i.kind === 'guidance',
  all: () => true,
}
const WEIGHT = { high: 'warn', medium: 'accent', low: 'neutral' }
const DECIDED = { bought: ['Bought', 'accent'], skipped: ['Skipped', 'neutral'], missed: ['Too late', 'neutral'], old: ['Old news', 'neutral'], unfilled: ['Not filled', 'warn'] }
const FIRST = 20 // rows drawn until the rest are asked for
const SHOWN = 200

/** FinBERT's score of a headline, -1 to 1; filings' titles are not scored. */
function Tone({ tone, source }) {
  if (tone == null) return <span className="text-ink-3">{source.startsWith('SEC') ? 'filing: not scored' : 'not scored'}</span>
  const [word, color] = tone > 0.15 ? ['Positive', 'text-gain'] : tone < -0.15 ? ['Negative', 'text-loss'] : ['Neutral', 'text-ink-3']
  return (
    <span className={color} title="FinBERT, -1 to 1: a rough guide">
      {word} <span className="num">{tone.toFixed(2)}</span>
    </span>
  )
}

/** One row per article: a round-up arrives once for each company it names. */
function articles(items) {
  const rows = new Map()
  for (const item of items) {
    const key = `${item.source} ${item.title}`
    if (rows.has(key)) rows.get(key).push(item)
    else rows.set(key, [item])
  }
  return [...rows.values()]
}

function Row({ stories, done, onSelectSymbol }) {
  const [item] = stories
  const decided = stories.map((s) => [s.symbol, done.get(`${s.symbol} ${s.time}`)]).filter(([, d]) => d)
  return (
    <li className="grid grid-cols-[auto_auto_1fr] items-start gap-x-3 gap-y-1 border-t border-line px-3 py-2 text-sm first:border-t-0 sm:grid-cols-[5.5rem_3.5rem_1fr_13rem]">
      <span className="num text-ink-3">{item.time.slice(5, 16).replace('T', ' ')}</span>
      <div className="flex flex-col items-start">
        {stories.map((s) => (
          <button key={s.symbol} type="button" className="font-semibold text-accent hover:underline" onClick={() => onSelectSymbol(s.symbol)}>
            {s.symbol}
          </button>
        ))}
      </div>
      <div className="min-w-0">
        <p className="text-[13px] text-ink-2">{item.title}</p>
        <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-ink-3">
          <span>{item.source}</span>
          <Badge tone={WEIGHT[item.importance]} title="how much this kind of news usually moves a stock, not which way">
            {item.kind}
          </Badge>
          <Tone tone={item.tone} source={item.source} />
        </p>
      </div>
      <div className="col-span-full min-w-0 text-[11px] text-ink-3 sm:col-span-1">
        {decided.map(([symbol, d]) => {
          const [label, color] = DECIDED[d.decision] ?? [d.decision, 'neutral']
          return (
            <p key={symbol}>
              <Badge tone={color}>{label}</Badge> {stories.length > 1 && `${symbol}: `}
              {d.why}
            </p>
          )
        })}
      </div>
    </li>
  )
}

/** Every source's news as it arrives, how it was tagged and scored, and what the news algo did about it. */
export default function NewsCard({ onSelectSymbol }) {
  const [show, setShow] = useState('moving')
  const [all, setAll] = useState(false)
  const feed = useNewsFeed()
  const decisions = useNewsDecisions()
  const done = new Map((decisions.data ?? []).map((d) => [`${d.symbol} ${d.news}`, d]))
  const items = (feed.data?.items ?? []).filter((i) => !i.same_as && SHOW[show](i)).toSorted((a, b) => b.time.localeCompare(a.time))
  const rows = articles(items).slice(0, SHOWN)

  return (
    <Card title="News" icon={Newspaper}>
      {!feed.data ? (
        <Empty icon={Newspaper} title={feed.isError ? 'News unavailable' : 'Loading news'}>
          {feed.error?.message}
        </Empty>
      ) : (
        <>
          <StaleNote query={feed} what="news" />
          {decisions.isError && <p className="border-b border-line px-3 py-2 text-[13px] text-warn">What the news algo did can&apos;t be read: {decisions.error.message}</p>}
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-line px-3 py-2 text-[13px] text-ink-2">
            <p>Each article once; retellings are left out. The last column is the news algo.</p>
            <Segmented
              value={show}
              onChange={setShow}
              options={[
                { value: 'moving', label: 'Market-moving' },
                { value: 'results', label: 'Results' },
                { value: 'all', label: 'All' },
              ]}
            />
          </div>
          {rows.length ? (
            <ul className="max-h-[420px] overflow-y-auto">
              {rows.slice(0, all ? SHOWN : FIRST).map((stories) => (
                <Row key={stories[0].seq} stories={stories} done={done} onSelectSymbol={onSelectSymbol} />
              ))}
            </ul>
          ) : (
            <Empty icon={Newspaper} title="No such news yet" />
          )}
          {rows.length > FIRST && (
            <button type="button" className="w-full border-t border-line px-3 py-2 text-[13px] text-accent hover:underline" onClick={() => setAll(!all)}>
              {all ? 'Show fewer' : `Show all ${rows.length}`}
            </button>
          )}
        </>
      )}
    </Card>
  )
}
