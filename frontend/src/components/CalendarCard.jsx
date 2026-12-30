import { useState } from 'react'
import clsx from 'clsx'
import { CalendarDays, ChevronLeft, ChevronRight } from 'lucide-react'
import { usePerformanceCalendar } from '../lib/hooks'
import { money, pct, tone } from '../lib/format'
import { TwsFigure } from './ScorecardCard'
import { Button, Card, Empty, Segmented, Spinner } from './ui'

const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
// Days are plain dates ("2026-12-24"): counted in UTC, so the reader's own time zone can't move one.
const iso = (year, month, date) => new Date(Date.UTC(year, month, date)).toISOString().slice(0, 10)
const label = (day, options) => new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', ...options }).format(new Date(day))
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`
const total = (days) => days.reduce((sum, d) => sum + d.net, 0)
const signed = (v) => money(v, { sign: true })

/** A paper account counts as starting every day with this much, in its own currency; a live one with what it has left. */
const PAPER_START = 250000

/** What a live account was worth before each day's trades, in USD. Read from the day's saved figures; a day
 * without them is worked back from the next value known (`now`, today's, when none is) through the closed trades. */
function valuesBefore(days, now) {
  const before = {}
  let value = now
  for (const d of [...days].reverse()) {
    if (d.account?.value_usd) value = d.account.value_usd - d.account.daily_usd
    else if (value) value -= d.net
    before[d.day] = value
  }
  return before
}
/** Whole dollars, or `share` as a percentage; no $ or % on a phone, where a cell has room for five characters. */
function Short({ value, share }) {
  if (share !== undefined)
    return (
      <>
        {pct(share, { sign: true }).replace('%', '')}
        {share !== null && <span className="hidden sm:inline">%</span>}
      </>
    )
  const text = Math.round(value) ? signed(Math.round(value)).replace('.00', '') : '$0'
  return (
    <>
      {text[0] === '$' ? '' : text[0]}
      <span className="hidden sm:inline">$</span>
      {text.split('$')[1]}
    </>
  )
}

/** "2026-12" moved by `n` months. */
const shift = (month, n) => iso(+month.slice(0, 4), +month.slice(5) - 1 + n, 1).slice(0, 7)

/** The month's weeks, Sunday first (a Sunday evening's trades belong to the week that follows). */
function weeksOf(month) {
  const [year, m] = [+month.slice(0, 4), +month.slice(5) - 1]
  const lead = new Date(Date.UTC(year, m, 1)).getUTCDay()
  const length = new Date(Date.UTC(year, m + 1, 0)).getUTCDate()
  const weeks = []
  for (let first = 1 - lead; first <= length; first += 7)
    weeks.push(WEEKDAYS.map((_, i) => (first + i >= 1 && first + i <= length ? iso(year, m, first + i) : null)))
  return weeks
}

function Stat({ name, children }) {
  return (
    <div>
      <dt className="text-[11px] tracking-wide text-ink-3 uppercase">{name}</dt>
      <dd className="num text-sm text-ink">{children}</dd>
    </div>
  )
}

/** A day's algos, floating over the calendar while the mouse (or the keyboard) is on its cell. */
function DayPeek({ row, titles, show, side }) {
  return (
    <div
      role="tooltip"
      className={clsx(
        'pointer-events-none absolute z-20 w-max min-w-[23rem] max-w-[85vw] rounded-lg border border-line bg-surface/85 p-3 text-left text-[13px] shadow-xl backdrop-blur-md',
        side,
      )}
    >
      <p className="flex items-baseline justify-between gap-3">
        <span className="font-semibold text-ink">{label(row.day, { weekday: 'short', month: 'short', day: 'numeric' })}</span>
        <span className={clsx('num font-semibold', tone(row.net))}>{show(row.net)}</span>
      </p>
      {row.live && (
        <p className="text-[11px] text-warn">
          Live: {row.closed === undefined ? 'closed trades so far' : <>TWS&apos;s day; closed trades {show(row.closed)}</>}
          {row.open > 0 && <>, {show(row.open_net)} open</>}.
        </p>
      )}
      {row.algos.length > 0 ? (
        <table className="mt-2 w-full">
          <thead className="text-[11px] text-ink-3">
            <tr className="border-b border-line">
              <th className="py-1 text-left font-normal">Algo</th>
              <th className="py-1 pl-2 text-right font-normal">Trades</th>
              <th className="py-1 pl-2 text-right font-normal">Fees</th>
              <th className="py-1 pl-2 text-right font-normal">Net</th>
              {row.live && <th className="py-1 pl-2 text-right font-normal">Open</th>}
            </tr>
          </thead>
          <tbody>
            {row.algos.map((a) => (
              <tr key={a.algo}>
                <td className="max-w-40 truncate py-0.5 text-ink">{titles[a.algo] ?? a.algo}</td>
                <td className="num whitespace-nowrap py-0.5 pl-2 text-right text-ink-2">{a.trades}</td>
                <td className="num whitespace-nowrap py-0.5 pl-2 text-right text-ink-3">{money(a.fees)}</td>
                <td className={clsx('num whitespace-nowrap py-0.5 pl-2 text-right', tone(a.net))}>{show(a.net)}</td>
                {row.live && <td className={clsx('num whitespace-nowrap py-0.5 pl-2 text-right', tone(a.open_net))}>{a.open ? show(a.open_net) : '—'}</td>}
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr className="border-t border-line">
              <td className="py-1 text-ink-2">Total</td>
              <td className="num whitespace-nowrap py-1 pl-2 text-right text-ink-2">{row.trades}</td>
              <td className="num whitespace-nowrap py-1 pl-2 text-right text-ink-3">{money(row.fees)}</td>
              <td className={clsx('num whitespace-nowrap py-1 pl-2 text-right font-semibold', tone(row.closed ?? row.net))}>{show(row.closed ?? row.net)}</td>
              {row.live && <td className={clsx('num whitespace-nowrap py-1 pl-2 text-right', tone(row.open_net))}>{show(row.open_net)}</td>}
            </tr>
          </tfoot>
        </table>
      ) : (
        <p className="mt-2 text-ink-3">No trade was closed on this day.</p>
      )}
      {row.incomplete && <p className="mt-2 text-warn">Saved before the after-hours session ended.</p>}
    </div>
  )
}

/** One day; the fill is stronger the larger the result is next to the month's largest. */
function Day({ day, row, holiday, largest, selected, onSelect, share, show, titles, side }) {
  const [peek, setPeek] = useState(false)
  const date = (
    <span className={clsx('flex justify-between text-[11px]', row ? 'text-ink-2' : 'text-ink-3')}>
      {+day.slice(8)}
      {row?.live && <span className="font-semibold text-warn">live</span>}
    </span>
  )
  const box = 'flex h-16 min-w-0 flex-col justify-between rounded-md p-1 text-left sm:h-20 sm:p-2'
  if (!row)
    return (
      <div className={clsx(box, 'bg-surface-2/40')}>
        {date}
        {holiday && <span className="truncate text-[10px] text-ink-3 sm:text-[11px]">Closed</span>}
      </div>
    )
  const strength = row.net ? 12 + 38 * (Math.abs(row.net) / largest) : 0
  return (
    <div className="relative min-w-0">
    <button
      type="button"
      aria-pressed={selected}
      aria-label={`${label(day, { month: 'long', day: 'numeric' })}: ${show(row.net)}, ${plural(row.trades, 'trade')}`}
      onPointerEnter={(e) => e.pointerType === 'mouse' && setPeek(true)}
      onPointerLeave={() => setPeek(false)}
      onFocus={(e) => e.target.matches(':focus-visible') && setPeek(true)}
      onBlur={() => setPeek(false)}
      onClick={onSelect}
      className={clsx(box, 'w-full transition hover:brightness-110', row.live && 'border border-dashed border-warn', selected && 'outline-2 outline-accent')}
      style={{ background: `color-mix(in srgb, var(${row.net < 0 ? '--loss' : '--gain'}) ${strength}%, var(--surface-2))` }}
    >
      {date}
      <span className="min-w-0">
        <span className="num block truncate text-[11px] font-semibold text-ink sm:text-sm">{row.trades || row.live ? <Short value={row.net} share={share} /> : '—'}</span>
        <span className="hidden truncate text-[11px] text-ink-2 sm:block">{row.trades ? plural(row.trades, 'trade') : 'no trades'}</span>
      </span>
    </button>
    {peek && <DayPeek row={row} titles={titles} show={show} side={side} />}
    </div>
  )
}

function DayDetail({ row, titles, show }) {
  return (
    <div className="border-t border-line">
      <div className="flex flex-wrap items-baseline justify-between gap-2 px-3 pt-3 pb-1 text-sm">
        <h3 className="font-semibold text-ink">{label(row.day, { weekday: 'long', month: 'long', day: 'numeric' })}</h3>
        <span className="text-ink-2">
          <span className={clsx('num font-semibold', tone(row.net))}>{show(row.net)}</span> · {plural(row.trades, 'trade')} · fees{' '}
          <span className="num">{money(row.fees)}</span>
          {row.closed !== undefined && (
            <>
              {' '}· closed trades <span className={clsx('num', tone(row.closed))}>{show(row.closed)}</span>
            </>
          )}
          {row.live && (
            <>
              {' '}· open <span className={clsx('num font-semibold', tone(row.open_net))}>{show(row.open_net)}</span>
            </>
          )}
        </span>
      </div>
      {row.algos.length > 0 ? (
        <ul className="grid gap-x-8 px-3 pb-3 text-sm sm:grid-cols-2">
          {row.algos.map((a) => (
            <li key={a.algo} className="flex items-baseline justify-between gap-3 border-b border-line py-1.5">
              <span className="min-w-0 truncate text-ink">{titles[a.algo] ?? a.algo}</span>
              <span className="whitespace-nowrap text-ink-3">
                {plural(a.trades, 'trade')} <span className={clsx('num ml-2', tone(a.net))}>{show(a.net)}</span>
                {a.open > 0 && (
                  <>
                    {' '}· {a.open} open <span className={clsx('num', tone(a.open_net))}>{show(a.open_net)}</span>
                  </>
                )}
              </span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="px-3 pb-3 text-sm text-ink-3">No trade was closed on this day.</p>
      )}
      {row.incomplete && (
        <p className="px-3 pb-3 text-[13px] text-warn">Saved before the after-hours session ended: its later fills are missing.</p>
      )}
      {row.account && <TwsFigure account={row.account} />}
    </div>
  )
}

/** Every day's net result of the algos' closed paper trades, a month at a time (`/backtests/calendar`). */
export default function CalendarCard({ titles = {}, mode, accountUsd = null, usdRate = null }) {
  const query = usePerformanceCalendar()
  const [picked, setPicked] = useState({ month: null, day: null })
  const [unit, setUnit] = useState('$')
  // Today's result is TWS's own for the day (open positions' move included); `closed` keeps the algos' closed trades.
  const days = (query.data?.days ?? []).map((d) => (d.live && d.account ? { ...d, closed: d.net, net: d.account.daily_usd } : d))
  const [first, last] = [days[0]?.day.slice(0, 7), days.at(-1)?.day.slice(0, 7)]
  const month = picked.month ?? last
  const rows = days.filter((d) => d.day.startsWith(month))
  // Today stays open below until another day is picked, or it is clicked shut.
  const today = days.find((d) => d.live)?.day
  const opened = picked.day === undefined || (picked.day === null && !picked.shut) ? today : picked.day
  const byDay = Object.fromEntries(rows.map((d) => [d.day, d]))
  const holidays = new Set(query.data?.holidays)
  const traded = rows.filter((d) => d.trades)
  const ranked = [...traded].sort((a, b) => b.net - a.net)
  const largest = Math.max(...rows.map((d) => Math.abs(d.net)), 1)
  // A weekend column only in a month that has something on it.
  const shown = WEEKDAYS.map((_, i) => i).filter((i) => (i > 0 && i < 6) || rows.some((d) => new Date(d.day).getUTCDay() === i))
  const paper = mode === 'paper_trading'
  const before = mode === 'live_trading' ? valuesBefore(days, accountUsd) : {}
  const start = (day) => (paper && usdRate ? PAPER_START / usdRate : before[day])
  /** `net` as a share of what the account started `day` with; undefined while dollars are shown, null when that isn't known. */
  const shareOf = (net, day) => (unit === '$' ? undefined : start(day) ? net / start(day) : null)
  const show = (net, day) => (unit === '$' ? signed(net) : pct(shareOf(net, day), { sign: true }))
  const best = (d) => (d ? `${show(d.net, d.day)} (${label(d.day, { month: 'short', day: 'numeric' })})` : '—')

  return (
    <Card
      title="Performance calendar"
      icon={CalendarDays}
      actions={
        days.length > 0 && (
          <>
            <Button size="sm" aria-label="Previous month" disabled={month <= first} onClick={() => setPicked({ month: shift(month, -1), day: null })}>
              <ChevronLeft size={14} />
            </Button>
            <span className="text-center text-sm font-medium whitespace-nowrap text-ink sm:min-w-28">{label(month, { month: 'long', year: 'numeric' })}</span>
            <Button size="sm" aria-label="Next month" disabled={month >= last} onClick={() => setPicked({ month: shift(month, 1), day: null })}>
              <ChevronRight size={14} />
            </Button>
          </>
        )
      }
    >
      {query.isLoading ? (
        <Spinner label="Loading calendar" />
      ) : query.isError ? (
        <Empty icon={CalendarDays} title="Calendar unavailable">
          {query.error.message}
        </Empty>
      ) : !days.length ? (
        <Empty icon={CalendarDays} title="No saved days yet">
          A day appears once its fills are saved after the close.
        </Empty>
      ) : (
        <>
          <div className="flex items-start justify-between gap-3 px-3 pt-3">
            <dl className="flex flex-wrap gap-x-8 gap-y-2">
              <Stat name="Month">
                <span className={clsx('font-semibold', tone(total(rows)))}>{show(total(rows), rows[0]?.day)}</span>
              </Stat>
              <Stat name="Days up / down">
                {traded.filter((d) => d.net > 0).length} / {traded.filter((d) => d.net < 0).length}
              </Stat>
              <Stat name="Best day">{best(ranked[0])}</Stat>
              <Stat name="Worst day">{best(ranked.at(-1))}</Stat>
              <Stat name="Trades">{rows.reduce((sum, d) => sum + d.trades, 0)}</Stat>
            </dl>
            <Segmented className="shrink-0" value={unit} onChange={setUnit} options={['$', '%'].map((u) => ({ value: u, label: u }))} />
          </div>
          <div className="grid gap-1 p-3" style={{ gridTemplateColumns: `repeat(${shown.length + 1}, minmax(0, 1fr))` }}>
            {shown.map((i) => (
              <span key={i} className="px-1 text-[11px] text-ink-3">
                {WEEKDAYS[i]}
              </span>
            ))}
            <span className="px-1 text-right text-[11px] text-ink-3">Week</span>
            {weeksOf(month)
              .filter((week) => shown.some((i) => week[i]))
              .map((week, w, all) => {
                const saved = week.map((d) => byDay[d]).filter(Boolean)
                return [
                  ...shown.map((i, col) =>
                    week[i] ? (
                      <Day
                        key={week[i]}
                        day={week[i]}
                        row={byDay[week[i]]}
                        holiday={holidays.has(week[i])}
                        largest={largest}
                        share={byDay[week[i]] && shareOf(byDay[week[i]].net, week[i])}
                        show={(net) => show(net, week[i])}
                        selected={opened === week[i]}
                        onSelect={() => setPicked({ month, day: opened === week[i] ? null : week[i], shut: true })}
                        titles={titles}
                        side={clsx(w * 2 < all.length ? 'top-full mt-1' : 'bottom-full mb-1', col * 2 < shown.length ? 'left-0' : 'right-0')}
                      />
                    ) : (
                      <span key={`${week.find(Boolean)}-${i}`} />
                    ),
                  ),
                  <span key={`${week.find(Boolean)}-week`} className="num self-center truncate text-right sm:px-1 text-[11px] sm:text-sm">
                    {saved.length > 0 && <span className={tone(total(saved))}><Short value={total(saved)} share={shareOf(total(saved), saved[0].day)} /></span>}
                  </span>,
                ]
              })}
          </div>
          {byDay[opened] && <DayDetail row={byDay[opened]} titles={titles} show={(net) => show(net, opened)} />}
          <p className="border-t border-line px-3 py-2 text-[11px] text-ink-3">
            USD after commissions, trades counted on the day they closed. Point at a day for its algos; click it to keep them below. Today is live: TWS&apos;s result for the whole day (the closed trades alone until IB gives it); open is
            what the algos still hold: its gain or loss since it was bought or sold short, at the account's prices and before the closing fees.
            {unit === '%' &&
              (paper
                ? ` Percent of ${PAPER_START.toLocaleString('en-US')} in the paper account's currency, at today's exchange rate.`
                : ' Percent of what the account was worth before that day, week or month; where that was not saved it is worked back from a later value.')}
          </p>
        </>
      )}
    </Card>
  )
}
