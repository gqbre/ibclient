import { useState } from 'react'
import clsx from 'clsx'
import { SlidersHorizontal } from 'lucide-react'
import { useAllocator, useSaveAllocator } from '../lib/hooks'
import { useToast } from '../lib/toast'
import { Badge, Button, Card, ConfirmDialog, Empty, Field, Spinner, StaleNote, inputClass } from './ui'

const th = 'px-3 py-2 font-medium whitespace-nowrap'
const td = 'px-3 py-2 whitespace-nowrap'
const STATE_TONE = { CALM: 'accent', NORMAL: 'neutral', STRESSED: 'warn', CRISIS: 'loss' }
const times = (v) => (v == null ? '—' : `${v.toFixed(2)}×`)
const sizeTone = (v) => (v > 1 ? 'text-gain' : v < 1 ? 'text-warn' : 'text-ink')

function Switch({ label, hint, on, onChange }) {
  return (
    <label className="flex cursor-pointer items-start gap-3 rounded-lg border border-line px-3 py-2.5">
      <input type="checkbox" role="switch" checked={on} onChange={(e) => onChange(e.target.checked)} className="mt-0.5 size-4 accent-accent" />
      <span className="min-w-0">
        <span className="block text-sm font-medium text-ink">{label}</span>
        <span className="block text-[12px] text-ink-3">{hint}</span>
      </span>
    </label>
  )
}

/** A size, typed as text so that "1." can be on its way to "1.2". */
function Size({ label, value, onChange, className }) {
  return (
    <input
      type="number"
      min="0"
      max="2"
      step="0.05"
      required
      aria-label={label}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className={clsx(inputClass, 'h-7 text-right', className)}
    />
  )
}

const each = (o, f) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, f(v)]))
/** The settings with their numbers as text (typed) or as numbers (sent). */
const convert = (s, to) => ({
  ...s,
  ceiling: to(s.ceiling),
  state_sizes: each(s.state_sizes, to),
  algos: each(s.algos, (a) => ({ ...a, least: to(a.least), most: to(a.most) })),
})
const draftOf = (s) => convert(s, String)
const settingsOf = (d) => convert(d, Number)

/** One part of an algo's size: whether the algo follows it, what it gives, and why it doesn't as shipped. */
function Part({ label, on, onChange, size, note, why }) {
  return (
    <td className="px-3 py-2">
      <label className="flex items-start gap-2" title={why ?? undefined}>
        <input type="checkbox" aria-label={label} checked={on} onChange={(e) => onChange(e.target.checked)} className="mt-1 accent-accent" />
        <span>
          {(on || !why) && <span className="num text-ink-2">{times(size)}</span>}
          {on && note && <span className="ml-1.5 text-[11px] text-ink-3">{note}</span>}
          {why && <span className="block max-w-64 text-[11px] leading-snug text-ink-3">{why}</span>}
        </span>
      </label>
    </td>
  )
}

/**
 * How much each algo trades today: what its usual size is multiplied by, the parts it comes from (also of a
 * part that is switched off), and every setting (backend/app/core/allocator.py).
 */
export default function AllocatorCard({ live }) {
  const query = useAllocator()
  const save = useSaveAllocator()
  const toast = useToast()
  const [draft, setDraft] = useState(null) // the settings being edited; null = as saved
  const [confirm, setConfirm] = useState(false)
  const data = query.data
  const form = draft ?? (data && draftOf(data.settings))
  const edit = (change) => setDraft({ ...form, ...change })
  const editAlgo = (key, change) => edit({ algos: { ...form.algos, [key]: { ...form.algos[key], ...change } } })
  const changed = !!draft && JSON.stringify(settingsOf(draft)) !== JSON.stringify(settingsOf(draftOf(data.settings)))

  const send = () =>
    save.mutate(settingsOf(form), {
      onSuccess: () => {
        toast('success', 'Allocator settings saved')
        setDraft(null)
      },
      onError: (e) => toast('error', e.message),
      onSettled: () => setConfirm(false),
    })

  return (
    <Card title="Allocator" icon={SlidersHorizontal} actions={data?.market.state && <Badge tone={STATE_TONE[data.market.state]}>Market {data.market.state.toLowerCase()}</Badge>}>
      {query.isLoading ? (
        <Spinner label="Loading allocator" />
      ) : !data ? (
        <Empty icon={SlidersHorizontal} title="Allocator unavailable">
          {query.error.message}
        </Empty>
      ) : (
        <form
          onSubmit={(e) => {
            e.preventDefault()
            if (live) setConfirm(true)
            else send()
          }}
        >
          <StaleNote query={query} what="allocator's sizes" />
          <div className="grid gap-3 p-3 md:grid-cols-2">
            <Switch
              label="Size by the market's state"
              hint="The algos ticked below buy less when the market is calm and more when it is stressed (VIX). Not proven: at equal risk no better than chance."
              on={form.by_state}
              onChange={(by_state) => edit({ by_state })}
            />
            <Switch
              label="Size by risk"
              hint={`Once a month, less for the algos whose results swing most. Needs ${data.risk_days} sessions of an algo's results.`}
              on={form.by_risk}
              onChange={(by_risk) => edit({ by_risk })}
            />
          </div>
          <div className="overflow-x-auto border-t border-line">
            <table className="w-full min-w-[820px] text-sm">
              <thead>
                <tr className="text-left text-[11px] tracking-wide text-ink-3 uppercase">
                  <th className={th}>Algo</th>
                  <th className={clsx(th, 'text-right')}>Size today</th>
                  <th className={th}>By market state</th>
                  <th className={th}>By risk</th>
                  <th className={clsx(th, 'text-right')}>With both on</th>
                  <th className={clsx(th, 'text-right')}>Smallest</th>
                  <th className={clsx(th, 'text-right')}>Largest</th>
                </tr>
              </thead>
              <tbody>
                {data.algos.map((a) => (
                  <tr key={a.key} className="border-t border-line">
                    <td className={clsx(td, 'font-medium text-ink')}>{a.title}</td>
                    <td className={clsx(td, 'num text-right font-semibold', sizeTone(a.size))} title={a.given ? 'Given to the algo already today: it stays until tomorrow' : undefined}>
                      {times(a.size)}
                      {a.given && <span className="ml-1.5 text-[11px] font-normal text-ink-3">given</span>}
                    </td>
                    <Part
                      label={`${a.title}: by the market's state`}
                      on={form.algos[a.key].by_state}
                      onChange={(by_state) => editAlgo(a.key, { by_state })}
                      size={a.state_size}
                      why={a.why_not.by_state}
                    />
                    <Part
                      label={`${a.title}: by risk`}
                      on={form.algos[a.key].by_risk}
                      onChange={(by_risk) => editAlgo(a.key, { by_risk })}
                      size={a.risk_size}
                      note={a.risk_ready ? null : `${a.sessions}/${data.risk_days}`}
                      why={a.why_not.by_risk}
                    />
                    <td className={clsx(td, 'num text-right text-ink-2')}>{times(a.with_both)}</td>
                    {['least', 'most'].map((k) => (
                      <td key={k} className={clsx(td, 'text-right')}>
                        <Size
                          label={`${a.title}: ${k === 'least' ? 'smallest' : 'largest'} size`}
                          value={form.algos[a.key][k]}
                          onChange={(v) => editAlgo(a.key, { [k]: v })}
                          className="ml-auto max-w-20"
                        />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex flex-wrap items-end gap-3 border-t border-line p-3">
            {Object.entries(form.state_sizes).map(([state, v]) => (
              <Field key={state} label={`When ${state.toLowerCase()}`} className="w-28">
                <Size value={v} onChange={(x) => edit({ state_sizes: { ...form.state_sizes, [state]: x } })} />
              </Field>
            ))}
            <Field label="Never above" className="w-28">
              <Size value={form.ceiling} onChange={(ceiling) => edit({ ceiling })} />
            </Field>
            <div className="ml-auto flex gap-2">
              <Button disabled={!changed} onClick={() => setDraft(null)}>
                Undo
              </Button>
              <Button type="submit" variant="primary" disabled={!changed} loading={save.isPending}>
                Save
              </Button>
            </div>
          </div>
          <p className="border-t border-line px-3 py-2 text-[11px] text-ink-3">
            For {data.day}. 1× is an algo's usual size; only purchases are sized, never a sale or a stop. The smallest and
            largest sizes and the ceiling keep what a part gives; with both off every algo is at 1×, and the largest size also holds when VIX can't be read. An algo asks at its first purchase of a day, so a
            change reaches one that has already bought today tomorrow.
            {data.last_change && ` Settings last changed ${data.last_change.at.slice(0, 16).replace('T', ' ')} ET by ${data.last_change.by}.`}
          </p>
        </form>
      )}
      <ConfirmDialog
        open={confirm}
        title="Change the sizes on the live account?"
        confirmLabel="Save"
        loading={save.isPending}
        onConfirm={send}
        onClose={() => setConfirm(false)}
      >
        The algos use these sizes for real money: one that hasn't bought today from its next purchase on, one that has from tomorrow on.
      </ConfirmDialog>
    </Card>
  )
}
