import { compact } from '../format'
import type { TurnUsage, UsageReport } from '../protocol'
import type { NoticeEntry } from '../state'

const number = (value: number) => value.toLocaleString()

/** What `/usage` or `/cost` reported, as a card: the totals, and for `/usage` each turn and auxiliary source. */
export function UsageCard({ notice, usage }: { notice: NoticeEntry; usage: UsageReport }) {
  const command = notice.command ?? ''
  const perTurn = command.split(/\s+/)[0] === '/usage'
  // The first line is the cost line the figures replace; any extra lines stay as text.
  const notes = notice.text.split('\n').slice(1).filter(Boolean)
  const { total } = usage
  const auxiliary = usage.auxiliary ?? []
  const empty = usage.turns.length === 0 && auxiliary.length === 0
  const cached = Boolean(total.cache_read_tokens || total.cache_write_tokens)
  const scope =
    usage.turns.length > 0 && auxiliary.length > 0
      ? 'retained + auxiliary'
      : auxiliary.length > 0
        ? 'auxiliary'
        : 'retained history'
  const auxiliarySummary = auxiliary
    .map(
      (entry) =>
        `${entry.source} ${number(entry.usage.requests)} ${entry.usage.requests === 1 ? 'request' : 'requests'}, ${entry.usage.cost ?? 'unknown'}`,
    )
    .join('; ')
  return (
    <section className="usage-card" aria-label={perTurn ? 'Session usage' : 'Session cost'}>
      <header className="usage-card-header">
        <span className="usage-card-title">{perTurn ? 'Usage' : 'Cost'}</span>
        <span className="usage-card-scope">{scope}</span>
        {command && <code className="notice-command">{command}</code>}
      </header>
      {empty ? (
        <p className="usage-card-empty">No usage yet.</p>
      ) : (
        <>
          <dl className="usage-stats">
            <div>
              <dt>Cost</dt>
              <dd>{total.cost ?? 'unknown'}</dd>
            </div>
            <div>
              <dt>Tokens</dt>
              <dd title={`${number(total.input_tokens + total.output_tokens)} tokens`}>
                {compact(total.input_tokens + total.output_tokens)}
              </dd>
              <span className="usage-split">
                ↑ {compact(total.input_tokens)} · ↓ {compact(total.output_tokens)}
              </span>
            </div>
            <div>
              <dt>Requests</dt>
              <dd>{number(total.requests)}</dd>
              {usage.turns.length > 0 && (
                <span className="usage-split">
                  {usage.turns.length} {usage.turns.length === 1 ? 'turn' : 'turns'}
                </span>
              )}
            </div>
          </dl>
          {auxiliarySummary && !perTurn && <p className="usage-note">Auxiliary: {auxiliarySummary}.</p>}
          {perTurn && (
            <div className="usage-table-wrap">
              <table className="usage-table">
                <thead>
                  <tr>
                    <th>Turn</th>
                    <th>Requests</th>
                    <th>Input</th>
                    {cached && <th>Cache read</th>}
                    {cached && <th>Cache write</th>}
                    <th>Output</th>
                    <th>Cost</th>
                  </tr>
                </thead>
                <tbody>
                  {usage.turns.map((turn, index) => (
                    <Row key={index} label={String(index + 1)} turn={turn} cached={cached} />
                  ))}
                  {auxiliary.map((entry) => (
                    <Row key={`aux:${entry.source}`} label={entry.source} turn={entry.usage} cached={cached} />
                  ))}
                </tbody>
                <tfoot>
                  <Row label="Total" turn={total} cached={cached} />
                </tfoot>
              </table>
            </div>
          )}
        </>
      )}
      {usage.unpriced.length > 0 && (
        <p className="usage-note">
          No price data for {usage.unpriced.join(', ')}; those responses are not counted in costs.
        </p>
      )}
      {usage.unmeasured_requests > 0 && (
        <p className="usage-note">
          Token and cost totals are lower bounds because {number(usage.unmeasured_requests)}{' '}
          {usage.unmeasured_requests === 1 ? 'response' : 'responses'} omitted usage information.
        </p>
      )}
      {notes.map((note) => (
        <p key={note} className="usage-note">
          {note}
        </p>
      ))}
    </section>
  )
}

function Row({ label, turn, cached }: { label: string; turn: TurnUsage; cached: boolean }) {
  return (
    <tr>
      <th scope="row">{label}</th>
      <td>{number(turn.requests)}</td>
      <td>{number(turn.input_tokens)}</td>
      {cached && <td>{number(turn.cache_read_tokens)}</td>}
      {cached && <td>{number(turn.cache_write_tokens)}</td>}
      <td>{number(turn.output_tokens)}</td>
      <td>{turn.cost ?? 'unknown'}</td>
    </tr>
  )
}
