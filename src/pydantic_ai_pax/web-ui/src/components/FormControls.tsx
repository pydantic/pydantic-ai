import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { CheckIcon } from './icons'

/** An on/off switch: `className` adds to its `toggle` class. */
export function ToggleSwitch({
  on,
  className = '',
  ...props
}: { on: boolean } & Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'role' | 'children'>) {
  return (
    <button {...props} className={`toggle ${className} ${on ? 'on' : ''}`} role="switch" aria-checked={on}>
      <span />
    </button>
  )
}

/** A settings row: its label, key, saving state and Reset above, its control beside, and its error below. */
export function SettingRowLayout({
  htmlFor,
  label,
  settingKey,
  description,
  note,
  state,
  savingText = 'Saving…',
  reset,
  inline,
  open = false,
  error,
  control,
  children,
}: {
  /** The control's `id`, which the label names; `undefined` when the control names itself. */
  htmlFor: string | undefined
  label: ReactNode
  settingKey?: string
  description?: string
  note?: string
  state: 'saving' | 'saved' | null
  savingText?: string
  /** Shown as a Reset button that names the default it goes back to. */
  reset?: { to: string; disabled?: boolean; onReset: () => void }
  inline: boolean
  open?: boolean
  error: string | undefined
  control: ReactNode
  /** Shown below the row, such as the menu it opens. */
  children?: ReactNode
}) {
  return (
    <div className={`setting ${inline ? 'inline' : ''} ${error ? 'invalid' : ''} ${open ? 'open' : ''}`}>
      <div className="setting-info">
        <div className="setting-head">
          <label className="setting-label" htmlFor={htmlFor}>
            {label}
          </label>
          {settingKey && <code className="setting-key">{settingKey}</code>}
          {state === 'saving' && <span className="setting-state">{savingText}</span>}
          {state === 'saved' && (
            <span className="setting-state saved">
              <CheckIcon size={12} /> Saved
            </span>
          )}
          {reset && (
            <button className="setting-reset" disabled={reset.disabled} onClick={reset.onReset} title={`Reset to ${reset.to}`}>
              Reset
            </button>
          )}
        </div>
        {description && <p className="setting-description">{description}</p>}
        {note && <p className="setting-note">{note}</p>}
      </div>
      <div className="setting-control">{control}</div>
      {error && (
        <p className="setting-error" role="alert">
          {error}
        </p>
      )}
      {children}
    </div>
  )
}
