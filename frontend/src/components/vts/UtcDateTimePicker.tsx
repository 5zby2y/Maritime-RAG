import { useEffect, useMemo, useRef, useState } from 'react';
import Icon from '../Icon';

interface Props {
  /** 'YYYY-MM-DD HH:MM:SS' 或 'YYYY-MM-DD HH:MM' (UTC) */
  value: string;
  min?: string;
  max?: string;
  disabled?: boolean;
  label?: string;
  onChange: (utcValue: string) => void;
}

const WEEKDAYS_ZH = ['一', '二', '三', '四', '五', '六', '日'] as const;

interface ParsedParts {
  year: number;
  month: number; // 1..12
  day: number; // 1..31
  hour: number; // 0..23
  minute: number; // 0..59
}

function parseParts(raw: string | undefined): ParsedParts | null {
  if (!raw) return null;
  const m = raw.trim().match(/^(\d{4})-(\d{2})-(\d{2})[T\s](\d{2}):(\d{2})/);
  if (!m) return null;
  return {
    year: Number(m[1]),
    month: Number(m[2]),
    day: Number(m[3]),
    hour: Number(m[4]),
    minute: Number(m[5]),
  };
}

function pad2(n: number): string {
  return String(n).padStart(2, '0');
}

function toIsoUtc(p: ParsedParts): string {
  return `${p.year}-${pad2(p.month)}-${pad2(p.day)} ${pad2(p.hour)}:${pad2(p.minute)}:00`;
}

function toDateKey(year: number, month: number, day: number): string {
  return `${year}-${pad2(month)}-${pad2(day)}`;
}

function formatZhDisplay(raw: string): string {
  const p = parseParts(raw);
  if (!p) return '选择日期与时间 (UTC)';
  return `${p.year}年${pad2(p.month)}月${pad2(p.day)}日 ${pad2(p.hour)}:${pad2(p.minute)} UTC`;
}

function clampParts(p: ParsedParts, minP: ParsedParts | null, maxP: ParsedParts | null): ParsedParts {
  const toKey = (x: ParsedParts) =>
    `${x.year}${pad2(x.month)}${pad2(x.day)}${pad2(x.hour)}${pad2(x.minute)}`;
  const cur = toKey(p);
  if (minP && cur < toKey(minP)) return { ...minP };
  if (maxP && cur > toKey(maxP)) return { ...maxP };
  return p;
}

export default function UtcDateTimePicker({ value, min, max, disabled, label, onChange }: Props) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  const minParts = useMemo(() => parseParts(min), [min]);
  const maxParts = useMemo(() => parseParts(max), [max]);
  const valParts = useMemo(() => parseParts(value), [value]);

  const [draft, setDraft] = useState<ParsedParts>(
    () => valParts || maxParts || { year: 2023, month: 7, day: 31, hour: 15, minute: 59 },
  );
  const [viewYear, setViewYear] = useState(draft.year);
  const [viewMonth, setViewMonth] = useState(draft.month);

  useEffect(() => {
    if (!open && valParts) {
      setDraft(valParts);
      setViewYear(valParts.year);
      setViewMonth(valParts.month);
    }
  }, [value, open, valParts]);

  useEffect(() => {
    if (!open) return;
    const onDocDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDocDown);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const minDateKey = minParts ? toDateKey(minParts.year, minParts.month, minParts.day) : null;
  const maxDateKey = maxParts ? toDateKey(maxParts.year, maxParts.month, maxParts.day) : null;

  const calendarCells = useMemo(() => {
    const firstDowSun0 = new Date(Date.UTC(viewYear, viewMonth - 1, 1)).getUTCDay();
    const leadingBlanks = (firstDowSun0 + 6) % 7; // 周一为首列
    const daysInMonth = new Date(Date.UTC(viewYear, viewMonth, 0)).getUTCDate();
    const cells: Array<{ day: number | null; key: string; disabled: boolean }> = [];
    for (let i = 0; i < leadingBlanks; i++) {
      cells.push({ day: null, key: `b-${i}`, disabled: true });
    }
    for (let d = 1; d <= daysInMonth; d++) {
      const dk = toDateKey(viewYear, viewMonth, d);
      const isDisabled =
        (minDateKey != null && dk < minDateKey) || (maxDateKey != null && dk > maxDateKey);
      cells.push({ day: d, key: dk, disabled: isDisabled });
    }
    return cells;
  }, [viewYear, viewMonth, minDateKey, maxDateKey]);

  function shiftMonth(delta: number) {
    let m = viewMonth + delta;
    let y = viewYear;
    while (m < 1) {
      m += 12;
      y -= 1;
    }
    while (m > 12) {
      m -= 12;
      y += 1;
    }
    setViewYear(y);
    setViewMonth(m);
  }

  const canPrevMonth =
    !minParts || viewYear > minParts.year || (viewYear === minParts.year && viewMonth > minParts.month);
  const canNextMonth =
    !maxParts || viewYear < maxParts.year || (viewYear === maxParts.year && viewMonth < maxParts.month);

  function selectDay(day: number) {
    const next = clampParts({ ...draft, year: viewYear, month: viewMonth, day }, minParts, maxParts);
    setDraft(next);
  }

  function handleConfirm() {
    const clamped = clampParts(draft, minParts, maxParts);
    setDraft(clamped);
    setOpen(false);
    onChange(toIsoUtc(clamped));
  }

  const selectedDateKey = toDateKey(draft.year, draft.month, draft.day);

  return (
    <div ref={rootRef} className="vts-cal-root">
      <button
        type="button"
        className={open ? 'vts-cal-trigger open' : 'vts-cal-trigger'}
        disabled={disabled}
        aria-expanded={open}
        aria-label={label || '选择 UTC 日期时间'}
        onClick={() => {
          if (!open && valParts) {
            setDraft(valParts);
            setViewYear(valParts.year);
            setViewMonth(valParts.month);
          }
          setOpen((v) => !v);
        }}
      >
        <Icon name="calendar" />
        <span className="vts-mono">{formatZhDisplay(value)}</span>
        <span className={open ? 'vts-caret open' : 'vts-caret'}>
          <Icon name="chevronDown" />
        </span>
      </button>

      {open && (
        <div className="vts-cal-popover" role="dialog" aria-label="中文 UTC 日历选择器">
          <div className="vts-cal-head">
            <button
              type="button"
              className="vts-cal-nav"
              disabled={!canPrevMonth}
              aria-label="上个月"
              onClick={() => shiftMonth(-1)}
            >
              ‹
            </button>
            <strong>
              {viewYear} 年 {viewMonth} 月
            </strong>
            <button
              type="button"
              className="vts-cal-nav"
              disabled={!canNextMonth}
              aria-label="下个月"
              onClick={() => shiftMonth(1)}
            >
              ›
            </button>
          </div>

          <div className="vts-cal-weekdays">
            {WEEKDAYS_ZH.map((w) => (
              <span key={w}>{w}</span>
            ))}
          </div>

          <div className="vts-cal-grid">
            {calendarCells.map((cell) => {
              if (cell.day == null) return <span key={cell.key} className="vts-cal-blank" />;
              const isSelected = cell.key === selectedDateKey;
              return (
                <button
                  key={cell.key}
                  type="button"
                  disabled={cell.disabled}
                  className={isSelected ? 'vts-cal-day selected' : 'vts-cal-day'}
                  onClick={() => selectDay(cell.day as number)}
                >
                  {cell.day}
                </button>
              );
            })}
          </div>

          <div className="vts-cal-time-row">
            <span>时刻 (UTC)</span>
            <div className="vts-cal-time-selects">
              <select
                aria-label="小时 (UTC)"
                className="vts-mono"
                value={draft.hour}
                onChange={(e) =>
                  setDraft((prev) => clampParts({ ...prev, hour: Number(e.target.value) }, minParts, maxParts))
                }
              >
                {Array.from({ length: 24 }, (_, h) => (
                  <option key={h} value={h}>
                    {pad2(h)} 时
                  </option>
                ))}
              </select>
              <em>:</em>
              <select
                aria-label="分钟"
                className="vts-mono"
                value={draft.minute}
                onChange={(e) =>
                  setDraft((prev) => clampParts({ ...prev, minute: Number(e.target.value) }, minParts, maxParts))
                }
              >
                {Array.from({ length: 60 }, (_, m) => (
                  <option key={m} value={m}>
                    {pad2(m)} 分
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="vts-cal-foot">
            <button type="button" className="vts-chip-btn" onClick={() => setOpen(false)}>
              取消
            </button>
            <button type="button" className="vts-btn-primary sm" onClick={handleConfirm}>
              确定跳转
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
