import { useCallback, useRef, useState, type ReactNode, type Ref } from "react";
import { Ellipsis } from "lucide-react";
import { usePopover } from "./popover";

/** One choice in an `ActionMenu`. */
export interface ActionMenuItem {
  label: string;
  onSelect: () => void;
  disabled?: boolean;
  title?: string;
  /** Optional leading icon shown inside the menu item. */
  icon?: ReactNode;
  /** Deletes or removes something: shown in red. */
  danger?: boolean;
}

/**
 * A "…" button that opens a short menu. `label` is the button's name; it is shown as
 * text when `showLabel` is set, otherwise it is the accessible name and tooltip.
 */
export default function ActionMenu({ label, showLabel = false, items, className = "", buttonRef, icon }: {
  label: string;
  showLabel?: boolean;
  items: ActionMenuItem[];
  className?: string;
  buttonRef?: Ref<HTMLButtonElement>;
  icon?: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setOpen(false), []);
  const placement = usePopover(open, close, root, 120);
  return (
    <div className={`action-menu ${className}`} ref={root}>
      <button ref={buttonRef} type="button" className={showLabel ? "action-menu-trigger" : "icon action-menu-trigger"}
        aria-label={showLabel ? undefined : label} title={showLabel ? undefined : label}
        aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(value => !value)}>
        {icon ?? <Ellipsis size={16} aria-hidden="true" />}
        {showLabel && <span>{label}</span>}
      </button>
      {open && (
        <div className={`menu action-menu-list is-${placement}`} role="menu">
          {items.map(item => (
            <button key={item.label} type="button" role="menuitem" disabled={item.disabled} title={item.title}
              className={item.danger ? "danger" : undefined}
              onClick={() => { setOpen(false); item.onSelect(); }}>
              {item.icon}
              {item.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
