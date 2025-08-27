import { useId } from "react";

export function Select({ value, onValueChange, children }) {
  const id = useId();
  // children은 SelectItem들의 배열
  return (
    <select
      id={id}
      className="h-10 rounded-xl border border-[#e5e7eb] px-3 bg-white"
      value={value}
      onChange={(e) => onValueChange?.(e.target.value)}
    >
      {children}
    </select>
  );
}

export function SelectTrigger({ className = "", children }) { return <div className={className}>{children}</div>; }
export function SelectValue({ placeholder }) { return <option value="">{placeholder}</option>; }
export function SelectContent({ children }) { return <>{children}</>; }
export function SelectItem({ value, children }) { return <option value={value}>{children}</option>; }
