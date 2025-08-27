export function Switch({ id, checked, onCheckedChange }) {
  return (
    <label htmlFor={id} className="inline-flex items-center cursor-pointer">
      <input
        id={id}
        type="checkbox"
        className="hidden"
        checked={!!checked}
        onChange={(e) => onCheckedChange?.(e.target.checked)}
      />
      <span className={`w-10 h-6 rounded-full transition ${checked ? "bg-black" : "bg-[#e5e7eb]"}`}>
        <span className={`block w-5 h-5 bg-white rounded-full transform transition translate-y-0.5 ${checked ? "translate-x-5" : "translate-x-0.5"}`} />
      </span>
    </label>
  );
}
