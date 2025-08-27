export function Input({ className = "", ...props }) {
  return (
    <input
      className={`w-full h-10 rounded-xl border border-[#e5e7eb] px-3 outline-none focus:ring-2 focus:ring-black/10 ${className}`}
      {...props}
    />
  );
}
