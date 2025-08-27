export function Card({ className = "", children }) {
  return <div className={`rounded-2xl border border-[#e5e7eb] bg-white ${className}`}>{children}</div>;
}
export function CardContent({ className = "", children }) {
  return <div className={`p-4 ${className}`}>{children}</div>;
}
