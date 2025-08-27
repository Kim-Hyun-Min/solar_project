export function Button({ children, variant = "default", className = "", ...props }) {
  const base = "inline-flex items-center px-3 py-2 rounded-2xl text-sm font-medium transition";
  const styles = {
    default: "bg-black text-white hover:opacity-90",
    secondary: "bg-[#f3f4f6] hover:bg-[#e5e7eb]",
    outline: "border border-[#e5e7eb] hover:bg-[#f9fafb]",
  };
  return <button className={`${base} ${styles[variant]} ${className}`} {...props}>{children}</button>;
}
