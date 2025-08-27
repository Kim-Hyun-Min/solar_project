import { useState } from "react";

export function Tabs({ defaultValue, children, className = "" }) {
  const [value, setValue] = useState(defaultValue);
  return <div className={className}>{children.map?.(c => c && c.type && c.type._role === "content"
    ? (c.props.value === value ? c : null)
    : c && c.type && c.type._role === "list"
      ? <c.type key="list" {...c.props} value={value} onChange={setValue} />
      : c)}</div>;
}

export function TabsList({ value, onChange, className = "", children }) {
  return <div className={`inline-flex rounded-xl border border-[#e5e7eb] ${className}`}>
    {children.map((c, i) => c && <c.type key={i} {...c.props} active={c.props.value===value} onChange={onChange}/>)}
  </div>;
}
TabsList._role = "list";

export function TabsTrigger({ value, active, onChange, children }) {
  return (
    <button
      className={`px-3 py-2 text-sm rounded-xl ${active ? "bg-black text-white" : "hover:bg-[#f3f4f6]"}`}
      onClick={() => onChange?.(value)}
    >
      {children}
    </button>
  );
}

export function TabsContent({ value, className = "", children }) {
  const Comp = () => <div className={className}>{children}</div>;
  Comp._role = "content";
  return <Comp value={value} />;
}
TabsContent._role = "content";
