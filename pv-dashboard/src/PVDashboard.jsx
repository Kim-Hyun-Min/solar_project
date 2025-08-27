// src/PVDashboard.jsx
import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import Papa from "papaparse";
import { Button } from "./components/ui/button";
import { Switch } from "./components/ui/switch";

/* ======================= 유틸 ======================= */
function parseKstDate(v) {
  if (v == null) return null;
  if (v instanceof Date) return isNaN(v) ? null : v;
  let s = String(v).trim();
  // "YYYYMMDDHH"
  if (/^\d{10}$/.test(s)) {
    const y = s.slice(0, 4), m = s.slice(4, 6), d = s.slice(6, 8), h = s.slice(8, 10);
    const iso = `${y}-${m}-${d}T${h}:00:00+09:00`;
    const d2 = new Date(iso);
    return isNaN(d2) ? null : d2;
  }
  // "YYYY-MM-DD HH:mm:ss" → ISO
  if (/^\d{4}-\d{2}-\d{2} /.test(s) && !s.includes("T")) s = s.replace(" ", "T");
  const d = new Date(s);
  return isNaN(d) ? null : d;
}

function movingAverage(arr, win = 3) {
  const n = arr.length, out = new Array(n).fill(null), half = Math.floor(win / 2);
  for (let i = 0; i < n; i++) {
    let sum = 0, cnt = 0;
    for (let j = i - half; j <= i + half; j++) {
      if (j < 0 || j >= n) continue;
      const v = arr[j];
      if (v != null && !isNaN(v)) { sum += v; cnt++; }
    }
    out[i] = cnt > 0 ? sum / cnt : null;
  }
  return out;
}

// 전력/에너지 컬럼 자동 탐지
function detectSeries(keys) {
  const lc = keys.map(k => k.toLowerCase());
  const found = new Set();

  ["pred_pv_kw", "pv_full_kw", "pv_clear_kw"].forEach(name => {
    const idx = lc.indexOf(name);
    if (idx >= 0) found.add(keys[idx]);
  });

  lc.forEach((n, i) => {
    if (/_kw$/.test(n) || /_kwh$/.test(n) || /^pv(kwh|kw)?$/.test(n) || /power.*kw/.test(n) || /charge_?kw?h?/.test(n)) {
      found.add(keys[i]);
    }
  });

  return Array.from(found);
}

function orderSeries(arr) {
  const score = (name) => {
    const n = name.toLowerCase();
    if (n === "pred_pv_kw") return 0;
    if (n === "pv_full_kw") return 1;
    if (n === "pv_clear_kw") return 2;
    if (/_kw$/.test(n)) return 3;   // 전력
    if (/_kwh$/.test(n)) return 4;  // 에너지
    return 5;
  };
  return [...arr].sort((a, b) => score(a) - score(b));
}

// 시리즈별 고정 색
const SERIES_COLOR_MAP = new Map([
  ["pv_clear_kw", "#34A0FF"], // 밝은 블루
  ["pv_full_kw", "#F59E0B"], // 앰버/오렌지
  ["pred_pv_kw", "#EF4444"], // 레드(예측)
]);

// 그 외 시리즈 색 팔레트
const FALLBACK_COLORS = ["#22C55E", "#A78BFA", "#06B6D4", "#E11D48", "#14B8A6", "#8B5CF6", "#10B981", "#6366F1"];

function hexToRgba(hex, a = 0.12) {
  const h = hex.replace("#", "");
  const full = h.length === 3 ? h.split("").map(ch => ch + ch).join("") : h;
  const num = parseInt(full, 16);
  const r = (num >> 16) & 255, g = (num >> 8) & 255, b = num & 255;
  return `rgba(${r}, ${g}, ${b}, ${a})`;
}

// 테마 토큰
const THEME = {
  dark: {
    bg: "#0b1020",
    panel: "#10162a",
    text: "#e6ebff",
    subtext: "#aab4d4",
    split: "rgba(255,255,255,0.08)",
    badge: "rgba(255,255,255,0.08)",
    axis: "#d4defa",
  },
  light: {
    bg: "#ffffff",
    panel: "#f7f9fc",
    text: "#0f172a",
    subtext: "#475569",
    split: "rgba(0,0,0,0.08)",
    badge: "rgba(0,0,0,0.06)",
    axis: "#1f2937",
  }
};

/* ======================= 컴포넌트 ======================= */
export default function PVDashboard() {
  const [rows, setRows] = useState([]);
  const [cols, setCols] = useState([]);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState({});
  const [smooth, setSmooth] = useState(false);
  const [theme, setTheme] = useState(() => localStorage.getItem("pv.theme") || "dark"); // "dark" | "light"

  const fileRef = useRef(null);
  const chartRef = useRef(null);
  const chartInst = useRef(null);

  // 테마 유지
  useEffect(() => {
    localStorage.setItem("pv.theme", theme);
    const t = THEME[theme];
    document.body.style.background = t.bg;
    document.body.style.color = t.text;
  }, [theme]);

  /* -------- CSV 업로드/병합 -------- */
  const onFiles = (fileList) => {
    setError("");
    if (!fileList || fileList.length === 0) return;

    const files = Array.from(fileList);
    const parseOne = (file) =>
      new Promise((resolve, reject) => {
        Papa.parse(file, {
          header: true,
          dynamicTyping: true,
          skipEmptyLines: "greedy",
          worker: true,
          encoding: "UTF-8",
          complete: (res) => resolve(res.data || []),
          error: (err) => reject(err),
        });
      });

    Promise.all(files.map(parseOne))
      .then(list => {
        const merged = list.flat().filter(r => r && Object.values(r).some(v => v !== "" && v != null));
        if (merged.length === 0) {
          setRows([]); setCols([]); setSelected({});
          setError("CSV에 유효한 데이터가 없습니다.");
          return;
        }
        const keys = Object.keys(merged[0] || {});
        // 시간 컬럼: dt_kst > tmef > time
        const timeCol = keys.includes("dt_kst") ? "dt_kst" :
          keys.includes("tmef") ? "tmef" :
            keys.includes("time") ? "time" : null;

        const withTime = merged.map(r => {
          const d = timeCol ? parseKstDate(r[timeCol]) : null;
          return { ...r, __t: d ? d.getTime() : null };
        }).filter(r => r.__t != null);

        withTime.sort((a, b) => a.__t - b.__t);

        setRows(withTime);
        setCols(keys);

        const candidates = detectSeries(keys);
        const init = {};
        orderSeries(candidates).forEach((k, i) => { init[k] = i < 3; }); // 상위 3개 기본 ON
        setSelected(init);
      })
      .catch(err => {
        console.error(err);
        setError("CSV 파싱 실패: " + (err?.message || String(err)));
      })
      .finally(() => { if (fileRef.current) fileRef.current.value = ""; });
  };

  /* -------- 시간 라벨 / 범위 / 단위 -------- */
  const timeIndex = useMemo(() => rows.map(r => r.__t).filter(v => v != null), [rows]);

  const rangeInfo = useMemo(() => {
    if (timeIndex.length < 2) return { hours: 0, days: 0, multiDay: false };
    const first = new Date(timeIndex[0]);
    const last = new Date(timeIndex[timeIndex.length - 1]);
    const hours = (last - first) / (1000 * 3600);
    const days = hours / 24;
    return { hours, days, multiDay: hours > 24 };
  }, [timeIndex]);


  const labels = useMemo(() => {
    const fmt = (d) => {
      const MM = String(d.getMonth() + 1).padStart(2, "0");
      const DD = String(d.getDate()).padStart(2, "0");
      const hh = String(d.getHours()).padStart(2, "0");
      const mm = String(d.getMinutes()).padStart(2, "0");
      return rangeInfo.multiDay ? `${MM}-${DD} ${hh}:${mm}` : `${hh}:${mm}`;
    };
    return timeIndex.map(t => fmt(new Date(t)));
  }, [timeIndex, rangeInfo.multiDay]);

  // 선택된 시리즈 데이터
  const seriesData = useMemo(() => {
    if (!rows.length) return [];
    const candidates = orderSeries(detectSeries(cols));
    const picked = candidates.filter(k => selected[k]);
    return picked.map(k => {
      const vals = rows.map(r => {
        const v = r[k];
        const num = (v == null || v === "") ? null : Number(v);
        return Number.isFinite(num) ? num : null;
      });
      return { name: k, data: smooth ? movingAverage(vals, 3) : vals };
    });
  }, [rows, cols, selected, smooth]);

  // y축 단위 자동
  const yUnit = useMemo(() => {
    const keys = Object.keys(selected).filter(k => selected[k]).map(k => k.toLowerCase());
    if (keys.length === 0) return "kW";
    const allKwh = keys.every(k => /_kwh$/.test(k));
    const allKw = keys.every(k => /_kw$/.test(k) || k === "pvkw" || k.endsWith("kw"));
    if (allKwh) return "kWh";
    if (allKw) return "kW";
    return "kW / kWh";
  }, [selected]);

  /* -------- 차트 인스턴스 -------- */
  useEffect(() => {
    if (!chartRef.current) return;
    if (!chartInst.current) {
      chartInst.current = echarts.init(chartRef.current, null, { renderer: "canvas", useDirtyRect: true });
      const onResize = () => chartInst.current?.resize();
      window.addEventListener("resize", onResize);
      return () => window.removeEventListener("resize", onResize);
    }
  }, []);

  // 옵션 생성 & 반영
  const option = useMemo(() => {
    const t = THEME[theme];

    const series = seriesData.map((s, idx) => {
      const key = (s.name || "").toLowerCase();
      const color = SERIES_COLOR_MAP.get(key) || FALLBACK_COLORS[idx % FALLBACK_COLORS.length];
      return {
        name: s.name,
        type: "line",
        smooth: true,
        symbol: "none",
        lineStyle: { width: 3, color },
        itemStyle: { color },
        areaStyle: { opacity: 0.10, color: hexToRgba(color, theme === "dark" ? 0.12 : 0.08) },
        emphasis: { focus: "series" },
        data: s.data
      };
    });

    return {
      backgroundColor: "transparent",
      title: {
        text: "Distribution of Electricity",
        subtext: rows.length ? "" : "Upload CSV to draw",
        left: 8,
        textStyle: { color: t.text },
        subtextStyle: { color: t.subtext }
      },
      tooltip: { trigger: "axis", axisPointer: { type: "cross" } },
      toolbox: { show: true, feature: { saveAsImage: {} }, iconStyle: { borderColor: t.text } },
      legend: { top: 8, textStyle: { color: t.subtext } },
      grid: { top: 64, left: 56, right: 24, bottom: 48 },
      xAxis: {
        type: "category",
        boundaryGap: false,
        data: labels,
        axisLine: { lineStyle: { color: t.axis } },
        axisLabel: { color: t.axis, hideOverlap: true },
        axisTick: { show: false },
        splitLine: { show: false }
      },
      yAxis: {
        type: "value",
        axisLabel: { formatter: (v) => `${v} ${yUnit}`, color: t.axis },
        axisLine: { lineStyle: { color: t.axis } },
        splitLine: { lineStyle: { color: t.split } },
        axisPointer: { snap: true }
      },
      // visualMap/markArea 없음 (요청사항)
      series
    };
  }, [labels, seriesData, rows.length, theme, yUnit]);

  useEffect(() => {
    if (chartInst.current) chartInst.current.setOption(option, { notMerge: true, lazyUpdate: true });
  }, [option]);


  const widenFactor = useMemo(() => {
    const f = Math.floor(rangeInfo.days / 7) + 1;
    return Math.max(1, f);
  }, [rangeInfo.days]);

  // 폭 변경 시 ECharts에도 리사이즈 트리거
  useEffect(() => {
    // 다음 페인트 이후에 리사이즈해 주면 레이아웃 반영 후 사이즈를 정확히 잡습니다.
    requestAnimationFrame(() => chartInst.current?.resize());
  }, [widenFactor, labels.length]);

  // 시리즈 토글 UI
  const seriesToggles = useMemo(() => {
    const candidates = orderSeries(detectSeries(cols));
    if (candidates.length === 0) return null;
    const t = THEME[theme];
    return (
      <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
        {candidates.map((k) => (
          <label
            key={k}
            style={{
              display: "inline-flex", gap: 8, alignItems: "center",
              background: t.badge, padding: "6px 10px", borderRadius: 999
            }}
          >
            <input
              type="checkbox"
              checked={!!selected[k]}
              onChange={(e) => setSelected(s => ({ ...s, [k]: e.target.checked }))}
            />
            <span style={{ fontSize: 13 }}>{k}</span>
          </label>
        ))}
      </div>
    );
  }, [cols, selected, theme]);

  // 요약 정보
  const summary = useMemo(() => {
    if (!rows.length) return null;
    const ts = timeIndex.slice().sort((a, b) => a - b);
    const fmt = (t) => new Date(t).toLocaleString();
    return {
      rows: rows.length,
      cols: cols.length,
      range: ts.length ? `${fmt(ts[0])} ~ ${fmt(ts[ts.length - 1])}` : "시간 컬럼 없음"
    };
  }, [rows, cols, timeIndex]);

  const t = THEME[theme];

  return (
    <div style={{ minHeight: "100vh", padding: 16, background: t.bg, color: t.text }}>
      {/* 헤더 */}
      <div
        style={{
          display: "flex", alignItems: "center", justifyContent: "space-between",
          padding: "10px 12px", borderRadius: 14, background: t.panel, border: `1px solid ${t.split}`, marginBottom: 12
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ fontSize: 20, fontWeight: 800 }}>PV CSV 대시보드 — 예측 시각화</div>
          <span style={{ fontSize: 12, color: t.subtext, padding: "4px 8px", borderRadius: 999, background: t.badge }}>
            CSV 업로드 → 자동 반영
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: 13, color: t.subtext }}>다크</span>
            <Switch
              checked={theme === "dark"}
              onCheckedChange={(v) => setTheme(v ? "dark" : "light")}
              aria-label="테마 전환"
            />
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: 13, color: t.subtext }}>이동평균</span>
            <Switch checked={smooth} onCheckedChange={setSmooth} aria-label="이동평균" />
          </div>
        </div>
      </div>

      {/* 업로드 바 */}
      <div
        style={{
          display: "flex", gap: 12, alignItems: "center",
          background: t.panel, borderRadius: 14, padding: 12, border: `1px solid ${t.split}`, marginBottom: 12
        }}
      >
        <input
          ref={fileRef}
          type="file"
          accept=".csv,text/csv"
          multiple
          onChange={(e) => onFiles(e.target.files)}
          style={{ background: "transparent", color: t.text }}
        />
        
        <small style={{ color: t.subtext }}>
          시간 컬럼: <code>dt_kst</code> / <code>tmef</code> / <code>time</code> 자동 인식 · 시리즈: <code>pred_pv_kw</code>, <code>pv_full_kw</code>, <code>pv_clear_kw</code>, <code>pv_*_kw</code>, <code>*_kwh</code>
        </small>
      </div>

      {error && (
        <div style={{ background: theme === "dark" ? "#3b0b0f" : "#ffecef", color: "#ff4d67", padding: 10, borderRadius: 12, marginBottom: 12 }}>
          {error}
        </div>
      )}

      {/* 요약 카드 */}
      {summary && (
        <div
          style={{
            display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
            gap: 10, marginBottom: 12
          }}
        >
          <div style={{ background: t.panel, border: `1px solid ${t.split}`, borderRadius: 12, padding: 12 }}>
            <div style={{ color: t.subtext, fontSize: 12 }}>행 개수</div>
            <div style={{ fontSize: 18, fontWeight: 600 }}>{summary.rows.toLocaleString()}</div>
          </div>
          <div style={{ background: t.panel, border: `1px solid ${t.split}`, borderRadius: 12, padding: 12 }}>
            <div style={{ color: t.subtext, fontSize: 12 }}>컬럼 수</div>
            <div style={{ fontSize: 18, fontWeight: 600 }}>{summary.cols.toLocaleString()}</div>
          </div>
          <div style={{ background: t.panel, border: `1px solid ${t.split}`, borderRadius: 12, padding: 12 }}>
            <div style={{ color: t.subtext, fontSize: 12 }}>시간 범위</div>
            <div style={{ fontSize: 14 }}>{summary.range}</div>
          </div>
        </div>
      )}

      {/* 시리즈 토글 */}
      {seriesToggles && (
        <div style={{ background: t.panel, border: `1px solid ${t.split}`, borderRadius: 12, padding: 12, marginBottom: 12 }}>
          <div style={{ fontWeight: 600, marginBottom: 8 }}>표시할 시리즈</div>
          {seriesToggles}
        </div>
      )}

      {/* 차트 (한달 데이터면 가로 3배, 스크롤) */}
      <div
        style={{
          background: t.panel, border: `1px solid ${t.split}`,
          borderRadius: 14, padding: 12, marginBottom: 14
        }}
      >
        <div style={{ fontSize: 16, fontWeight: 700, marginBottom: 6 }}>
          전력/에너지 예측 (단위: {yUnit}) {rangeInfo.monthish ? "" : ""}
        </div>

        <div style={{ overflowX: widenFactor > 1 ? "auto" : "visible" }}>
          <div
            ref={chartRef}
            style={{
              width: `${100 * widenFactor}%`,
              height: 440
            }}
          />
        </div>
      </div>

      {/* 미리보기 (상위 10행) */}
      {rows.length > 0 && (
        <div
          style={{
            background: t.panel, border: `1px solid ${t.split}`,
            borderRadius: 12, padding: 12
          }}
        >
          <div style={{ fontSize: 16, fontWeight: 600, marginBottom: 6 }}>미리보기 (상위 10행)</div>
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
              <thead>
                <tr>
                  {cols.map((c) => (
                    <th key={c} style={{ textAlign: "left", padding: 8, color: THEME[theme].subtext, borderBottom: `1px solid ${THEME[theme].split}` }}>
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.slice(0, 10).map((r, i) => (
                  <tr key={i}>
                    {cols.map((c) => (
                      <td key={c} style={{ padding: 8, borderBottom: `1px solid ${THEME[theme].split}`, whiteSpace: "nowrap" }}>
                        {r[c] == null ? "" : String(r[c])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
