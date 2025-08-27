# fetch_agri_xml_hourly.py
import sys
import argparse
import math
import requests
import xml.etree.ElementTree as ET
import pandas as pd
import ssl
from requests.adapters import HTTPAdapter
from urllib3.util.ssl_ import create_urllib3_context

# ===== 여기에 API 키(인코딩된 원문 그대로) =====
API_KEY = "Ri%2BqU7FEa5yKZPeKLwFoxrP0ooI86RchW0QiUbcsTrxiVVl%2F36L0xDsmSO%2FydI436aSspru8C8Fgv8Va75FlMA%3D%3D"

# ----- TLS 1.2 강제 어댑터 -----
class TLS12Adapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        ctx = create_urllib3_context()
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
        return super().init_poolmanager(*args, ssl_context=ctx, **kwargs)

    def proxy_manager_for(self, *args, **kwargs):
        ctx = create_urllib3_context()
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
        kwargs["ssl_context"] = ctx
        return super().proxy_manager_for(*args, **kwargs)

def build_url_with_key(base_url: str, encoded_key: str) -> str:
    # serviceKey를 URL에 직접 부착 → 이중 인코딩 방지
    sep = "&" if "?" in base_url else "?"
    return f"{base_url}{sep}serviceKey={encoded_key}"

def parse_items(xml_text: str):
    root = ET.fromstring(xml_text)
    body = root.find("body") or root
    # 메타
    def _i(tag, default="0"):
        try:
            return int((body.findtext(tag, default) or "0").strip())
        except Exception:
            return 0
    total_cnt = _i("Total_Count") or _i("total_Count")
    rcdcnt    = _i("Rcdcnt") or _i("rcdcnt")
    page_no   = _i("Page_No") or _i("page_No") or 1

    items = []
    items_node = body.find("items") or body
    for it in items_node.findall(".//item"):
        row = {c.tag: (c.text or "").strip() for c in it}
        items.append(row)
    return items, total_cnt, rcdcnt, page_no

def fetch_all(url: str, date: str, spot_cd: str, page_size: int = 24, start_page: int = 1):
    sess = requests.Session()
    sess.mount("https://", TLS12Adapter())
    # serviceKey는 URL에 직접
    url_with_key = build_url_with_key(url, API_KEY)
    common = {"Page_No": str(start_page), "Page_Size": str(page_size), "date": date, "obsr_Spot_Cd": spot_cd}

    # 1페이지
    r = sess.get(url_with_key, params=common, timeout=30, headers={"User-Agent":"python-requests"})
    r.raise_for_status()
    items, total_cnt, rcdcnt, page_no = parse_items(r.text)

    eff_page_size = len(items) if len(items) > 0 else (rcdcnt if rcdcnt > 0 else page_size)
    total_pages = math.ceil(total_cnt / max(eff_page_size, 1)) if total_cnt > 0 else 1

    # 2..N 페이지
    for p in range(page_no + 1, total_pages + 1):
        params = common.copy(); params["Page_No"] = str(p)
        r = sess.get(url_with_key, params=params, timeout=30, headers={"User-Agent":"python-requests"})
        r.raise_for_status()
        more, *_ = parse_items(r.text)
        items.extend(more)
    return items

def main():
    ap = argparse.ArgumentParser(description="농업기상 XML API 수집(TLS1.2, serviceKey 이중인코딩 방지)")
    ap.add_argument("--url", required=True, help="예: https://apis.data.go.kr/B551184/openapi/service/getWeatherTenMinList3")
    ap.add_argument("--date", required=True, help="예: 2018-01-01")
    ap.add_argument("--spot-cd", required=True, help="예: 477802A001")
    ap.add_argument("--out", required=True, help="CSV 경로")
    ap.add_argument("--page-size", type=int, default=24)
    args = ap.parse_args()

    items = fetch_all(args.url, args.date, args.spot_cd, page_size=args.page_size, start_page=1)
    if not items:
        print("[warn] 데이터가 비었습니다."); sys.exit(0)

    df = pd.DataFrame(items)
    # 숫자형 변환(느슨하게)
    for c in df.columns:
        if c.lower() not in ("date","obsr_spot_nm","obsr_spot_cd","stn_name","stn_cd"):
            try: df[c] = pd.to_numeric(df[c], errors="ignore")
            except: pass
    if "date" in df.columns:
        try:
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)
        except: pass

    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"[OK] saved: {args.out} (rows={len(df)})")

if __name__ == "__main__":
    main()
