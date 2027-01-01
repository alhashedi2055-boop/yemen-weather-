#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Yemen, Arabia & Super-Region Cloud Weather Builder (GitHub Actions / Direct GRIB2)
===================================================================================
محرك سحابي متوازٍ فائق السرعة (صفر Open-Meteo) مصمّم للعمل تلقائياً داخل GitHub Actions
وبناء 7 ملفات .json.gz عالية الدقة ومتوافقة 100% مع عارض `ecmwf_9km_yemen_viewer.html`:

  1. yemen_9km_6d_3h.json.gz     : اليمن بدقة أصلية 0.1° (~9 كم) — كل 3 ساعات حتى 6 أيام
  2. yemen_9km_15d_full.json.gz  : اليمن بدقة أصلية 0.1° (~9 كم) — 15 يوماً (3س→6 أيام، 6س→15 يوماً)
  3. yemen_gfs_15d_3h.json.gz    : اليمن GFS 0.25° — كل 3 ساعات كاملة طوال 15 يوماً (121 خطوة)
  4. yemen_icon_13km_7d.json.gz  : اليمن DWD ICON ~13 كم (0.12°) — حتى 7 أيام (اختياري عبر --skip-icon)
  5. arabia_hd_0p2_10d.json.gz   : الجزيرة العربية والشام والبحر الأحمر بدقة 0.2° (~22 كم ECMWF + 0.25° GFS)
  6. super_region_15d.json.gz    : النطاق الشامل (الجزيرة+المتوسط+شرق أفريقيا+المحيط الهندي) 0.5° (كل 6س)
  7. cfsv2_45d_daily.json.gz     : التوقعات الممتدة 45 يوماً (NOAA CFSv2 + رطوبة حقيقية من q2m)
  +  manifest.json               : فهرس البيانات والأحجام والدورات الرسمية للتحميل المباشر داخل العارض
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from requests.adapters import HTTPAdapter
import xarray as xr
import cfgrib

try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

# =============================================================================
# 1. الثوابت والنطاقات الجغرافية
# =============================================================================
YEMEN_TZ = timezone(timedelta(hours=3))
HEADERS = {"User-Agent": "YemenWeatherCloudBuilder/2.0"}

REGIONS: Dict[str, Dict[str, float]] = {
    "yemen": {
        "lat_min": 10.8,
        "lat_max": 20.0,
        "lng_min": 41.0,
        "lng_max": 55.2,
    },
    # نطاق فائق الوضوح للجزيرة العربية والشام والعراق والبحر الأحمر والخليج والقرن الأفريقي
    "arabia_hd": {
        "lat_min": 10.0,
        "lat_max": 37.0,
        "lng_min": 31.0,
        "lng_max": 60.0,
    },
    "super_region": {
        "lat_min": -12.0,
        "lat_max": 45.0,
        "lng_min": 8.0,
        "lng_max": 82.0,
    },
}

FIELD_SCALES: Dict[str, float] = {
    "skt": 0.1,
    "t2m": 0.1,
    "soil_t": 0.1,
    "rh": 0.5,
    "r850": 0.5,
    "r700": 0.5,
    "r500": 0.5,
    "lwnet": 0.5,
    "dlw": 0.5,
    "u10": 0.1,
    "v10": 0.1,
    "u700": 0.1,
    "v700": 0.1,
    "u850": 0.1,
    "v850": 0.1,
    "gust10": 0.2,
    "msl": 0.1,
    "tp3": 0.05,
    "tp_acc": 0.05,
    "cp3": 0.05,
    "cp_acc": 0.05,
    "tcc": 1.0,
    "tcwv": 0.1,
    "cape": 2.0,
    "cin": 2.0,
    "cb_cloud": 1.0,
    "li": 0.1,
    "lightning": 0.1,
    "z500": 0.1,
    "t500": 0.1,
    "t700": 0.1,
    "t850": 0.1,
}
DEFAULT_SCALE = 0.1

ECMWF_MIRRORS: List[Tuple[str, str]] = [
    ("google", "https://storage.googleapis.com/ecmwf-open-data"),
    ("aws", "https://ecmwf-forecasts.s3.amazonaws.com"),
    ("ecmwf", "https://data.ecmwf.int/forecasts"),
]

_tls = threading.local()


def get_session() -> requests.Session:
    sess = getattr(_tls, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=0)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _tls.session = sess
    return sess


def http_get_bytes(
    url: str,
    byte_range: Optional[str] = None,
    timeout: int = 32,
    retries: int = 4,
) -> Optional[bytes]:
    hdrs = dict(HEADERS)
    if byte_range:
        hdrs["Range"] = byte_range
    sess = get_session()
    for att in range(retries):
        try:
            r = sess.get(url, headers=hdrs, timeout=timeout)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (att + 1))
                continue
            return None
        except Exception:
            time.sleep(1.2 * (att + 1))
    return None


# =============================================================================
# 2. الدوال الفيزيائية والقصّ السريع
# =============================================================================
def compute_rh_from_td(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    num = np.exp((17.625 * td_c) / np.maximum(243.04 + td_c, 1.0))
    den = np.exp((17.625 * t_c) / np.maximum(243.04 + t_c, 1.0))
    return np.clip(100.0 * (num / np.maximum(den, 1e-9)), 1.0, 100.0).astype(np.float32)


def compute_rh_from_q(t_c: np.ndarray, q_kgkg: np.ndarray, p_hpa: np.ndarray | float = 1013.25) -> np.ndarray:
    """حساب الرطوبة النسبية (%) من الرطوبة النوعية q (kg/kg) — مستخدم لنموذج CFSv2."""
    es = 6.112 * np.exp((17.67 * t_c) / np.maximum(t_c + 243.5, 1.0))
    e = (np.maximum(q_kgkg, 0.0) * p_hpa) / np.maximum(0.622 + 0.378 * np.maximum(q_kgkg, 0.0), 0.1)
    return np.clip(100.0 * (e / np.maximum(es, 1e-4)), 2.0, 100.0).astype(np.float32)


def compute_cb_and_cp(
    fields: Dict[str, np.ndarray],
    cape_native: Optional[np.ndarray] = None,
    cin_native: Optional[np.ndarray] = None,
) -> None:
    t2m = fields.get("t2m")
    if t2m is None:
        return
    rh = fields.get("rh", np.full_like(t2m, 48.0, dtype=np.float32))
    r700 = fields.get("r700", np.clip(rh * 0.68, 5.0, 98.0))
    t850 = fields.get("t850", t2m - 6.0)
    t500 = fields.get("t500", t2m - 29.0)

    lapse = np.clip((t850 - t500) - 22.0, 0.0, 14.0)
    mf = np.clip((rh - 25.0) / 65.0, 0.0, 1.0)
    mr = np.clip((r700 - 20.0) / 70.0, 0.0, 1.0)
    cape_est = np.clip(lapse * 210.0 * (0.45 * mf + 0.55 * mr), 0.0, 3400.0).astype(np.float32)
    cin_est = np.clip(
        120.0 * (1.0 - mf) + np.maximum(0.0, 18.0 - t2m) * 4.0 - cape_est * 0.02,
        0.0,
        300.0,
    ).astype(np.float32)

    cape = (
        np.where(np.isfinite(cape_native), np.maximum(0.0, cape_native), cape_est).astype(np.float32)
        if cape_native is not None
        else cape_est
    )
    cin = (
        np.where(np.isfinite(cin_native), np.abs(cin_native), cin_est).astype(np.float32)
        if cin_native is not None
        else cin_est
    )
    fields["cape"] = cape
    fields["cin"] = cin
    fields["cb_cloud"] = np.clip((cape / 22.0) * (0.5 + 0.5 * mr) - cin * 0.12, 0.0, 100.0).astype(np.float32)
    tp3 = fields.get("tp3")
    if "cp3" not in fields and tp3 is not None:
        fields["cp3"] = (np.maximum(0.0, tp3) * np.clip(cape / 900.0, 0.0, 0.92)).astype(np.float32)


def fast_crop_global_da(
    da: xr.DataArray,
    bounds: Dict[str, float],
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat_n = "latitude" if "latitude" in da.coords else "lat"
    lon_n = "longitude" if "longitude" in da.coords else "lon"
    lats_all = np.asarray(da.coords[lat_n].values, dtype=np.float64)
    lons_all = np.asarray(da.coords[lon_n].values, dtype=np.float64)

    la_lo = bounds["lat_min"] - 0.25
    la_hi = bounds["lat_max"] + 0.25
    ln_lo = bounds["lng_min"] - 0.25
    ln_hi = bounds["lng_max"] + 0.25

    if float(np.nanmax(lons_all)) > 180.0 and (ln_lo < 0.0 or ln_hi > 180.0):
        da = da.assign_coords({lon_n: (((da.coords[lon_n] + 180.0) % 360.0) - 180.0)}).sortby(lon_n)

    lat_desc = bool(lats_all[0] > lats_all[-1])
    lat_sl = slice(la_hi, la_lo) if lat_desc else slice(la_lo, la_hi)
    sub = da.sel({lat_n: lat_sl, lon_n: slice(ln_lo, ln_hi)})
    vals = np.asarray(sub.values, dtype=np.float32)
    la_out = np.asarray(sub.coords[lat_n].values, dtype=np.float64)
    ln_out = np.asarray(sub.coords[lon_n].values, dtype=np.float64)

    if lat_desc:
        vals = vals[::-1, :]
        la_out = la_out[::-1]
    if stride > 1:
        vals = vals[::stride, ::stride]
        la_out = la_out[::stride]
        ln_out = ln_out[::stride]

    return vals.copy(), la_out.copy(), ln_out.copy()


def decode_grib_message(raw: bytes, tmp_path: Path) -> Optional[xr.DataArray]:
    tmp_path.write_bytes(raw)
    try:
        ds = cfgrib.open_dataset(str(tmp_path), backend_kwargs={"indexpath": ""})
        try:
            vname = next(iter(ds.data_vars))
            return ds[vname].squeeze(drop=True).load()
        finally:
            ds.close()
    except Exception:
        return None


def quantize_2d(arr: np.ndarray, scale: float) -> List[Optional[int]]:
    inv = 1.0 / scale
    flat = np.asarray(arr, dtype=np.float64).ravel()
    return [int(round(v * inv)) if math.isfinite(v) else None for v in flat]


def make_step_record(
    step_h: int,
    valid_utc: datetime,
    fields: Dict[str, np.ndarray],
    is_daily: bool = False,
    custom_label: Optional[str] = None,
) -> Dict[str, Any]:
    vye = valid_utc.astimezone(YEMEN_TZ)
    rec: Dict[str, Any] = {
        "step_h": int(step_h),
        "valid_utc": valid_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "valid_yemen_iso": vye.strftime("%Y-%m-%d"),
        "valid_yemen_hour": int(vye.hour),
        "valid_yemen_label": custom_label or f"{vye.strftime('%Y-%m-%d')} {vye.hour:02d}:00 GMT+03",
        "is_daily": is_daily,
    }
    for k, arr in fields.items():
        if arr is None or k not in FIELD_SCALES:
            continue
        rec[k] = quantize_2d(arr, FIELD_SCALES[k])
    return rec


def pack_model(
    model_id: str,
    label: str,
    desc: str,
    init_dt: datetime,
    lats: np.ndarray,
    lngs: np.ndarray,
    steps: List[Dict[str, Any]],
) -> Dict[str, Any]:
    d_lat = float(np.round(np.mean(np.diff(lats)), 4)) if len(lats) > 1 else 0.1
    d_lng = float(np.round(np.mean(np.diff(lngs)), 4)) if len(lngs) > 1 else 0.1
    return {
        "model_id": model_id,
        "model_label": label,
        "model": desc,
        "init_time_utc": init_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scale": DEFAULT_SCALE,
        "scales": FIELD_SCALES,
        "latMin": round(float(lats[0]), 4),
        "latMax": round(float(lats[-1]), 4),
        "dLat": d_lat,
        "nLat": int(len(lats)),
        "lngMin": round(float(lngs[0]), 4),
        "lngMax": round(float(lngs[-1]), 4),
        "dLng": d_lng,
        "nLng": int(len(lngs)),
        "steps": steps,
    }


def save_bundle_gz(out_path: Path, region_name: str, title_ar: str, models_map: Dict[str, Any]) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "format": "yemen-agro-frost-multimodel-v2",
        "region": region_name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": models_map,
    }
    raw = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with gzip.open(out_path, "wb", compresslevel=9) as gz:
        gz.write(raw)
    gz_mb = out_path.stat().st_size / (1024 * 1024)
    raw_mb = len(raw) / (1024 * 1024)
    print(f"💾 حفظ {out_path.name}: {gz_mb:.2f} MB (قبل الضغط {raw_mb:.2f} MB)")
    first_m = next(iter(models_map.values()))
    km = max(9, round(first_m["dLat"] * 111))
    return {
        "file": out_path.name,
        "title_ar": title_ar,
        "region": region_name,
        "size_mb": round(gz_mb, 2),
        "raw_mb": round(raw_mb, 2),
        "models": list(models_map.keys()),
        "grid": f"{first_m['nLat']}x{first_m['nLng']} (~{km}km)",
        "res_km": km,
        "steps": len(first_m["steps"]),
        "max_step_h": first_m["steps"][-1]["step_h"] if first_m["steps"] else 0,
        "init_time_utc": first_m["init_time_utc"],
    }


def parse_noaa_idx(txt: str) -> List[Dict[str, Any]]:
    out = []
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        ps = ln.split(":")
        if len(ps) < 6 or not ps[1].isdigit():
            continue
        end_b = (
            int(lines[i + 1].split(":")[1]) - 1
            if i + 1 < len(lines) and lines[i + 1].split(":")[1].isdigit()
            else None
        )
        out.append({"start": int(ps[1]), "end": end_b, "var": ps[3], "level": ps[4], "ftime": ps[5]})
    return out


# =============================================================================
# 3. المحرك الأول: ECMWF Open Data (تمريرة واحدة تبني اليمن 9كم + الجزيرة 0.2° + الشامل 0.5°)
# =============================================================================
def _ec_urls(base: str, dt: datetime, res: str, sh: int, part: Optional[str]) -> Tuple[str, str]:
    ymd, hh = dt.strftime("%Y%m%d"), f"{dt.hour:02d}"
    suf = f"-{part}" if (res == "0p1" and part) else ""
    stem = f"{base}/{ymd}/{hh}z/ifs/{res}/oper/{ymd}{hh}0000-{int(sh)}h-oper-fc{suf}"
    return stem + ".grib2", stem + ".index"


def find_latest_ecmwf_run(max_step: int, pref_res: str = "0p1") -> Tuple[str, str, datetime, str]:
    sess = get_session()
    need_15d = max_step > 144
    now_u = datetime.now(timezone.utc)
    res_candidates = [pref_res] if pref_res == "0p25" else [pref_res, "0p25"]

    for rc in res_candidates:
        for bh in range(5, 54):
            cand = (now_u - timedelta(hours=bh)).replace(minute=0, second=0, microsecond=0)
            if cand.hour not in ((0, 12) if need_15d else (0, 6, 12, 18)):
                continue
            for m_name, base_url in ECMWF_MIRRORS:
                part = "sfc" if rc == "0p1" else None
                _, idx_end = _ec_urls(base_url, cand, rc, max_step, part)
                try:
                    if sess.head(idx_end, headers=HEADERS, timeout=8).status_code == 200:
                        return m_name, base_url, cand, rc
                except Exception:
                    continue
    raise RuntimeError("تعذّر العثور على دورة ECMWF مكتملة حتى +%dh." % max_step)


def fetch_ecmwf_tri_region(
    pref_res: str = "0p1",
    workers: int = 8,
    max_days: int = 15,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    تمريرة واحدة متوازية تُخرج 4 نماذج بدقة فائقة دون إعادة تحميل:
      - yemen_6d_3h      (0.1° ~9 كم، 0..144h كل 3س)
      - yemen_15d_full   (0.1° ~9 كم، 3س→6 أيام، 6س→15 يوماً)
      - arabia_hd_10d    (0.2° ~22 كم عند 0p1 أو 0.25° عند 0p25، 6س→6 أيام، 12س→10 أيام)
      - super_region_15d (0.5° ~55 كم، 0..360h كل 6س)
    """
    max_h = min(360, max_days * 24)
    steps = list(range(0, min(max_h, 144) + 1, 3))
    if max_h > 144:
        steps.extend(range(150, max_h + 1, 6))

    m_name, base_url, init_dt, used_res = find_latest_ecmwf_run(max(steps), pref_res)
    mirrors = [(m_name, base_url)] + [m for m in ECMWF_MIRRORS if m[0] != m_name]
    ara_stride = 2 if used_res == "0p1" else 1    # ~0.2° (~22 km) للجزيرة والشام!
    super_stride = 5 if used_res == "0p1" else 2  # ~0.5° (~55 km) للنطاق الشامل!
    print(f"\n🌍 [ECMWF {used_res} via {m_name.upper()}] الدورة {init_dt.strftime('%Y-%m-%d %HZ')} • {len(steps)} خطوة • {workers} مسارات")

    sfc_want = {
        "skt", "2t", "2d", "10u", "10v", "tp", "msl", "tcwv",
        "10fg", "10fg3", "fg10", "tcc", "stl1", "strd", "str", "mucape", "cape",
    }
    pl_want = {"gh", "z", "t", "u", "v", "r"}
    pl_lvls = {"500", "700", "850"}

    def select_entries_for_part(grib_url: str, idx_url: str, is_sfc: bool) -> List[Tuple[str, str, str, str, str]]:
        raw_idx = http_get_bytes(idx_url, timeout=18, retries=3)
        if not raw_idx:
            return []
        jobs = []
        for ln in raw_idx.decode("utf-8", errors="ignore").splitlines():
            if not ln.strip().startswith("{"):
                continue
            try:
                ent = json.loads(ln)
            except Exception:
                continue
            if "_offset" not in ent or "_length" not in ent:
                continue
            lvt = str(ent.get("levtype", "")).lower()
            pm = str(ent.get("param", "")).lower()
            lvl = str(ent.get("levelist", "")).strip()
            ok_s = (lvt in ("sfc", "sol") and (is_sfc or used_res == "0p25") and pm in sfc_want)
            if ok_s and pm == "stl1" and lvl not in ("", "1"):
                ok_s = False
            ok_p = (lvt == "pl" and (not is_sfc or used_res == "0p25") and pm in pl_want and lvl in pl_lvls)
            if not (ok_s or ok_p):
                continue
            off = int(ent["_offset"])
            ln_b = int(ent["_length"])
            jobs.append(("sfc" if ok_s else "pl", pm, lvl, grib_url, f"bytes={off}-{off + ln_b - 1}"))
        return jobs

    prev_tp: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    prev_strd: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    prev_str: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    prev_rad_h: Dict[str, int] = {"yemen": 0, "arabia": 0, "super": 0}
    cp_acc: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}

    lats_out: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    lngs_out: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    recs_yem_15: List[Dict[str, Any]] = []
    recs_ara_10: List[Dict[str, Any]] = []
    recs_super_15: List[Dict[str, Any]] = []

    t_all = time.time()
    with tempfile.TemporaryDirectory(prefix="ec_cloud_") as td:
        tmp_f = Path(td) / "msg.grib2"
        for idx, step_h in enumerate(steps, start=1):
            t_s = time.time()
            save_ara = (step_h <= 144 and step_h % 6 == 0) or (144 < step_h <= 240 and step_h % 12 == 0)
            save_sup = (step_h % 6 == 0)

            targets_cfg: List[Tuple[str, Dict[str, float], int, List[Dict[str, Any]]]] = [
                ("yemen", REGIONS["yemen"], 1, recs_yem_15),
            ]
            if save_ara:
                targets_cfg.append(("arabia", REGIONS["arabia_hd"], ara_stride, recs_ara_10))
            if save_sup:
                targets_cfg.append(("super", REGIONS["super_region"], super_stride, recs_super_15))

            parts = [(None, True)] if used_res == "0p25" else [("sfc", True), ("pl", False)]
            step_jobs: List[Tuple[str, str, str, str, str]] = []
            for pname, is_sfc in parts:
                for _, bu in mirrors:
                    gu, iu = _ec_urls(bu, init_dt, used_res, step_h, pname)
                    found = select_entries_for_part(gu, iu, is_sfc)
                    if found:
                        step_jobs.extend(found)
                        break

            fetched_blobs: List[Tuple[str, str, str, bytes]] = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {ex.submit(http_get_bytes, j[3], j[4], 32, 3): j for j in step_jobs}
                for fut in as_completed(fut_map):
                    j = fut_map[fut]
                    b = fut.result()
                    if b:
                        fetched_blobs.append((j[0], j[1], j[2], b))

            reg_fields: Dict[str, Dict[str, np.ndarray]] = {rc[0]: {} for rc in targets_cfg}
            cape_nat: Dict[str, Optional[np.ndarray]] = {rc[0]: None for rc in targets_cfg}

            for kind, pm, lvl, raw_b in fetched_blobs:
                da = decode_grib_message(raw_b, tmp_f)
                if da is None:
                    continue
                for r_key, bbox, st_div, _ in targets_cfg:
                    arr, la, ln = fast_crop_global_da(da, bbox, st_div)
                    if lats_out[r_key] is None:
                        lats_out[r_key], lngs_out[r_key] = la, ln
                    rf = reg_fields[r_key]
                    if kind == "sfc":
                        if pm == "skt":
                            rf["skt"] = arr - 273.15
                        elif pm == "2t":
                            rf["t2m"] = arr - 273.15
                        elif pm == "2d":
                            rf["d2m"] = arr - 273.15
                        elif pm == "stl1":
                            rf["soil_t"] = arr - 273.15
                        elif pm == "10u":
                            rf["u10"] = arr
                        elif pm == "10v":
                            rf["v10"] = arr
                        elif pm == "tp":
                            rf["tp_acc"] = np.maximum(0.0, arr * 1000.0)
                        elif pm == "msl":
                            rf["msl"] = arr / 100.0
                        elif pm == "tcwv":
                            rf["tcwv"] = np.maximum(0.0, arr)
                        elif pm == "tcc":
                            mx = float(np.nanmax(arr)) if np.any(np.isfinite(arr)) else 100.0
                            rf["tcc"] = np.clip(arr * (100.0 if mx <= 1.2 else 1.0), 0.0, 100.0)
                        elif pm in ("10fg", "10fg3", "fg10"):
                            rf["gust10"] = np.maximum(0.0, arr * 3.6)
                        elif pm == "strd":
                            rf["_strd_acc"] = arr
                        elif pm == "str":
                            rf["_str_acc"] = arr
                        elif pm in ("mucape", "cape"):
                            cape_nat[r_key] = np.maximum(0.0, arr)
                    else:
                        lv = int(lvl)
                        if lv == 500 and pm in ("gh", "z"):
                            rf["z500"] = arr / 10.0 if float(np.nanmean(arr)) < 15000.0 else arr / 98.0665
                        elif lv == 500 and pm == "t":
                            rf["t500"] = arr - 273.15
                        elif lv == 500 and pm == "r":
                            rf["r500"] = np.clip(arr, 0.0, 100.0)
                        elif lv == 700 and pm == "t":
                            rf["t700"] = arr - 273.15
                        elif lv == 700 and pm == "r":
                            rf["r700"] = np.clip(arr, 0.0, 100.0)
                        elif lv == 700 and pm == "u":
                            rf["u700"] = arr
                        elif lv == 700 and pm == "v":
                            rf["v700"] = arr
                        elif lv == 850 and pm == "t":
                            rf["t850"] = arr - 273.15
                        elif lv == 850 and pm == "r":
                            rf["r850"] = np.clip(arr, 0.0, 100.0)
                        elif lv == 850 and pm == "u":
                            rf["u850"] = arr
                        elif lv == 850 and pm == "v":
                            rf["v850"] = arr

            valid_utc = init_dt + timedelta(hours=step_h)
            for r_key, _, _, target_list in targets_cfg:
                rf = reg_fields[r_key]
                if "t2m" not in rf:
                    continue
                rf.setdefault("skt", rf["t2m"].copy())
                rf["rh"] = compute_rh_from_td(rf["t2m"], rf.pop("d2m")) if "d2m" in rf else np.full_like(rf["t2m"], 50.0)

                if "tp_acc" in rf:
                    rf["tp3"] = rf["tp_acc"] if prev_tp[r_key] is None else np.maximum(0.0, rf["tp_acc"] - prev_tp[r_key])
                    prev_tp[r_key] = rf["tp_acc"].copy()
                else:
                    rf["tp3"] = np.zeros_like(rf["t2m"])
                    rf["tp_acc"] = prev_tp[r_key].copy() if prev_tp[r_key] is not None else np.zeros_like(rf["t2m"])

                dt_sec = max(3600.0, (step_h - prev_rad_h[r_key]) * 3600.0)
                if "_strd_acc" in rf:
                    cur = rf.pop("_strd_acc")
                    if prev_strd[r_key] is not None and step_h > prev_rad_h[r_key]:
                        rf["dlw"] = np.clip((cur - prev_strd[r_key]) / dt_sec, 100.0, 550.0).astype(np.float32)
                    prev_strd[r_key] = cur
                if "_str_acc" in rf:
                    cur = rf.pop("_str_acc")
                    if prev_str[r_key] is not None and step_h > prev_rad_h[r_key]:
                        rf["lwnet"] = np.clip((cur - prev_str[r_key]) / dt_sec, -180.0, 100.0).astype(np.float32)
                    prev_str[r_key] = cur
                prev_rad_h[r_key] = step_h

                compute_cb_and_cp(rf, cape_nat[r_key])
                cp_cur = rf.get("cp3", np.zeros_like(rf["t2m"]))
                cp_acc[r_key] = cp_cur.copy() if cp_acc[r_key] is None else (cp_acc[r_key] + cp_cur)
                rf["cp_acc"] = cp_acc[r_key].copy()

                target_list.append(make_step_record(step_h, valid_utc, rf))

            if idx % 10 == 0 or idx == 1 or idx == len(steps):
                print(f"   [ECMWF] {idx:02d}/{len(steps)} (+{step_h:03d}h) — {len(fetched_blobs)} حقل في {time.time()-t_s:.1f}ث")

    if not recs_yem_15 or lats_out["yemen"] is None:
        raise RuntimeError("لم تُستخرج خطوات كافية من ECMWF.")

    km_y = max(9, int(round(float(np.mean(np.diff(lats_out["yemen"]))) * 111.0)))
    km_a = int(round(float(np.mean(np.diff(lats_out["arabia"]))) * 111.0))
    km_s = int(round(float(np.mean(np.diff(lats_out["super"]))) * 111.0))
    print(f"   ✅ اكتمل ECMWF في {time.time()-t_all:.0f}ث | اليمن ~{km_y}km | الجزيرة ~{km_a}km | الشامل ~{km_s}km")

    recs_yem_6 = [r for r in recs_yem_15 if r["step_h"] <= 144]
    m_yem_6 = pack_model("ecmwf", f"ECMWF {km_y}km (6d)", f"ECMWF IFS Direct ({used_res}, 0-144h 3h)", init_dt, lats_out["yemen"], lngs_out["yemen"], recs_yem_6)
    m_yem_15 = pack_model("ecmwf", f"ECMWF {km_y}km (15d)", f"ECMWF IFS Direct ({used_res}, 3h->6d / 6h->15d)", init_dt, lats_out["yemen"], lngs_out["yemen"], recs_yem_15)
    m_ara_10 = pack_model("ecmwf", f"ECMWF {km_a}km", f"ECMWF IFS Direct ({used_res}, Arabia & Levant HD)", init_dt, lats_out["arabia"], lngs_out["arabia"], recs_ara_10)
    m_sup_15 = pack_model("ecmwf", f"ECMWF ~{km_s}km", f"ECMWF IFS Direct ({used_res}, Super-Region 6h)", init_dt, lats_out["super"], lngs_out["super"], recs_super_15)
    return m_yem_6, m_yem_15, m_ara_10, m_sup_15


# =============================================================================
# 4. المحرك الثاني: NOAA GFS 0.25° (كل 3س كاملة لـ 15 يوماً + الجزيرة HD + الشامل 6س)
# =============================================================================
def find_latest_gfs_run(max_step: int = 360) -> Tuple[datetime, str]:
    sess = get_session()
    now_u = datetime.now(timezone.utc)
    fchk = f"{max_step:03d}"
    for bh in range(3, 42):
        cand = (now_u - timedelta(hours=bh)).replace(minute=0, second=0, microsecond=0)
        if cand.hour not in (0, 6, 12, 18):
            continue
        base = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{cand.strftime('%Y%m%d')}/{cand.hour:02d}/atmos"
        idx_url = f"{base}/gfs.t{cand.hour:02d}z.pgrb2.0p25.f{fchk}.idx"
        try:
            if sess.head(idx_url, headers=HEADERS, timeout=8).status_code == 200:
                return cand, base
        except Exception:
            continue
    raise RuntimeError("تعذّر العثور على دورة NOAA GFS مكتملة.")


def fetch_gfs_tri_region(workers: int = 10, max_days: int = 15) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    max_h = min(360, max_days * 24)
    steps = list(range(0, max_h + 1, 3))
    init_dt, base_url = find_latest_gfs_run(max(steps))
    hh = f"{init_dt.hour:02d}"
    print(f"\n🇺🇸 [NOAA GFS 0.25°] الدورة {init_dt.strftime('%Y-%m-%d %HZ')} • {len(steps)} خطوة (كل 3س كاملة) • {workers} مسارات")

    targets = [
        ("skt", "TMP", "surface"), ("t2m", "TMP", "2 m above ground"), ("rh", "RH", "2 m above ground"),
        ("soil_t", "TSOIL", "0-0.1 m below ground"), ("u10", "UGRD", "10 m above ground"), ("v10", "VGRD", "10 m above ground"),
        ("gust10", "GUST", "surface"), ("msl", "PRMSL", "mean sea level"), ("tcwv", "PWAT", "entire atmosphere"),
        ("tcc", "TCDC", "entire atmosphere"), ("dlw", "DLWRF", "surface"), ("ulw", "ULWRF", "surface"),
        ("cape", "CAPE", "surface"), ("cin", "CIN", "surface"), ("li", "LFTX", "surface"), ("lightning", "LTNG", "entire atmosphere"),
        ("z500", "HGT", "500 mb"), ("t500", "TMP", "500 mb"), ("r500", "RH", "500 mb"),
        ("t700", "TMP", "700 mb"), ("r700", "RH", "700 mb"), ("u700", "UGRD", "700 mb"), ("v700", "VGRD", "700 mb"),
        ("t850", "TMP", "850 mb"), ("r850", "RH", "850 mb"), ("u850", "UGRD", "850 mb"), ("v850", "VGRD", "850 mb"),
    ]

    def match_precip_msg(rows: List[Dict[str, Any]], vc: str, step_h: int) -> Optional[Tuple[int, int, Dict[str, Any]]]:
        pms = [r for r in rows if r["var"] == vc and r["level"] == "surface" and "acc" in r["ftime"]]
        exact_3, fallback = [], []
        for r in pms:
            mm = re.search(r"(\d+)-(\d+)\s*hour", r["ftime"])
            if not mm:
                continue
            s_h, e_h = int(mm.group(1)), int(mm.group(2))
            if e_h == step_h and e_h > s_h:
                (exact_3 if e_h - s_h == 3 else fallback).append((s_h, e_h, r))
        if exact_3:
            return exact_3[0]
        if fallback:
            fallback.sort(key=lambda x: x[1] - x[0])
            return fallback[0]
        return None

    # تجميع أمطار كل فترة دون فقدان أي ملم بين خطوات 3س و6س و12س
    p_buck: Dict[str, Dict[int, np.ndarray]] = {"yemen": {}, "arabia": {}, "super": {}}
    c_buck: Dict[str, Dict[int, np.ndarray]] = {"yemen": {}, "arabia": {}, "super": {}}
    tp_win: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    cp_win: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    tp_run: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    cp_run: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}

    lats_out: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    lngs_out: Dict[str, Optional[np.ndarray]] = {"yemen": None, "arabia": None, "super": None}
    recs_yem: List[Dict[str, Any]] = []
    recs_ara: List[Dict[str, Any]] = []
    recs_sup: List[Dict[str, Any]] = []

    t_all = time.time()
    with tempfile.TemporaryDirectory(prefix="gfs_cloud_") as td:
        tmp_f = Path(td) / "g.grib2"
        for idx, step_h in enumerate(steps, start=1):
            t_s = time.time()
            save_ara = (step_h <= 144 and step_h % 6 == 0) or (144 < step_h <= 240 and step_h % 12 == 0)
            save_sup = (step_h % 6 == 0)

            f_url = f"{base_url}/gfs.t{hh}z.pgrb2.0p25.f{step_h:03d}"
            raw_idx = http_get_bytes(f_url + ".idx", timeout=18, retries=3)
            if not raw_idx:
                continue
            rows = parse_noaa_idx(raw_idx.decode("utf-8", errors="ignore"))

            jobs: List[Tuple[str, Any, str]] = []
            for key, vc, lv in targets:
                m = next(
                    (r for r in rows if r["var"] == vc and (r["level"] == lv or (lv == "entire atmosphere" and r["level"].startswith("entire atmosphere")))),
                    None,
                )
                if m:
                    jobs.append((key, None, f"bytes={m['start']}-{m['end'] if m['end'] is not None else ''}"))

            if step_h > 0:
                for pk, vc in (("tp3", "APCP"), ("cp3", "ACPCP")):
                    pm = match_precip_msg(rows, vc, step_h)
                    if pm:
                        s_h, e_h, mr = pm
                        jobs.append((pk, (s_h, e_h), f"bytes={mr['start']}-{mr['end'] if mr['end'] is not None else ''}"))

            blobs: List[Tuple[str, Any, bytes]] = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {ex.submit(http_get_bytes, f_url, j[2], 28, 3): j for j in jobs}
                for fut in as_completed(fut_map):
                    j = fut_map[fut]
                    b = fut.result()
                    if b:
                        blobs.append((j[0], j[1], b))

            all_cfgs = [
                ("yemen", REGIONS["yemen"], 1, True, recs_yem),
                ("arabia", REGIONS["arabia_hd"], 1, save_ara, recs_ara),
                ("super", REGIONS["super_region"], 2, save_sup, recs_sup),
            ]
            reg_fields: Dict[str, Dict[str, np.ndarray]] = {c[0]: {} for c in all_cfgs}

            for key, pmeta, raw_b in blobs:
                da = decode_grib_message(raw_b, tmp_f)
                if da is None:
                    continue
                for r_key, bbox, st_div, should_save, _ in all_cfgs:
                    # الأمطار تُفك كل 3س للجميع لضمان عدم ضياع أي ملم عند حفظ نافذة 6س/12س
                    if not should_save and key not in ("tp3", "cp3"):
                        continue
                    arr, la, ln = fast_crop_global_da(da, bbox, st_div)
                    if lats_out[r_key] is None:
                        lats_out[r_key], lngs_out[r_key] = la, ln
                    rf = reg_fields[r_key]
                    if key in ("tp3", "cp3"):
                        s_h, e_h = pmeta
                        a_pos = np.maximum(0.0, arr)
                        buck = p_buck[r_key] if key == "tp3" else c_buck[r_key]
                        if e_h - s_h == 3:
                            inc = a_pos
                        elif s_h in buck:
                            inc = np.maximum(0.0, a_pos - buck[s_h])
                        else:
                            inc = a_pos
                        buck[s_h] = a_pos.copy()
                        w_dict = tp_win if key == "tp3" else cp_win
                        w_dict[r_key] = inc.copy() if w_dict[r_key] is None else (w_dict[r_key] + inc)
                    elif key in ("skt", "t2m", "soil_t", "t500", "t700", "t850"):
                        rf[key] = arr - 273.15
                    elif key == "msl":
                        rf[key] = arr / 100.0
                    elif key == "gust10":
                        rf[key] = np.maximum(0.0, arr * 3.6)
                    elif key == "z500":
                        rf[key] = arr / 10.0
                    elif key == "cin":
                        rf[key] = np.abs(arr)
                    elif key in ("rh", "r850", "r700", "r500", "tcc"):
                        rf[key] = np.clip(arr, 0.0, 100.0)
                    elif key in ("cape", "tcwv", "lightning"):
                        rf[key] = np.maximum(0.0, arr)
                    else:
                        rf[key] = arr

            valid_utc = init_dt + timedelta(hours=step_h)
            for r_key, _, _, should_save, target_list in all_cfgs:
                if not should_save:
                    continue
                rf = reg_fields[r_key]
                if "t2m" not in rf:
                    continue
                if "dlw" in rf and "ulw" in rf:
                    rf["lwnet"] = (rf["dlw"] - rf.pop("ulw")).astype(np.float32)
                else:
                    rf.pop("ulw", None)

                tp_inc = tp_win[r_key] if tp_win[r_key] is not None else np.zeros_like(rf["t2m"])
                rf["tp3"] = tp_inc.copy()
                tp_win[r_key] = np.zeros_like(rf["t2m"])
                tp_run[r_key] = tp_inc.copy() if tp_run[r_key] is None else (tp_run[r_key] + tp_inc)
                rf["tp_acc"] = tp_run[r_key].copy()

                if cp_win[r_key] is not None:
                    rf["cp3"] = cp_win[r_key].copy()
                compute_cb_and_cp(rf, rf.get("cape"), rf.get("cin"))
                cp_inc = rf.get("cp3", np.zeros_like(rf["t2m"]))
                cp_win[r_key] = np.zeros_like(rf["t2m"])
                cp_run[r_key] = cp_inc.copy() if cp_run[r_key] is None else (cp_run[r_key] + cp_inc)
                rf["cp_acc"] = cp_run[r_key].copy()

                target_list.append(make_step_record(step_h, valid_utc, rf))

            if idx % 15 == 0 or idx == 1 or idx == len(steps):
                print(f"   [GFS] {idx:03d}/{len(steps)} (+{step_h:03d}h) — {len(blobs)} حقل في {time.time()-t_s:.1f}ث")

    if not recs_yem or lats_out["yemen"] is None:
        raise RuntimeError("لم تُستخرج خطوات كافية من GFS.")

    print(f"   ✅ اكتمل GFS في {time.time()-t_all:.0f}ث | اليمن 121 خطوة 3س • الجزيرة 0.25° • الشامل 0.5°")
    m_yem = pack_model("gfs", "GFS 25km (15d • 3h)", "NOAA GFS 0.25° Direct (All 15d 3-Hourly)", init_dt, lats_out["yemen"], lngs_out["yemen"], recs_yem)
    m_ara = pack_model("gfs", "GFS 25km (HD)", "NOAA GFS 0.25° Direct (Arabia & Levant HD)", init_dt, lats_out["arabia"], lngs_out["arabia"], recs_ara)
    m_sup = pack_model("gfs", "GFS ~55km (15d • 6h)", "NOAA GFS 0.25° Direct (Super-Region 6h)", init_dt, lats_out["super"], lngs_out["super"], recs_sup)
    return m_yem, m_ara, m_sup


# =============================================================================
# 5. المحرك الثالث: DWD ICON Global v1 (~13 km CCSDS) فوق اليمن
# =============================================================================
def fetch_icon_yemen_13km(cache_dir: Path, max_days: int = 7, workers: int = 6) -> Dict[str, Any]:
    if not HAS_SCIPY:
        raise RuntimeError("scipy غير متوفرة لبناء cKDTree الخاص بنموذج ICON.")
    sess = get_session()
    r = sess.get("https://opendata.dwd.de/weather/nwp/v1/m/icon/p/TOT_PREC/r/", headers=HEADERS, timeout=18)
    r.raise_for_status()
    toks = sorted(set(re.findall(r'href="(\d{4}-\d{2}-\d{2}T\d{2}(?::|%3A)00)/?"', r.text)), reverse=True)
    run_enc = init_dt = None
    for tok in toks[:8]:
        enc = tok.replace(":", "%3A")
        try:
            if sess.head(f"https://opendata.dwd.de/weather/nwp/v1/m/icon/p/TOT_PREC/r/{enc}/s/PT072H00M.grib2", headers=HEADERS, timeout=8).status_code == 200:
                run_enc = enc
                init_dt = datetime.strptime(tok.replace("%3A", ":"), "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
                break
        except Exception:
            continue
    if not run_enc or not init_dt:
        raise RuntimeError("تعذّرت دورة DWD ICON v1.")

    max_h = min(180, max_days * 24)
    steps = list(range(0, min(max_h, 78) + 1, 3))
    if max_h > 78:
        steps.extend(range(84, max_h + 1, 6))

    print(f"\n🇩🇪 [DWD ICON ~13km] الدورة {init_dt.strftime('%Y-%m-%d %HZ')} • {len(steps)} خطوة • {workers} مسارات")
    bbox = REGIONS["yemen"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    coord_file = cache_dir / "dwd_icon_r03b07_coords_v1.npz"

    with tempfile.TemporaryDirectory(prefix="icon_cloud_") as td:
        tmp_f = Path(td) / "i.grib2"
        if coord_file.exists():
            z = np.load(coord_file)
            ala, aln = z["lats"], z["lngs"]
        else:
            coords_raw: Dict[str, np.ndarray] = {}
            for k in ("CLAT", "CLON"):
                b = http_get_bytes(f"https://opendata.dwd.de/weather/nwp/v1/m/icon/p/{k}/r/{run_enc}/s/PT000H00M.grib2", timeout=60, retries=3)
                if not b:
                    raise RuntimeError(f"فشل تحميل {k} لنموذج ICON.")
                tmp_f.write_bytes(b)
                ds = cfgrib.open_dataset(str(tmp_f), backend_kwargs={"indexpath": ""})
                coords_raw[k] = np.asarray(ds[next(iter(ds.data_vars))].values, dtype=np.float32).ravel()
                ds.close()
            ala, aln = coords_raw["CLAT"], coords_raw["CLON"]
            if float(np.nanmax(np.abs(ala))) <= 3.2:
                ala = np.rad2deg(ala)
                aln = np.rad2deg(aln)
            aln = np.where(aln > 180.0, aln - 360.0, aln).astype(np.float32)
            np.savez(coord_file, lats=ala, lngs=aln)

        mk = (ala >= bbox["lat_min"] - 0.35) & (ala <= bbox["lat_max"] + 0.35) & (aln >= bbox["lng_min"] - 0.35) & (aln <= bbox["lng_max"] + 0.35)
        lidx = np.nonzero(mk)[0]
        dla = np.round(np.arange(bbox["lat_min"], bbox["lat_max"] + 1e-6, 0.12), 3)
        dln = np.round(np.arange(bbox["lng_min"], bbox["lng_max"] + 1e-6, 0.12), 3)
        gl, gn = np.meshgrid(dla, dln, indexing="ij")
        _, nn = cKDTree(np.column_stack([ala[lidx], aln[lidx]])).query(np.column_stack([gl.ravel(), gn.ravel()]))

        pmap = [
            ("t2m", "T_2M"), ("skt", "T_G"), ("rh", "RELHUM_2M"),
            ("u10", "U_10M"), ("v10", "V_10M"), ("gust10", "VMAX_10M"),
            ("msl", "PMSL"), ("tp_acc", "TOT_PREC"), ("tcc", "CLCT"),
            ("tcwv", "TQV"), ("cape", "CAPE_ML"), ("cin", "CIN_ML"),
        ]
        prev_tp = cp_acc = None
        recs: List[Dict[str, Any]] = []
        t_all = time.time()

        for idx, step_h in enumerate(steps, start=1):
            jobs = [
                (fk, dp, f"https://opendata.dwd.de/weather/nwp/v1/m/icon/p/{dp}/r/{run_enc}/s/PT{step_h:03d}H00M.grib2")
                for fk, dp in pmap
                if not (dp == "TOT_PREC" and step_h == 0)
            ]
            blobs: List[Tuple[str, bytes]] = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {ex.submit(http_get_bytes, j[2], None, 32, 3): j[0] for j in jobs}
                for fut in as_completed(fut_map):
                    fk = fut_map[fut]
                    b = fut.result()
                    if b:
                        blobs.append((fk, b))

            rf: Dict[str, np.ndarray] = {}
            for fk, raw_b in blobs:
                tmp_f.write_bytes(raw_b)
                try:
                    ds = cfgrib.open_dataset(str(tmp_f), backend_kwargs={"indexpath": ""})
                    vv = np.asarray(ds[next(iter(ds.data_vars))].values, dtype=np.float32).ravel()
                    ds.close()
                    # حماية ضد قيم الحافة غير المقنعة (9999 / القيم الشاذة) في ملفات ICON v1
                    a = vv[lidx][nn].reshape((len(dla), len(dln)))
                    a = np.where(np.abs(a) > 1e6, np.nan, a)
                    if fk in ("t2m", "skt"):
                        a = np.where((a < 180.0) | (a > 360.0), np.nan, a - 273.15)
                        rf[fk] = a
                    elif fk == "msl":
                        rf[fk] = a / 100.0
                    elif fk == "gust10":
                        rf[fk] = np.maximum(0.0, a * 3.6)
                    elif fk in ("rh", "tcc"):
                        rf[fk] = np.clip(a, 0.0, 100.0)
                    elif fk == "cin":
                        rf[fk] = np.abs(a)
                    else:
                        rf[fk] = np.where(a > 5000.0, np.nan, np.maximum(0.0, a))
                except Exception:
                    continue

            if "t2m" not in rf:
                continue
            if "tp_acc" in rf:
                rf["tp3"] = rf["tp_acc"] if prev_tp is None else np.maximum(0.0, rf["tp_acc"] - prev_tp)
                prev_tp = rf["tp_acc"].copy()
            else:
                rf["tp3"] = np.zeros_like(rf["t2m"])
                rf["tp_acc"] = prev_tp.copy() if prev_tp is not None else np.zeros_like(rf["t2m"])

            compute_cb_and_cp(rf, rf.get("cape"), rf.get("cin"))
            cp_cur = rf.get("cp3", np.zeros_like(rf["t2m"]))
            cp_acc = cp_cur.copy() if cp_acc is None else (cp_acc + cp_cur)
            rf["cp_acc"] = cp_acc.copy()
            recs.append(make_step_record(step_h, init_dt + timedelta(hours=step_h), rf))

            if idx % 10 == 0 or idx == 1 or idx == len(steps):
                print(f"   [ICON] {idx:02d}/{len(steps)} (+{step_h:03d}h) — {len(blobs)} حقل")

    if not recs:
        raise RuntimeError("تعذّرت بيانات ICON.")
    print(f"   ✅ اكتمل ICON 13km ({len(recs)} خطوة) في {time.time()-t_all:.0f}ث")
    return pack_model("icon", "ICON 13km (7d)", "DWD ICON Global v1 Direct (CCSDS ~13km)", init_dt, dla, dln, recs)


# =============================================================================
# 6. المحرك الرابع: NOAA CFSv2 (45 يوماً — مع رطوبة حقيقية من q2m)
# =============================================================================
def fetch_cfsv2_45d(mode: str = "daily") -> Dict[str, Any]:
    sess = get_session()
    now_u = datetime.now(timezone.utc)
    init_dt = host = None
    for bh in range(6, 120, 6):
        c = (now_u - timedelta(hours=bh)).replace(minute=0, second=0, microsecond=0)
        if c.hour not in (0, 6, 12, 18):
            continue
        for h in ("https://noaa-cfs-pds.s3.amazonaws.com", "https://noaacfs.blob.core.windows.net/cfs"):
            iu = f"{h}/cfs.{c.strftime('%Y%m%d')}/{c.hour:02d}/time_grib_01/prate.01.{c.strftime('%Y%m%d')}{c.hour:02d}.daily.grb2.idx"
            try:
                if sess.head(iu, headers=HEADERS, timeout=8).status_code == 200:
                    init_dt, host = c, h
                    break
            except Exception:
                continue
        if init_dt:
            break
    if not init_dt:
        raise RuntimeError("تعذّر العثور على دورة NOAA CFSv2.")

    vlist = ["prate", "cprat", "tmp2m", "tmpsfc", "q2m", "prmsl", "pwat", "z500", "t500", "t850"]
    print(f"\n🟣 [NOAA CFSv2 45d ({mode})] الدورة {init_dt.strftime('%Y-%m-%d %HZ')}")

    bbox = REGIONS["super_region"]
    acc: Dict[str, np.ndarray] = {}
    lats_ref: Optional[np.ndarray] = None
    lngs_ref: Optional[np.ndarray] = None
    ymd, hh = init_dt.strftime("%Y%m%d"), f"{init_dt.hour:02d}"

    with tempfile.TemporaryDirectory(prefix="cfs_cloud_") as td:
        tmp_f = Path(td) / "c.grb2"
        for vn in vlist:
            u = f"{host}/cfs.{ymd}/{hh}/time_grib_01/{vn}.01.{ymd}{hh}.daily.grb2"
            ir = http_get_bytes(u + ".idx", timeout=18, retries=3)
            if not ir:
                continue
            rows = parse_noaa_idx(ir.decode("utf-8", errors="ignore"))
            cut = None
            for r in rows:
                ns = [int(x) for x in re.findall(r"(\d+)\s*(?:hour|hr)", r["ftime"])]
                if (max(ns) if ns else 0) <= 1080:
                    cut = r["end"]
                elif cut is not None:
                    break
            raw = http_get_bytes(u, f"bytes=0-{cut}" if cut else None, timeout=60, retries=3)
            if not raw:
                continue
            tmp_f.write_bytes(raw)
            try:
                ds_list = cfgrib.open_datasets(str(tmp_f), backend_kwargs={"indexpath": ""})
                da = ds_list[0][next(iter(ds_list[0].data_vars))]
                lat_n = "latitude" if "latitude" in da.coords else "lat"
                lon_n = "longitude" if "longitude" in da.coords else "lon"
                if float(np.nanmax(da.coords[lon_n].values)) > 180.0 and (bbox["lng_min"] < 0 or bbox["lng_max"] > 180):
                    da = da.assign_coords({lon_n: (((da.coords[lon_n] + 180.0) % 360.0) - 180.0)}).sortby(lon_n)
                la_all = np.asarray(da.coords[lat_n].values, dtype=np.float64)
                lat_desc = bool(la_all[0] > la_all[-1])
                lat_sl = slice(bbox["lat_max"] + 1.0, bbox["lat_min"] - 1.0) if lat_desc else slice(bbox["lat_min"] - 1.0, bbox["lat_max"] + 1.0)
                sub = da.sel({lat_n: lat_sl, lon_n: slice(bbox["lng_min"] - 1.0, bbox["lng_max"] + 1.0)})
                if lat_desc:
                    sub = sub.sortby(lat_n)

                if lats_ref is None:
                    lats_ref = np.asarray(sub.coords[lat_n].values, dtype=np.float64)
                    lngs_ref = np.asarray(sub.coords[lon_n].values, dtype=np.float64)
                elif sub.shape[-2:] != (len(lats_ref), len(lngs_ref)):
                    sub = sub.interp({lat_n: lats_ref, lon_n: lngs_ref}, method="nearest")

                vals = np.asarray(sub.values, dtype=np.float32)
                if vals.ndim == 2:
                    vals = vals[np.newaxis, :, :]
                acc[vn] = vals
                for d in ds_list:
                    d.close()
                print(f"   [CFSv2] {vn}: shape={vals.shape}")
            except Exception as err:
                print(f"   [CFSv2] تخطّي {vn}: {err}")

    if "prate" not in acc or lats_ref is None or lngs_ref is None:
        raise RuntimeError("تعذّرت بيانات CFSv2 الأساسية.")

    n_steps_6h = min(180, acc["prate"].shape[0])
    tp_a = np.zeros((len(lats_ref), len(lngs_ref)), dtype=np.float32)
    cp_a = np.zeros_like(tp_a)
    recs: List[Dict[str, Any]] = []

    if mode == "6h":
        for i6 in range(n_steps_6h):
            tpd = np.maximum(0.0, acc["prate"][i6] * 21600.0).astype(np.float32)
            cpd = np.maximum(0.0, acc["cprat"][i6] * 21600.0).astype(np.float32) if "cprat" in acc and i6 < acc["cprat"].shape[0] else tpd * 0.45
            tp_a += tpd; cp_a += cpd
            rf: Dict[str, np.ndarray] = {"tp3": tpd, "tp_acc": tp_a.copy(), "cp3": cpd, "cp_acc": cp_a.copy()}
            if "tmp2m" in acc and i6 < acc["tmp2m"].shape[0]: rf["t2m"] = acc["tmp2m"][i6] - 273.15
            if "tmpsfc" in acc and i6 < acc["tmpsfc"].shape[0]: rf["skt"] = acc["tmpsfc"][i6] - 273.15
            if "prmsl" in acc and i6 < acc["prmsl"].shape[0]: rf["msl"] = acc["prmsl"][i6] / 100.0
            if "q2m" in acc and "t2m" in rf and i6 < acc["q2m"].shape[0]:
                rf["rh"] = compute_rh_from_q(rf["t2m"], acc["q2m"][i6], rf.get("msl", 1013.25))
            if "pwat" in acc and i6 < acc["pwat"].shape[0]: rf["tcwv"] = np.maximum(0.0, acc["pwat"][i6])
            if "z500" in acc and i6 < acc["z500"].shape[0]: rf["z500"] = acc["z500"][i6] / 10.0
            if "t500" in acc and i6 < acc["t500"].shape[0]: rf["t500"] = acc["t500"][i6] - 273.15
            if "t850" in acc and i6 < acc["t850"].shape[0]: rf["t850"] = acc["t850"][i6] - 273.15
            compute_cb_and_cp(rf)
            recs.append(make_step_record((i6 + 1) * 6, init_dt + timedelta(hours=(i6 + 1) * 6), rf, is_daily=False))
        label = "CFSv2 45d (6h)"
    else:
        n_d = max(1, n_steps_6h // 4)
        for d_i in range(n_d):
            s0, s1 = d_i * 4, (d_i + 1) * 4
            tpd = np.maximum(0.0, np.nansum(acc["prate"][s0:s1], axis=0) * 21600.0).astype(np.float32)
            cpd = np.maximum(0.0, np.nansum(acc["cprat"][s0:s1], axis=0) * 21600.0).astype(np.float32) if "cprat" in acc and s0 < acc["cprat"].shape[0] else tpd * 0.45
            tp_a += tpd; cp_a += cpd
            rf = {"tp3": tpd, "tp_acc": tp_a.copy(), "cp3": cpd, "cp_acc": cp_a.copy()}
            if "tmp2m" in acc and s0 < acc["tmp2m"].shape[0]: rf["t2m"] = np.nanmean(acc["tmp2m"][s0:s1], axis=0) - 273.15
            if "tmpsfc" in acc and s0 < acc["tmpsfc"].shape[0]: rf["skt"] = np.nanmin(acc["tmpsfc"][s0:s1], axis=0) - 273.15
            if "prmsl" in acc and s0 < acc["prmsl"].shape[0]: rf["msl"] = np.nanmean(acc["prmsl"][s0:s1], axis=0) / 100.0
            if "q2m" in acc and "t2m" in rf and s0 < acc["q2m"].shape[0]:
                rf["rh"] = compute_rh_from_q(rf["t2m"], np.nanmean(acc["q2m"][s0:s1], axis=0), rf.get("msl", 1013.25))
            if "pwat" in acc and s0 < acc["pwat"].shape[0]: rf["tcwv"] = np.maximum(0.0, np.nanmean(acc["pwat"][s0:s1], axis=0))
            if "z500" in acc and s0 < acc["z500"].shape[0]: rf["z500"] = np.nanmean(acc["z500"][s0:s1], axis=0) / 10.0
            if "t500" in acc and s0 < acc["t500"].shape[0]: rf["t500"] = np.nanmean(acc["t500"][s0:s1], axis=0) - 273.15
            if "t850" in acc and s0 < acc["t850"].shape[0]: rf["t850"] = np.nanmean(acc["t850"][s0:s1], axis=0) - 273.15
            vu = init_dt + timedelta(days=d_i + 1)
            compute_cb_and_cp(rf)
            recs.append(make_step_record((d_i + 1) * 24, vu, rf, is_daily=True, custom_label=f"{vu.astimezone(YEMEN_TZ).strftime('%Y-%m-%d')} (CFSv2 يوم {d_i+1})"))
        label = f"CFSv2 ({len(recs)}d)"

    return pack_model("cfsv2", label, f"NOAA CFSv2 Direct (~100km, {mode})", init_dt, lats_ref, lngs_ref, recs)


# =============================================================================
# 7. التشغيل الرئيسي
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="بناء حزم الطقس فائقة الدقة المضغوطة في GitHub Actions")
    p.add_argument("--out-dir", default="dist")
    p.add_argument("--ecmwf-resol", choices=["0p1", "0p25"], default="0p1")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--days", type=int, default=15)
    p.add_argument("--skip-cfs", action="store_true")
    p.add_argument("--skip-icon", action="store_true")
    p.add_argument("--cfs-mode", choices=["daily", "6h"], default="daily")
    p.add_argument("--icon-cache-dir", default=".icon_cache")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    manifest_items: List[Dict[str, Any]] = []
    arabia_models: Dict[str, Any] = {}
    super_models: Dict[str, Any] = {}
    errors: List[str] = []

    # 1) ECMWF Open Data (0.1° ~9km اليمن + ~0.2° الجزيرة والشام + ~0.5° الشامل)
    try:
        ec_y6, ec_y15, ec_ara, ec_sup = fetch_ecmwf_tri_region(
            pref_res=args.ecmwf_resol, workers=args.workers, max_days=args.days
        )
        manifest_items.append(save_bundle_gz(out_dir / "yemen_9km_6d_3h.json.gz", "yemen", "اليمن 9كم — 6 أيام (كل 3س)", {"ecmwf": ec_y6}))
        del ec_y6
        manifest_items.append(save_bundle_gz(out_dir / "yemen_9km_15d_full.json.gz", "yemen", "اليمن 9كم — 15 يوماً (كامل)", {"ecmwf": ec_y15}))
        del ec_y15
        arabia_models["ecmwf"] = ec_ara
        super_models["ecmwf"] = ec_sup
    except Exception as err:
        msg = f"ECMWF failed: {err}"
        print(f"❌ {msg}")
        errors.append(msg)

    # 2) NOAA GFS 0.25° (كل 3س كاملة لـ 15 يوماً + الجزيرة HD + الشامل 6س)
    try:
        gfs_y, gfs_a, gfs_s = fetch_gfs_tri_region(workers=args.workers + 2, max_days=args.days)
        manifest_items.append(save_bundle_gz(out_dir / "yemen_gfs_15d_3h.json.gz", "yemen", "اليمن GFS 25كم — 15 يوماً (كل 3س)", {"gfs": gfs_y}))
        del gfs_y
        arabia_models["gfs"] = gfs_a
        super_models["gfs"] = gfs_s
    except Exception as err:
        msg = f"GFS failed: {err}"
        print(f"❌ {msg}")
        errors.append(msg)

    # 3) حزمة الجزيرة العربية والشام والبحر الأحمر عالية الدقة (~22-27 كم!)
    if arabia_models:
        manifest_items.append(save_bundle_gz(out_dir / "arabia_hd_0p2_10d.json.gz", "arabia_hd", "الجزيرة والشام HD (~22كم) — 10 أيام", arabia_models))
        arabia_models.clear()

    # 4) حزمة النطاق الشامل (الجزيرة + المتوسط + شرق أفريقيا + شمال المحيط الهندي)
    if super_models:
        manifest_items.append(save_bundle_gz(out_dir / "super_region_15d.json.gz", "super_region", "النطاق الشامل وشرق أفريقيا — 15 يوماً", super_models))
        super_models.clear()

    # 5) DWD ICON Global v1 (~13 km لليمن — اختياري)
    if not args.skip_icon:
        try:
            ic_y = fetch_icon_yemen_13km(Path(args.icon_cache_dir), max_days=min(7, args.days), workers=max(4, args.workers - 2))
            manifest_items.append(save_bundle_gz(out_dir / "yemen_icon_13km_7d.json.gz", "yemen", "اليمن ICON الألماني 13كم — 7 أيام", {"icon": ic_y}))
            del ic_y
        except Exception as err:
            msg = f"ICON failed: {err}"
            print(f"⚠️ {msg}")
            errors.append(msg)

    # 6) NOAA CFSv2 (45 يوماً ممتدة + رطوبة حقيقية)
    if not args.skip_cfs:
        try:
            cfs_m = fetch_cfsv2_45d(mode=args.cfs_mode)
            fname = "cfsv2_45d_6h.json.gz" if args.cfs_mode == "6h" else "cfsv2_45d_daily.json.gz"
            lbl = "التوقعات الممتدة 45 يوماً (كل 6س)" if args.cfs_mode == "6h" else "التوقعات الممتدة 45 يوماً (يومي)"
            manifest_items.append(save_bundle_gz(out_dir / fname, "super_region", lbl, {"cfsv2": cfs_m}))
        except Exception as err:
            msg = f"CFSv2 failed: {err}"
            print(f"❌ {msg}")
            errors.append(msg)

    if not manifest_items:
        print("❌ لم يتم إنشاء أي ملف بنجاح!")
        sys.exit(1)

    now_ye = datetime.now(YEMEN_TZ).strftime("%Y-%m-%d %H:%M GMT+03")
    repo_slug = os.environ.get("GITHUB_REPOSITORY", "USERNAME/REPO")
    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_yemen": now_ye,
        "build_seconds": round(time.time() - t0, 1),
        "repo": repo_slug,
        "files": manifest_items,
        "errors": errors,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    notes = [
        f"### أحدث حزم الطقس التلقائية فائقة الدقة — آخر بناء: `{now_ye}`",
        f"- زمن البناء السحابي الكلي: **{manifest['build_seconds']} ثانية**",
        "",
        "| الملف | الوصف | النماذج | دورة المصدر (UTC) | الشبكة | الخطوات | الحجم | رابط |",
        "| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :--- |",
    ]
    for it in manifest_items:
        url = f"https://github.com/{repo_slug}/releases/download/latest/{it['file']}"
        init_disp = it.get("init_time_utc", "-").replace("T", " ").replace(":00Z", "Z")
        notes.append(
            f"| `{it['file']}` | {it['title_ar']} | {', '.join(it['models'])} | `{init_disp}` | {it['grid']} | {it['steps']} | **{it['size_mb']} MB** | [تنزيل]({url}) |"
        )
    if errors:
        notes.append("")
        notes.append("⚠️ **تنبيهات:** " + " | ".join(errors))
    (out_dir / "RELEASE_NOTES.md").write_text("\n".join(notes), encoding="utf-8")

    print(f"\n✅ اكتمل البناء السحابي بنجاح خلال {manifest['build_seconds']}ث ({len(manifest_items)} ملفات جاهزة).")


if __name__ == "__main__":
    main()
