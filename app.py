# -*- coding: utf-8 -*-
"""
==============================================================================
 🚸 안심 반딧불이 — 대전 학원가 안심 귀갓길 네비게이션 (프로토타입)
==============================================================================
 공공데이터(CCTV·가로등·학원·인구)를 활용해, 학원에서 집까지
 '최단 경로'가 아닌 '가장 안전한 경로(CCTV·가로등 밀집 경로)'를
 추천해 주는 Streamlit 웹 서비스입니다.

 [실행 방법]
   1) 패키지 설치:
      pip install streamlit streamlit-folium folium osmnx networkx pandas scipy geopy
   2) 실행:
      streamlit run app.py

 [사용 데이터] (app.py와 같은 폴더에 위치)
   - CCTV정보_대전광역시.csv
   - 대전광역시_가로등 현황_20221201.csv
   - 학원교습소정보_2026년06월30일기준.csv   (전국 → 대전만 필터링)
   - 행정안전부_지역별(행정동) 성별 연령별 주민등록 인구수_20260630.csv (전국 → 대전만 필터링)
==============================================================================
"""

import os
import re
import time
import datetime
import unicodedata

import numpy as np
import pandas as pd
import streamlit as st
import folium
import networkx as nx
import osmnx as ox
from scipy.spatial import cKDTree          # 공간 근접 탐색 최적화용 KD-Tree
from streamlit_folium import st_folium     # Folium 지도를 Streamlit에 렌더링
from geopy.geocoders import Nominatim      # 주소 → 위경도 변환(지오코딩)

# ─────────────────────────────────────────────────────────────────────────────
# 0. 전역 설정 (안전 가중치 튜닝 파라미터)
# ─────────────────────────────────────────────────────────────────────────────
SEARCH_RADIUS_M = 50      # 길(도로) 반경 몇 m 이내의 방범 시설을 셀 것인가
W_CCTV = 0.60             # CCTV 1지점당 통과 비용 할인 계수 (가로등보다 높게)
W_LIGHT = 0.15            # 가로등 1개당 통과 비용 할인 계수
MAX_DISCOUNT = 4.0        # 할인 상한 (비용이 최대 1/5 까지만 줄도록 제한)
NIGHT_BOOST = 1.6         # '하원 시간 집중 안심 모드'에서 안전 가중치 증폭 배수
WALK_SPEED_M_PER_MIN = 67 # 도보 속도(약 4km/h) → 예상 소요 시간 계산용

# 대전 대략 범위 (좌표 이상치 제거 + 지오코딩 결과 검증용)
DAEJEON_BOUNDS = dict(lat_min=36.10, lat_max=36.55, lon_min=127.20, lon_max=127.60)
DAEJEON_GU = ["동구", "중구", "서구", "유성구", "대덕구"]

# 위경도(도) → 대략적 미터 변환 계수 (대전 위도 36.35° 기준)
#   위도 1도 ≈ 110,950m, 경도 1도 ≈ 111,320 × cos(36.35°) ≈ 89,660m
M_PER_DEG_LAT = 110_950.0
M_PER_DEG_LON = 89_660.0

st.set_page_config(page_title="안심 반딧불이", page_icon="🚸", layout="wide")


# ─────────────────────────────────────────────────────────────────────────────
# 1. 유틸리티: 파일 찾기 / CSV 인코딩 자동 판별
# ─────────────────────────────────────────────────────────────────────────────
def find_file(*name_candidates: str) -> str:
    """
    파일명이 조금씩 달라도(예: 'TalkFile_' 접두사, '.csv.csv' 이중 확장자,
    카카오톡 전송 파일의 NFD 자모 분리 한글) 찾아내도록,
    폴더 안 파일명을 유니코드 NFC로 정규화한 뒤 부분 일치로 탐색한다.
    앱 폴더와 data/ 하위 폴더(배포용 구조)를 모두 탐색한다.
    """
    base = os.path.dirname(os.path.abspath(__file__))
    dirs = [d for d in (os.path.join(base, "data"), base) if os.path.isdir(d)]
    for name in name_candidates:
        want = unicodedata.normalize("NFC", name)
        stem = unicodedata.normalize("NFC", os.path.splitext(name)[0])
        # ① 정확히 같은 이름 → ② 이름을 포함하는 파일(접두사/이중확장자 대응) 순
        for d in dirs:
            for f in os.listdir(d):
                if unicodedata.normalize("NFC", f) == want:
                    return os.path.join(d, f)
        for d in dirs:
            for f in os.listdir(d):
                if stem in unicodedata.normalize("NFC", f):
                    return os.path.join(d, f)
    raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {name_candidates[0]}")


def read_csv_any(path: str, **kwargs) -> pd.DataFrame:
    """한글 공공데이터 CSV의 인코딩(cp949 / utf-8-sig)을 자동으로 판별해 읽는다."""
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, f"인코딩 판별 실패: {path}")


def in_daejeon(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """좌표가 대전 범위 안에 있는지 여부 (0,0 같은 이상치 제거용)."""
    b = DAEJEON_BOUNDS
    return lat.between(b["lat_min"], b["lat_max"]) & lon.between(b["lon_min"], b["lon_max"])


def extract_gu(text_series: pd.Series) -> pd.Series:
    """주소/행정구역 문자열에서 대전 5개 구 이름만 추출한다."""
    return text_series.astype(str).str.extract(f"({'|'.join(DAEJEON_GU)})")[0]


# ─────────────────────────────────────────────────────────────────────────────
# 2. 데이터 로딩 & 전처리  (@st.cache_data 로 재실행 시 로딩 시간 최소화)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="📷 CCTV 데이터 로딩 중...")
def load_cctv() -> pd.DataFrame:
    """대전광역시 CCTV: 위경도·카메라대수 사용, 결측/이상 좌표 제거."""
    path = find_file("cctv.csv", "CCTV정보_대전광역시.csv")
    df = read_csv_any(path)
    # 원본 컬럼명(WGS84위도/WGS84경도)과 전처리본 컬럼명(위도/경도) 모두 대응
    lat_col = "WGS84위도" if "WGS84위도" in df.columns else "위도"
    lon_col = "WGS84경도" if "WGS84경도" in df.columns else "경도"
    df = df.rename(columns={lat_col: "lat", lon_col: "lon"})
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])              # 결측치 제거
    df = df[in_daejeon(df["lat"], df["lon"])]           # 좌표 이상치 제거
    # 방범 목적 CCTV만 사용 (교통단속·쓰레기단속 등은 안심 경로와 무관하므로 제외)
    if "설치목적구분" in df.columns:
        df = df[df["설치목적구분"].isin(["생활방범", "어린이보호", "차량방범"])]
    # 카메라 대수: 결측이면 1대로 간주
    if "카메라대수" in df.columns:
        df["카메라대수"] = pd.to_numeric(df["카메라대수"], errors="coerce").fillna(1).astype(int)
    else:
        df["카메라대수"] = 1
    # 구 이름 추출 (대시보드 집계용) — 지번주소와 도로명주소를 합쳐서 탐색
    # ※ fillna("") 필수: 한쪽 주소가 결측이면 문자열 결합 결과가 통째로 NaN이 됨
    if "구" not in df.columns:
        empty = pd.Series("", index=df.index)
        addr = (df.get("소재지지번주소", empty).fillna("").astype(str) + " " +
                df.get("소재지도로명주소", empty).fillna("").astype(str))
        df["구"] = extract_gu(addr)
    # 같은 좌표에 카메라 방면별로 중복 등록된 행을 하나의 'CCTV 지점'으로 통합
    # (중복을 안 걸러내면 특정 구의 CCTV 밀도가 몇 배로 부풀어 경로가 왜곡됨)
    df = (df.groupby(["lat", "lon"], as_index=False)
            .agg(카메라대수=("카메라대수", "sum"), 구=("구", "first")))
    return df[["lat", "lon", "카메라대수", "구"]].reset_index(drop=True)


@st.cache_data(show_spinner="💡 가로등 데이터 로딩 중...")
def load_lights() -> pd.DataFrame:
    """대전광역시 가로등: 위경도만 사용, 결측/이상 좌표 제거."""
    path = find_file("lamp.csv", "대전광역시_가로등 현황_20221201.csv")
    df = read_csv_any(path)
    df = df.rename(columns={"위도": "lat", "경도": "lon"})
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    df = df[in_daejeon(df["lat"], df["lon"])]
    gu_col = next((c for c in ("행정읍면동", "구") if c in df.columns), None)
    df["구"] = extract_gu(df[gu_col]) if gu_col != "구" else df["구"]
    return df[["lat", "lon", "구"]].reset_index(drop=True)


@st.cache_data(show_spinner="🏫 학원 데이터 로딩 중...")
def load_academies() -> pd.DataFrame:
    """전국 학원교습소 → '대전광역시교육청' 소속 & 개원 상태만 필터링."""
    path = find_file("academy.csv", "학원교습소정보_2026년06월30일기준.csv")
    df = read_csv_any(path, low_memory=False)
    if "시도교육청명" in df.columns:                       # 원본(전국) 데이터인 경우
        df = df[df["시도교육청명"].astype(str).str.contains("대전")]
        if "등록상태명" in df.columns:                     # 폐원·휴원 제외
            df = df[df["등록상태명"].astype(str).str.strip() == "개원"]
        df["구"] = extract_gu(df["행정구역명"])
    elif "구" not in df.columns:                           # 전처리본 대비 안전장치
        df["구"] = extract_gu(df.get("도로명주소", pd.Series(dtype=str)))
    df = df.dropna(subset=["구"])
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="👨‍👩‍👧 인구 데이터 로딩 중...")
def load_population() -> pd.DataFrame:
    """전국 행정동 인구 → 대전만 필터링, 학령인구(7~18세) 계산."""
    path = find_file("population.csv", "행정안전부_지역별(행정동) 성별 연령별 주민등록 인구수_20260630.csv")
    df = read_csv_any(path, low_memory=False)
    if "시도명" in df.columns:                             # 원본(전국) 데이터인 경우
        df = df[df["시도명"].astype(str).str.contains("대전")].copy()
        df = df.rename(columns={"시군구명": "구", "읍면동명": "행정동", "계": "총인구"})
        # 학령인구(7~18세) = 나이별 남자 + 나이별 여자 컬럼의 합
        age_cols = [c for a in range(7, 19) for c in (f"{a}세남자", f"{a}세여자") if c in df.columns]
        df["학령인구_7_18"] = df[age_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    df["총인구"] = pd.to_numeric(df["총인구"], errors="coerce")
    df = df.dropna(subset=["구", "총인구"])
    return df[["구", "행정동", "총인구", "학령인구_7_18"]].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. 공간 인덱스(KD-Tree) 구축  ★ 핵심 최적화 ★
#    - 수만 개의 CCTV/가로등 좌표를 매번 전수 비교하면 O(도로수 × 시설수)로 느려짐
#    - cKDTree에 미터 단위로 투영해 넣으면 반경 질의가 O(log n) 수준으로 단축됨
# ─────────────────────────────────────────────────────────────────────────────
def to_meters(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """위경도(도) 배열을 대전 기준 근사 평면 좌표(미터)로 변환한다."""
    return np.column_stack((lat * M_PER_DEG_LAT, lon * M_PER_DEG_LON))


@st.cache_resource(show_spinner="🌲 공간 인덱스(KD-Tree) 구축 중...")
def build_kdtrees():
    """CCTV·가로등 KD-Tree를 한 번만 만들어 세션 전체에서 재사용한다."""
    cctv, lights = load_cctv(), load_lights()
    cctv_tree = cKDTree(to_meters(cctv["lat"].values, cctv["lon"].values))
    light_tree = cKDTree(to_meters(lights["lat"].values, lights["lon"].values))
    return cctv_tree, light_tree, cctv, lights


# ─────────────────────────────────────────────────────────────────────────────
# 4. 지오코딩(주소 → 좌표) & 도보 네트워크 다운로드
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def geocode(query: str):
    """
    Geopy(Nominatim)로 주소를 위경도로 변환한다.
    - '대전'이 빠진 주소는 자동으로 붙여서 검색 정확도를 높인다.
    - OSM 지도에 세부 주소가 없으면 단계적으로 완화해 재시도한다:
      전체 주소 → 건물번호 제거 → ○○번길 제거(큰길 기준)
      예) '당디로75번길 5' → '당디로75번길' → '당디로'
    - 모두 실패하거나 대전 밖이면 None을 반환 (호출부에서 예외 처리).
    """
    geolocator = Nominatim(user_agent="ansim_firefly_daejeon_prototype")
    q = query.strip()
    if "대전" not in q:
        q = f"대전광역시 {q}"
    # 단계적 완화 후보 목록 (중복 제거하며 순서 유지)
    candidates = [q]
    no_bldg = re.sub(r"\s+\d+(-\d+)?$", "", q).strip()    # 끝의 건물번호 제거
    if no_bldg and no_bldg not in candidates:
        candidates.append(no_bldg)
    main_road = re.sub(r"\d+번[가-힣]?길$", "", no_bldg).strip()  # ○○번길 제거
    if main_road and main_road not in candidates:
        candidates.append(main_road)
    b = DAEJEON_BOUNDS
    for i, cand in enumerate(candidates):
        if i:
            time.sleep(1.0)     # Nominatim 이용 규칙(초당 1회) 준수
        try:
            loc = geolocator.geocode(cand, timeout=10)
        except Exception:       # 네트워크/서버 오류 → 다음 후보로
            continue
        if loc and (b["lat_min"] <= loc.latitude <= b["lat_max"] and
                    b["lon_min"] <= loc.longitude <= b["lon_max"]):
            return (loc.latitude, loc.longitude, loc.address)
    return None


@st.cache_data(show_spinner=False)
def build_location_options():
    """
    출발지/도착지 드롭다운에 보여줄 선택지 목록을 만든다.
    - 동 목록: 인구 데이터의 행정동에서 숫자를 뗀 이름 (둔산1동 → 둔산동)
    - 학원 목록: '🏫 학원명 — 도로명주소' 형태 (주소로 지오코딩)
    """
    pop, acad = load_population(), load_academies()
    dongs = sorted({
        f"대전 {gu} {re.sub(r'제?[0-9]+동$', '동', str(dong))}"
        for gu, dong in zip(pop["구"], pop["행정동"])
    })
    acads = sorted({
        f"🏫 {str(n).strip()} — {str(a).strip()}"
        for n, a in zip(acad.get("학원명", pd.Series(dtype=str)),
                        acad.get("도로명주소", pd.Series(dtype=str)))
        if pd.notna(n) and pd.notna(a) and str(a).strip()
    })
    return dongs, acads


def resolve_location(selection: str) -> str:
    """드롭다운 선택값을 지오코딩용 주소 문자열로 변환한다."""
    s = str(selection).strip()
    s = s.removeprefix("🕘").strip()          # 최근 검색 표시 제거
    s = s.removeprefix("🏫").strip()          # 학원 표시 제거
    if " — " in s:                             # '학원명 — 주소' → 주소만 사용
        s = s.split(" — ", 1)[1].strip()
    return s


@st.cache_resource(show_spinner="🗺️ 도보 도로망(OSM) 다운로드 중... (최초 1회만 오래 걸립니다)")
def load_walk_graph(center_lat: float, center_lon: float, dist: int) -> nx.MultiDiGraph:
    """출발-도착 중간 지점을 중심으로 반경 dist(m)의 '도보' 도로망을 내려받는다."""
    return ox.graph_from_point((center_lat, center_lon), dist=dist,
                               network_type="walk", simplify=True)


@st.cache_data(show_spinner="🔍 도로별 방범 시설 밀도 계산 중...")
def count_edge_facilities(_G: nx.MultiDiGraph, cache_key: tuple):
    """
    도로망의 '모든 간선(도로 조각)'에 대해 중점 기준 반경 50m 이내의
    CCTV/가로등 개수를 KD-Tree 반경 질의로 한꺼번에 계산한다.
    (cache_key는 그래프 식별용 — 같은 지역이면 재계산하지 않음)
    """
    cctv_tree, light_tree, _, _ = build_kdtrees()
    edges = list(_G.edges(keys=True, data=True))
    # 각 간선의 중점 좌표(노드 u, v의 평균)를 미터 좌표로 변환
    mids = np.array([
        ((_G.nodes[u]["y"] + _G.nodes[v]["y"]) / 2,
         (_G.nodes[u]["x"] + _G.nodes[v]["x"]) / 2)
        for u, v, k, d in edges
    ])
    pts = to_meters(mids[:, 0], mids[:, 1])
    # ★ 핵심: query_ball_point에 좌표 배열을 통째로 넘겨 벡터화 질의 (매우 빠름)
    cctv_hits = cctv_tree.query_ball_point(pts, r=SEARCH_RADIUS_M)
    light_hits = light_tree.query_ball_point(pts, r=SEARCH_RADIUS_M)
    return {
        (u, v, k): (len(cctv_hits[i]), len(light_hits[i]))
        for i, (u, v, k, d) in enumerate(edges)
    }


def apply_safety_weights(G: nx.MultiDiGraph, counts: dict, night_mode: bool) -> None:
    """
    간선마다 '안심 비용(safety_weight)'을 부여한다.
      안심 비용 = 실제 길이 ÷ (1 + 안전 점수)
    → CCTV·가로등이 많은 길일수록 비용이 크게 할인되어,
      조금 멀더라도 밝고 안전한 길이 최적 경로로 선택된다.
    """
    boost = NIGHT_BOOST if night_mode else 1.0            # 야간 모드면 안전 가중치 증폭
    for u, v, k, data in G.edges(keys=True, data=True):
        n_cctv, n_light = counts.get((u, v, k), (0, 0))
        score = (W_CCTV * n_cctv + W_LIGHT * n_light) * boost
        data["safety_weight"] = data["length"] / (1.0 + min(score, MAX_DISCOUNT))


def route_stats(G: nx.MultiDiGraph, route: list, counts: dict):
    """경로의 총 거리(m), 경로 주변 CCTV/가로등 개수를 계산한다."""
    dist = n_cctv = n_light = 0.0
    for u, v in zip(route[:-1], route[1:]):
        # 평행 간선(같은 두 노드를 잇는 여러 도로) 중 가장 짧은 것을 사용
        k, data = min(G[u][v].items(), key=lambda kv: kv[1]["length"])
        dist += data["length"]
        c, l = counts.get((u, v, k), (0, 0))
        n_cctv += c
        n_light += l
    return dist, int(n_cctv), int(n_light)


def nearest_graph_nodes(G: nx.MultiDiGraph, points: list) -> list:
    """
    각 (위도, 경도) 지점에서 가장 가까운 도로망 노드를 찾는다.
    ※ ox.distance.nearest_nodes는 위경도 그래프에서 scikit-learn을 요구하므로,
      배포 환경 의존성을 줄이기 위해 SciPy cKDTree로 직접 구현한다.
    """
    nodes = list(G.nodes)
    coords = to_meters(np.array([G.nodes[n]["y"] for n in nodes]),
                       np.array([G.nodes[n]["x"] for n in nodes]))
    tree = cKDTree(coords)
    pts = to_meters(np.array([p[0] for p in points]),
                    np.array([p[1] for p in points]))
    _, idx = tree.query(pts)
    return [nodes[i] for i in idx]


def facilities_near_route(G, route, tree, df, radius=SEARCH_RADIUS_M):
    """경로 노드들 반경 내의 방범 시설(중복 제거)을 DataFrame으로 반환한다."""
    pts = to_meters(np.array([G.nodes[n]["y"] for n in route]),
                    np.array([G.nodes[n]["x"] for n in route]))
    idx = sorted({i for hits in tree.query_ball_point(pts, r=radius) for i in hits})
    return df.iloc[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 5. 사이드바 — 긴급 안심 기능
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🚸 안심 반딧불이")
    st.caption("대전 학원가 안심 귀갓길 프로젝트")
    st.divider()

    # ① 하원 시간 집중 안심 모드 (21시~23시): 안전 가중치를 증폭
    night_mode = st.toggle("🌙 하원 시간 집중 안심 모드 (21시~23시)",
                           help="야간 하원 시간대에는 CCTV·가로등 가중치를 더 높여 "
                                "안전을 최우선으로 경로를 계산합니다.")
    if night_mode:
        st.info("야간 안심 모드 ON — 안전 가중치를 강화해 경로를 계산합니다.")

    st.divider()

    # ② 가상의 긴급 SOS 버튼 (프로토타입 시연용)
    st.subheader("🆘 긴급 안심")
    guardian = st.text_input("보호자 연락처", placeholder="010-0000-0000")
    if st.button("🚨 긴급 SOS (112 + 보호자 위치 전송)", type="primary",
                 width="stretch"):
        now = datetime.datetime.now().strftime("%H시 %M분")
        st.error(f"🚨 [가상] {now} — 112에 긴급 신고가 접수되었습니다!")
        st.warning(f"📍 [가상] 보호자({guardian or '미등록'})에게 "
                   f"현재 위치가 전송되었습니다.")
    st.caption("※ 본 버튼은 프로토타입 시연용 가상 기능입니다.")


# ─────────────────────────────────────────────────────────────────────────────
# 6. 메인 화면 — 탭 구성 (경로 탐색 / 안전 지수 대시보드)
# ─────────────────────────────────────────────────────────────────────────────
st.title("🚸 안심 반딧불이")
st.markdown("**최단 거리가 아닌, 가장 안전한 거리** — CCTV와 가로등이 밝히는 대전 안심 귀갓길")

tab_route, tab_dash = st.tabs(["🗺️ 안심 경로 탐색", "📊 우리 동네 안전 지수"])

# ═════════════════════════════════════════════════════════════════════════════
# 탭 1) 안심 경로 탐색 및 비교
# ═════════════════════════════════════════════════════════════════════════════
with tab_route:
    # 드롭다운 선택지: 🕘 최근 검색 + 🏫 학원 목록 + 동 목록 (검색·직접 입력 가능)
    dong_opts, acad_opts = build_location_options()
    recent = [f"🕘 {r}" for r in st.session_state.get("recent_locs", [])]

    with st.form("route_form"):
        col1, col2, col3 = st.columns([4, 4, 2])
        start_opts = recent + acad_opts + dong_opts       # 출발지는 학원 목록 우선
        end_opts = recent + dong_opts + acad_opts         # 도착지는 동 목록 우선
        # index=None: 빈 칸으로 시작해 클릭하면 목록, 타이핑하면 바로 검색됨
        start_sel = col1.selectbox(
            "🏫 출발지 (학원)", start_opts, index=None,
            accept_new_options=True,
            placeholder="🔍 학원 이름·동 이름을 검색하세요")
        end_sel = col2.selectbox(
            "🏠 도착지 (집)", end_opts, index=None,
            accept_new_options=True,
            placeholder="🔍 동 이름·주소를 검색하세요")
        col3.markdown("<br>", unsafe_allow_html=True)     # 버튼 높이 정렬용
        submitted = col3.form_submit_button("🔍 경로 찾기", width="stretch")

    if submitted:
        # ── ① 지오코딩 (예외 처리: 주소 인식 실패 시 안내 후 중단) ──────────
        if not start_sel or not end_sel:
            st.error("❌ 출발지와 도착지를 모두 선택(또는 입력)해 주세요.")
            st.stop()
        start = geocode(resolve_location(start_sel))
        end = geocode(resolve_location(end_sel))
        if start is None:
            st.error(f"❌ 출발지 위치를 찾을 수 없습니다: '{start_sel}' — "
                     "'대전 ○구 ○○동'처럼 동 단위로 다시 시도해 보세요.")
            st.stop()
        if end is None:
            st.error(f"❌ 도착지 위치를 찾을 수 없습니다: '{end_sel}' — "
                     "'대전 ○구 ○○동'처럼 동 단위로 다시 시도해 보세요.")
            st.stop()
        # 최근 검색 기록에 저장 (다음 드롭다운에서 🕘 항목으로 표시)
        rec = st.session_state.setdefault("recent_locs", [])
        for raw in (end_sel, start_sel):
            lbl = str(raw).strip().removeprefix("🕘").strip()
            if lbl in rec:
                rec.remove(lbl)
            rec.insert(0, lbl)
        del rec[6:]                                        # 최대 6개까지만 유지
        st.session_state["od"] = (start, end)             # 결과를 세션에 저장

    # 세션에 저장된 출발/도착이 있으면 경로 계산 & 지도 렌더링
    if "od" in st.session_state:
        (s_lat, s_lon, s_name), (e_lat, e_lon, e_name) = st.session_state["od"]

        # ── ② 도보 네트워크 다운로드 (중간점 기준, 거리에 맞춰 반경 결정) ────
        c_lat, c_lon = (s_lat + e_lat) / 2, (s_lon + e_lon) / 2
        straight = float(np.hypot((s_lat - e_lat) * M_PER_DEG_LAT,
                                  (s_lon - e_lon) * M_PER_DEG_LON))
        if straight > 6000:
            st.warning("⚠️ 두 지점이 6km 이상 떨어져 있어요. 도보 시연용 프로토타입이라 "
                       "가까운 지점을 권장합니다.")
        dist = int(min(max(straight * 0.7 + 700, 1200), 4500))
        try:
            # 캐시 키 안정화를 위해 중심 좌표를 소수 3째 자리로 반올림
            G = load_walk_graph(round(c_lat, 3), round(c_lon, 3), dist)
        except Exception as e:
            st.error(f"❌ 도로망 다운로드에 실패했습니다 (네트워크 확인): {e}")
            st.stop()

        # ── ③ 도로별 방범 시설 밀도 계산 → 안심 가중치 부여 ────────────────
        counts = count_edge_facilities(G, (round(c_lat, 3), round(c_lon, 3), dist))
        apply_safety_weights(G, counts, night_mode)

        # ── ④ 경로 계산 (예외 처리: 네트워크 단절 시 안내 후 중단) ──────────
        orig, dest = nearest_graph_nodes(G, [(s_lat, s_lon), (e_lat, e_lon)])
        try:
            route_short = nx.shortest_path(G, orig, dest, weight="length")        # 경로 A
            route_safe = nx.shortest_path(G, orig, dest, weight="safety_weight")  # 경로 B
        except nx.NetworkXNoPath:
            st.error("❌ 두 지점을 잇는 도보 경로를 찾지 못했습니다. "
                     "(도로 네트워크 단절) 다른 주소로 시도해 보세요.")
            st.stop()

        # ── ⑤ 경로 비교 지표 (거리·시간·방범 시설 수) ───────────────────────
        d_a, cctv_a, light_a = route_stats(G, route_short, counts)
        d_b, cctv_b, light_b = route_stats(G, route_safe, counts)

        st.subheader("📋 경로 비교")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🩶 최단 경로 거리", f"{d_a:,.0f} m",
                  f"약 {d_a / WALK_SPEED_M_PER_MIN:.0f}분", delta_color="off")
        m2.metric("💚 안심 경로 거리", f"{d_b:,.0f} m",
                  f"+{d_b - d_a:,.0f} m (약 {d_b / WALK_SPEED_M_PER_MIN:.0f}분)",
                  delta_color="off")
        m3.metric("📷 경로 주변 CCTV", f"{cctv_b}개", f"{cctv_b - cctv_a:+d}개 vs 최단")
        m4.metric("💡 경로 주변 가로등", f"{light_b}개", f"{light_b - light_a:+d}개 vs 최단")

        # ── ⑥ 인터랙티브 지도 시각화 ────────────────────────────────────────
        tiles = "cartodbdark_matter" if night_mode else "cartodbpositron"
        fmap = folium.Map(location=[c_lat, c_lon], zoom_start=15, tiles=tiles)

        # 출발/도착 마커
        folium.Marker([s_lat, s_lon], tooltip=f"🏫 출발: {s_name}",
                      icon=folium.Icon(color="blue", icon="graduation-cap", prefix="fa")
                      ).add_to(fmap)
        folium.Marker([e_lat, e_lon], tooltip=f"🏠 도착: {e_name}",
                      icon=folium.Icon(color="red", icon="home", prefix="fa")).add_to(fmap)

        # 경로 A: 최단 경로(회색) / 경로 B: 추천 안심 경로(녹색)
        coords_a = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in route_short]
        coords_b = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in route_safe]
        folium.PolyLine(coords_a, color="#808080", weight=5, opacity=0.7,
                        tooltip="🩶 경로 A — 최단 경로").add_to(fmap)
        folium.PolyLine(coords_b, color="#2ecc71", weight=6, opacity=0.9,
                        tooltip="💚 경로 B — 추천 안심 경로").add_to(fmap)

        # 안심 경로(B) 주변 방범 시설 마커 (성능을 위해 최대 400개 표시)
        cctv_tree, light_tree, cctv_df, light_df = build_kdtrees()
        near_cctv = facilities_near_route(G, route_safe, cctv_tree, cctv_df).head(400)
        near_light = facilities_near_route(G, route_safe, light_tree, light_df).head(400)
        for _, r in near_cctv.iterrows():
            folium.CircleMarker([r["lat"], r["lon"]], radius=5, color="#1f6feb",
                                fill=True, fill_opacity=0.9,
                                tooltip=f"📷 CCTV {int(r['카메라대수'])}대").add_to(fmap)
        for _, r in near_light.iterrows():
            folium.CircleMarker([r["lat"], r["lon"]], radius=2.5, color="#f1c40f",
                                fill=True, fill_opacity=0.8,
                                tooltip="💡 가로등").add_to(fmap)

        st.caption("🩶 회색 = 최단 경로 · 💚 녹색 = 추천 안심 경로 · "
                   "🔵 파란 원 = CCTV · 🟡 노란 원 = 가로등 (안심 경로 반경 50m)")
        st_folium(fmap, use_container_width=True, height=560, returned_objects=[])
    else:
        st.info("👆 출발지(학원)와 도착지(집)를 목록에서 선택하거나 직접 입력한 뒤 "
                "**경로 찾기**를 눌러 주세요. 입력창을 클릭하면 학원·동 목록이 뜨고, "
                "글자를 입력하면 실시간으로 검색됩니다.")

# ═════════════════════════════════════════════════════════════════════════════
# 탭 2) 우리 동네 안전 지수 대시보드
# ═════════════════════════════════════════════════════════════════════════════
with tab_dash:
    try:
        cctv_df = load_cctv()
        light_df = load_lights()
        acad_df = load_academies()
        pop_df = load_population()
    except FileNotFoundError as e:
        st.error(f"❌ 데이터 파일을 찾을 수 없습니다: {e}")
        st.stop()

    # ── 대전 전체 요약 지표 ──────────────────────────────────────────────────
    st.subheader("🏙️ 대전광역시 한눈에 보기")
    total_pop = int(pop_df["총인구"].sum())
    total_student = int(pop_df["학령인구_7_18"].sum())
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("📷 방범 CCTV 지점", f"{len(cctv_df):,}곳")
    k2.metric("🎥 카메라 대수", f"{int(cctv_df['카메라대수'].sum()):,}대")
    k3.metric("💡 가로등", f"{len(light_df):,}개")
    k4.metric("🏫 학원·교습소", f"{len(acad_df):,}곳")
    k5.metric("🎒 학령인구(7~18세)", f"{total_student:,}명")

    st.divider()

    # ── 구별 학원 수 대비 CCTV 현황 ─────────────────────────────────────────
    st.subheader("📊 구별 학원 수 대비 방범 인프라")
    gu_stats = pd.DataFrame({
        "학원수": acad_df.groupby("구").size(),
        "CCTV지점수": cctv_df.groupby("구").size(),
        "가로등수": light_df.groupby("구").size(),
        "학령인구": pop_df.groupby("구")["학령인구_7_18"].sum(),
        "총인구": pop_df.groupby("구")["총인구"].sum(),
    }).reindex(DAEJEON_GU).fillna(0).astype(int)
    # 파생 지표: 인프라가 학원가 수요를 얼마나 따라가는지 보여주는 비율
    gu_stats["학원 1곳당 CCTV"] = (gu_stats["CCTV지점수"] / gu_stats["학원수"]).round(2)
    gu_stats["학령 1천명당 학원"] = (gu_stats["학원수"] / gu_stats["학령인구"] * 1000).round(1)
    gu_stats["인구 1만명당 CCTV"] = (gu_stats["CCTV지점수"] / gu_stats["총인구"] * 10000).round(1)

    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.bar_chart(gu_stats[["학원수", "CCTV지점수"]])
        st.caption("구별 학원 수와 방범 CCTV 지점 수 비교 — 학원이 밀집한 구일수록 "
                   "CCTV가 충분한지 확인할 수 있습니다.")
    with c_right:
        st.dataframe(
            gu_stats[["학원 1곳당 CCTV", "학령 1천명당 학원", "인구 1만명당 CCTV"]],
            width="stretch",
        )
        # 학원 1곳당 CCTV가 가장 적은 구 = 방범 인프라 보강이 필요한 곳
        # (방범 CCTV가 아예 미등록된 구는 데이터 누락 가능성이 있어 비교에서 제외)
        valid = gu_stats[gu_stats["CCTV지점수"] > 0]
        worst = valid["학원 1곳당 CCTV"].idxmin()
        st.warning(f"⚠️ **{worst}**는 학원 1곳당 CCTV가 "
                   f"{valid.loc[worst, '학원 1곳당 CCTV']}대로 가장 적어, "
                   "안심 귀갓길 인프라 보강이 가장 시급한 지역입니다.")
        missing = gu_stats.index[gu_stats["CCTV지점수"] == 0].tolist()
        if missing:
            st.caption(f"※ {', '.join(missing)}는 공공데이터에 방범 목적 CCTV가 "
                       "등록되어 있지 않아 통계에서 제외했습니다.")
