"""
탐욕(Greedy) 전략이 적용된 수도권 지하철 혼잡도 회피 쾌적 경로 & 약속 중간역 추천 서비스
- 실행 환경: Python 3.10+, Streamlit Web Prototype
- 실행 명령: streamlit run app.py
"""

from __future__ import annotations

import altair as alt
import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import DAY_TYPES, DEMO_ROUTE_PRESETS, LINE_COLORS, TIME_SLOTS
from src.data_loader import load_subway_network
from src.meeting_engine import bfs_min_stops, recommend_meeting_stations
from src.models import RouteResult, SubwayNetwork
from src.routing_engine import compare_routing_modes

st.set_page_config(
    page_title="수도권 지하철 쾌적 경로 & 약속 중간역 추천",
    page_icon="🚇",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="지하철 네트워크 및 혼잡도 데이터를 불러오는 중...")
def get_network() -> SubwayNetwork:
    """최초 1회만 CSV 전처리 및 그래프·해시 테이블 구축 후 캐싱"""
    return load_subway_network(raw_dir="data/raw")


def _format_path_badges(network: SubwayNetwork, path: list[str]) -> str:
    """경유 노드 리스트를 호선별 색상 배지 HTML 문자열로 포맷팅"""
    if not path:
        return "경로 없음"

    badges: list[str] = []
    for idx, node_id in enumerate(path):
        meta = network.station_meta[node_id]
        line = meta["line"]
        name = meta["name"]
        color = LINE_COLORS.get(line, "#4B5563")

        is_transfer_step = (
            idx > 0
            and network.station_meta[path[idx - 1]]["name"] == name
            and network.station_meta[path[idx - 1]]["line"] != line
        )
        prefix = "🔄 환승 → " if is_transfer_step else (" → " if idx > 0 else "")
        badge = (
            f'<span style="display:inline-block;padding:2px 8px;margin:2px 0;'
            f'border-radius:12px;background-color:{color};color:#FFFFFF;'
            f'font-size:12px;font-weight:600;">{line} {name}</span>'
        )
        badges.append(f"{prefix}{badge}")
    return "".join(badges)


def _build_route_map(
    network: SubwayNetwork,
    shortest: RouteResult,
    comfort: RouteResult,
) -> folium.Map:
    """일반 최단 경로(파랑)와 쾌적 우회 경로(초록)를 오버레이한 Folium 지도 생성"""
    all_nodes = shortest["path"] + comfort["path"]
    if all_nodes:
        lats = [network.station_meta[n]["lat"] for n in all_nodes]
        lngs = [network.station_meta[n]["lng"] for n in all_nodes]
        center = [sum(lats) / len(lats), sum(lngs) / len(lngs)]
    else:
        center = [37.5400, 126.9800]

    m = folium.Map(location=center, zoom_start=12, tiles="CartoDB positron")

    # 1. 일반 최단 경로 (파란 점선)
    if len(shortest["path"]) >= 2:
        s_coords = [
            [network.station_meta[n]["lat"], network.station_meta[n]["lng"]]
            for n in shortest["path"]
        ]
        folium.PolyLine(
            locations=s_coords,
            color="#2563EB",
            weight=5,
            opacity=0.75,
            dash_array="8 6",
            tooltip=f"일반 최단 경로 ({shortest['total_time']}분 / 평균 혼잡도 {shortest['avg_congestion']}%)",
        ).add_to(m)

    # 2. 혼잡 회피 쾌적 경로 (초록 실선)
    if len(comfort["path"]) >= 2:
        c_coords = [
            [network.station_meta[n]["lat"], network.station_meta[n]["lng"]]
            for n in comfort["path"]
        ]
        folium.PolyLine(
            locations=c_coords,
            color="#10B981",
            weight=6,
            opacity=0.9,
            tooltip=f"쾌적 우회 경로 ({comfort['total_time']}분 / 평균 혼잡도 {comfort['avg_congestion']}%)",
        ).add_to(m)

    # 3. 출발역·도착역 및 쾌적 경로 환승역 마커 표시
    if comfort["path"]:
        start_meta = network.station_meta[comfort["path"][0]]
        end_meta = network.station_meta[comfort["path"][-1]]

        folium.Marker(
            location=[start_meta["lat"], start_meta["lng"]],
            popup=f"출발: {start_meta['name']} ({start_meta['line']})",
            tooltip=f"출발: {start_meta['name']}",
            icon=folium.Icon(color="blue", icon="play", prefix="fa"),
        ).add_to(m)

        folium.Marker(
            location=[end_meta["lat"], end_meta["lng"]],
            popup=f"도착: {end_meta['name']} ({end_meta['line']})",
            tooltip=f"도착: {end_meta['name']}",
            icon=folium.Icon(color="green", icon="flag", prefix="fa"),
        ).add_to(m)

        for seg in comfort["segment_details"]:
            if seg["is_transfer"]:
                t_meta = network.station_meta[seg["to_node"]]
                folium.CircleMarker(
                    location=[t_meta["lat"], t_meta["lng"]],
                    radius=7,
                    color="#D97706",
                    fill=True,
                    fill_color="#FBBF24",
                    fill_opacity=0.95,
                    tooltip=f"쾌적 경로 환승: {t_meta['name']} → {t_meta['line']}",
                ).add_to(m)

    return m


def _build_meeting_map(
    network: SubwayNetwork,
    start_names: list[str],
    recommendations: list[dict],
) -> folium.Map:
    """출발역(빨강)과 추천 약속 중간역 Top-K(1위 초록 별표, 2~5위 주황) 지도 생성"""
    coords: list[tuple[float, float]] = []
    for s_name in start_names:
        nodes = network.name_to_nodes.get(s_name, [])
        if nodes:
            meta = network.station_meta[nodes[0]]
            coords.append((meta["lat"], meta["lng"]))
    for rec in recommendations:
        meta = network.station_meta[rec["node_id"]]
        coords.append((meta["lat"], meta["lng"]))

    if coords:
        center = [
            sum(c[0] for c in coords) / len(coords),
            sum(c[1] for c in coords) / len(coords),
        ]
    else:
        center = [37.5400, 126.9800]

    m = folium.Map(location=center, zoom_start=12, tiles="CartoDB positron")

    # 출발역 마커
    for idx, s_name in enumerate(start_names, start=1):
        nodes = network.name_to_nodes.get(s_name, [])
        if not nodes:
            continue
        meta = network.station_meta[nodes[0]]
        folium.Marker(
            location=[meta["lat"], meta["lng"]],
            popup=f"출발 {idx}: {s_name}",
            tooltip=f"출발 {idx}: {s_name}",
            icon=folium.Icon(color="red", icon="user", prefix="fa"),
        ).add_to(m)

    # 추천 중간역 마커
    for rank, rec in enumerate(recommendations, start=1):
        meta = network.station_meta[rec["node_id"]]
        is_top1 = rank == 1
        folium.Marker(
            location=[meta["lat"], meta["lng"]],
            popup=(
                f"{rank}위 추천: {rec['station_name']} ({rec['line']})<br>"
                f"최대 소요: {rec['max_time']}분 / 평균: {rec['avg_time']}분"
            ),
            tooltip=f"{rank}위: {rec['station_name']} (최대 {rec['max_time']}분)",
            icon=folium.Icon(
                color="green" if is_top1 else "orange",
                icon="star" if is_top1 else "map-pin",
                prefix="fa",
            ),
        ).add_to(m)

    return m


def _apply_preset(preset: dict[str, object]) -> None:
    """시연용 프리셋 클릭 시 사이드바·경로 입력 위젯 상태 일괄 갱신"""
    st.session_state["day_type"] = str(preset["day_type"])
    st.session_state["time_slot"] = str(preset["time_slot"])
    st.session_state["route_start"] = str(preset["start"])
    st.session_state["route_goal"] = str(preset["goal"])
    st.session_state["route_alpha"] = float(preset["alpha"])


def _init_session_state(station_names: list[str]) -> None:
    """초기 실행 시 세션 상태 기본값 설정"""
    defaults: dict[str, object] = {
        "day_type": "평일",
        "time_slot": "08:00",
        "route_start": "신도림" if "신도림" in station_names else station_names[0],
        "route_goal": "잠실" if "잠실" in station_names else station_names[-1],
        "route_alpha": 1.2,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    network = get_network()
    station_names = network.get_all_station_names()
    _init_session_state(station_names)

    # ── 사이드바: 전역 시간대 설정 & 프로젝트 메타정보 ────────────────────────
    with st.sidebar:
        st.header("🚇 탐색 환경 설정")
        day_type = st.selectbox("요일 구분", DAY_TYPES, key="day_type")
        time_slot = st.select_slider("출발 시간대 (30분 단위)", options=TIME_SLOTS, key="time_slot")

        st.divider()
        st.subheader("📊 네트워크 데이터 현황")
        if network.data_source_mode == "public_csv":
            st.success("실제 공공데이터 CSV 적용 중")
        else:
            st.info("내장 서울 1~8호선 샘플 데이터 모드\n(`data/raw/` CSV 추가 시 자동 전환)")

        st.caption(
            f"· 호선별 노드 수: **{network.stats.get('nodes', 0)}개**\n"
            f"· 고유 역 수: **{network.stats.get('unique_stations', 0)}개**\n"
            f"· 연결 간선(환승 포함): **{network.stats.get('edges', 0)}개**\n"
            f"· 혼잡도 해시 엔트리: **{network.stats.get('congestion_entries', 0):,}건**"
        )

        with st.expander("적용 자료구조 & 알고리즘 보기", expanded=False):
            st.markdown(
                """
                **전략**
                - 메인: 탐욕(Greedy) 전략 + 휴리스틱
                - 보조: 분할 정복(Divide & Conquer) 전략

                **자료구조 (4종)**
                1. 가중치 그래프 (인접 리스트)
                2. 우선순위 큐 (최소 힙, `heapq`)
                3. 큐 (`collections.deque`)
                4. 해시 테이블 (`dict`)

                **알고리즘 (4종)**
                1. 다익스트라 (`Dijkstra`)
                2. 휴리스틱 탐색 (`A*`)
                3. 너비 우선 탐색 (`BFS`)
                4. 병합 정렬 (`Merge Sort`)
                """
            )

        with st.expander("데이터 출처", expanded=False):
            for desc in network.source_descriptions:
                st.caption(f"• {desc}")

    # ── 메인 헤더 ────────────────────────────────────────────────────────────
    st.title("🚇 수도권 지하철 혼잡도 회피 쾌적 경로 & 약속 중간역 추천")
    st.caption(
        f"탐욕(Greedy) & 분할 정복(Divide & Conquer) 전략 적용 프로토타입 | "
        f"현재 조회 기준: **{day_type} {time_slot}**"
    )

    tab1, tab2 = st.tabs([
        "🧭 메뉴 1. 혼잡도 회피 쾌적 경로 & Dijkstra vs A*",
        "🤝 메뉴 2. 최소 정거장(BFS) & 약속 중간역 추천(Merge Sort)",
    ])

    # ════════════════════════════════════════════════════════════════════════
    # 탭 1: 혼잡도 회피 쾌적 경로 탐색 및 Dijkstra vs A* 비교
    # ════════════════════════════════════════════════════════════════════════
    with tab1:
        st.markdown("#### 빠른 시연 프리셋")
        preset_cols = st.columns(len(DEMO_ROUTE_PRESETS))
        for col, preset in zip(preset_cols, DEMO_ROUTE_PRESETS):
            if preset["start"] in station_names and preset["goal"] in station_names:
                col.button(
                    str(preset["label"]),
                    use_container_width=True,
                    on_click=_apply_preset,
                    args=(preset,),
                )

        in_col1, in_col2, in_col3 = st.columns([1.2, 1.2, 1.6])
        with in_col1:
            start_station = st.selectbox("출발역", station_names, key="route_start")
        with in_col2:
            goal_station = st.selectbox("도착역", station_names, key="route_goal")
        with in_col3:
            alpha = st.slider(
                "혼잡도 회피 강도 (α)",
                min_value=0.0,
                max_value=2.0,
                step=0.1,
                key="route_alpha",
                help="0.0이면 일반 최단 시간 경로, 값이 클수록 혼잡도가 낮은 우회 노선을 우선 선택합니다.",
            )

        comp = compare_routing_modes(
            network, start_station, goal_station, day_type, time_slot, alpha=alpha
        )
        shortest = comp["shortest"]
        comfort = comp["comfort"]
        astar_res = comp["astar_comfort"]

        if not shortest["found"] or not comfort["found"]:
            st.error("선택한 출발역과 도착역 사이에 연결된 경로를 찾을 수 없습니다.")
        else:
            # 경로 우회 여부 배너
            if shortest["path"] != comfort["path"]:
                cong_diff = round(shortest["avg_congestion"] - comfort["avg_congestion"], 1)
                time_diff = round(comfort["total_time"] - shortest["total_time"], 1)
                if cong_diff > 0:
                    st.success(
                        f"✨ **쾌적 우회 경로 발견!** 소요시간은 **{time_diff:+.1f}분** 차이로, "
                        f"평균 혼잡도를 **{cong_diff:.1f}%p 절감**할 수 있습니다."
                    )
                else:
                    max_diff = round(shortest["max_congestion"] - comfort["max_congestion"], 1)
                    extra = f" (최대 혼잡도 {max_diff:.1f}%p 완화)" if max_diff > 0 else ""
                    st.info(
                        f"🔀 **혼잡도 가중치 기반 대안 경로 탐색됨** — 소요시간 **{time_diff:+.1f}분** 차이로 "
                        f"총 쾌적 비용이 더 낮은 경로를 선택했습니다{extra}."
                    )
            elif alpha == 0.0:
                st.info("혼잡도 회피 강도(α)가 0.0이므로 일반 최단 시간 경로와 동일하게 탐색됩니다.")
            else:
                st.info(
                    "현재 시간대·회피 강도에서는 일반 최단 경로가 이미 가장 효율적인 쾌적 경로입니다. "
                    "(출근 08:00 / 퇴근 18:30 시간대나 α 값을 높여 우회 효과를 확인해 보세요.)"
                )

            # 2열 비교 카드
            c1, c2 = st.columns(2)
            with c1:
                with st.container(border=True):
                    st.subheader("🔵 일반 최단 시간 경로 (Dijkstra, α=0.0)")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("소요시간", f"{shortest['total_time']}분")
                    m2.metric("평균 혼잡도", f"{shortest['avg_congestion']}%")
                    m3.metric("최대 혼잡도", f"{shortest['max_congestion']}%")
                    m4.metric("환승 / 정거장", f"{shortest['transfers']}회 / {shortest['stops']}역")
                    st.markdown(_format_path_badges(network, shortest["path"]), unsafe_allow_html=True)

            with c2:
                with st.container(border=True):
                    st.subheader(f"🟢 혼잡 회피 쾌적 경로 (Dijkstra, α={alpha:.1f})")
                    time_delta = round(comfort["total_time"] - shortest["total_time"], 1)
                    cong_delta = round(comfort["avg_congestion"] - shortest["avg_congestion"], 1)
                    max_delta = round(comfort["max_congestion"] - shortest["max_congestion"], 1)

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("소요시간", f"{comfort['total_time']}분", delta=f"{time_delta:+.1f}분", delta_color="inverse")
                    m2.metric("평균 혼잡도", f"{comfort['avg_congestion']}%", delta=f"{cong_delta:+.1f}%p", delta_color="inverse")
                    m3.metric("최대 혼잡도", f"{comfort['max_congestion']}%", delta=f"{max_delta:+.1f}%p", delta_color="inverse")
                    m4.metric("환승 / 정거장", f"{comfort['transfers']}회 / {comfort['stops']}역")
                    st.markdown(_format_path_badges(network, comfort["path"]), unsafe_allow_html=True)

            # 지도 + 구간 혼잡도 차트
            vis_col1, vis_col2 = st.columns([1.3, 1.0])
            with vis_col1:
                st.markdown("#### 🗺️ 경로 오버레이 지도 (파랑 점선: 일반 최단 / 초록 실선: 쾌적 경로)")
                route_map = _build_route_map(network, shortest, comfort)
                st_folium(route_map, height=420, use_container_width=True, returned_objects=[])

            with vis_col2:
                st.markdown("#### 📈 경유 구간별 혼잡도 비교 (%)")
                chart_rows: list[dict[str, object]] = []
                for idx, seg in enumerate(shortest["segment_details"], start=1):
                    chart_rows.append({
                        "경로 유형": "일반 최단",
                        "순서": idx,
                        "역명": f"{idx}. {seg['to_name']}",
                        "혼잡도(%)": seg["congestion"],
                    })
                for idx, seg in enumerate(comfort["segment_details"], start=1):
                    chart_rows.append({
                        "경로 유형": "쾌적 우회",
                        "순서": idx,
                        "역명": f"{idx}. {seg['to_name']}",
                        "혼잡도(%)": seg["congestion"],
                    })

                if chart_rows:
                    df_chart = pd.DataFrame(chart_rows)
                    line_chart = (
                        alt.Chart(df_chart)
                        .mark_line(point=True, strokeWidth=2.5)
                        .encode(
                            x=alt.X("순서:O", title="이동 구간 순서"),
                            y=alt.Y("혼잡도(%):Q", title="도착역 혼잡도 (%)", scale=alt.Scale(zero=True)),
                            color=alt.Color(
                                "경로 유형:N",
                                scale=alt.Scale(domain=["일반 최단", "쾌적 우회"], range=["#2563EB", "#10B981"]),
                            ),
                            tooltip=["경로 유형", "역명", "혼잡도(%)"],
                        )
                        .properties(height=380)
                    )
                    st.altair_chart(line_chart, use_container_width=True)
                else:
                    st.caption("출발역과 도착역이 동일해 구간 차트를 표시할 항목이 없습니다.")

            # Dijkstra vs A* 탐색 효율 비교 테이블
            st.divider()
            st.markdown("#### ⚡ 알고리즘 탐색 효율 비교 (Dijkstra vs A* — 동일 쾌적 조건)")
            saved_nodes = comfort["visited_count"] - astar_res["visited_count"]
            saved_pct = (
                (saved_nodes / comfort["visited_count"] * 100.0)
                if comfort["visited_count"] > 0
                else 0.0
            )
            cost_match = abs(comfort["total_cost"] - astar_res["total_cost"]) < 1e-2

            eff_df = pd.DataFrame([
                {
                    "알고리즘": "다익스트라 (Dijkstra / 탐욕 전략)",
                    "최적 쾌적 비용": comfort["total_cost"],
                    "실제 소요시간(분)": comfort["total_time"],
                    "방문 노드 수": comfort["visited_count"],
                    "실행 시간(ms)": comfort["elapsed_ms"],
                },
                {
                    "알고리즘": "A* 탐색 (위·경도 직선거리 휴리스틱)",
                    "최적 쾌적 비용": astar_res["total_cost"],
                    "실제 소요시간(분)": astar_res["total_time"],
                    "방문 노드 수": astar_res["visited_count"],
                    "실행 시간(ms)": astar_res["elapsed_ms"],
                },
            ])
            st.dataframe(eff_df, use_container_width=True, hide_index=True)
            st.caption(
                f"· 최적해 일치 여부: **{'✅ 100% 일치 (Admissible Heuristic 증명)' if cost_match else '⚠️ 확인 필요'}** | "
                f"A* 방문 노드 절감: **{saved_nodes}개 ({saved_pct:.1f}% 감소)**"
            )

    # ════════════════════════════════════════════════════════════════════════
    # 탭 2: 최소 정거장 탐색(BFS) & 약속 중간역 추천(Merge Sort)
    # ════════════════════════════════════════════════════════════════════════
    with tab2:
        # ── 섹션 A: BFS 최소 정거장 탐색 ─────────────────────────────────────
        with st.expander("🔍 [보조 기능] BFS 기반 가중치 없는 최소 정거장 경로 조회", expanded=False):
            bfs_c1, bfs_c2 = st.columns(2)
            with bfs_c1:
                bfs_start = st.selectbox(
                    "BFS 출발역",
                    station_names,
                    index=station_names.index("강남") if "강남" in station_names else 0,
                    key="bfs_start",
                )
            with bfs_c2:
                bfs_goal = st.selectbox(
                    "BFS 도착역",
                    station_names,
                    index=station_names.index("홍대입구") if "홍대입구" in station_names else 0,
                    key="bfs_goal",
                )

            bfs_res = bfs_min_stops(network, bfs_start, bfs_goal)
            if bfs_res["found"]:
                bm1, bm2, bm3, bm4 = st.columns(4)
                bm1.metric("최소 정거장 수", f"{bfs_res['stops']}역")
                bm2.metric("환승 횟수", f"{bfs_res['transfers']}회")
                bm3.metric("BFS 방문 노드", f"{bfs_res['visited_count']}개")
                bm4.metric("실행 시간", f"{bfs_res['elapsed_ms']}ms")
                st.markdown(_format_path_badges(network, bfs_res["path"]), unsafe_allow_html=True)
            else:
                st.warning("두 역을 연결하는 경로를 찾지 못했습니다.")

        st.divider()

        # ── 섹션 B: 다인원 약속 중간역 추천 (BFS 필터링 + 해시 테이블 + 병합 정렬) ──
        st.subheader("🤝 다인원 약속 중간역 추천 (BFS 반경 필터링 → 병합 정렬 Top-5)")
        st.caption(
            "정렬 기준(분할 정복 병합 정렬): **1순위 최대 소요시간(공평성)** → "
            "**2순위 평균 소요시간** → **3순위 평균 혼잡도**"
        )

        default_meeting_starts = [
            s for s in ["홍대입구", "잠실", "사당"] if s in station_names
        ]
        if len(default_meeting_starts) < 2:
            default_meeting_starts = station_names[:2]

        mc1, mc2, mc3 = st.columns([2.2, 1.0, 1.0])
        with mc1:
            selected_starts = st.multiselect(
                "참여자 출발역 선택 (2~4명)",
                options=station_names,
                default=default_meeting_starts,
                max_selections=4,
            )
        with mc2:
            max_stops = st.slider("BFS 최대 허용 정거장 (M)", min_value=5, max_value=30, value=15)
        with mc3:
            meet_alpha = st.slider(
                "이동 시 혼잡도 반영 (α)",
                min_value=0.0,
                max_value=1.5,
                value=0.5,
                step=0.1,
            )

        if len(selected_starts) < 2:
            st.warning("약속 중간역을 계산하려면 최소 2개 이상의 출발역을 선택해 주세요.")
        else:
            rec_result = recommend_meeting_stations(
                network=network,
                start_names=selected_starts,
                day_type=day_type,
                time_slot=time_slot,
                max_stops=max_stops,
                alpha=meet_alpha,
                top_k=5,
            )
            recs = rec_result["recommendations"]

            if not recs:
                st.error("선택한 출발역들의 공통 도달 가능 중간역을 찾지 못했습니다.")
            else:
                if rec_result["auto_expanded"]:
                    if rec_result["used_max_stops"] >= rec_result["total_stations"]:
                        st.info(
                            f"설정한 {max_stops}정거장 이내 교집합 후보가 부족해 "
                            f"탐색 범위를 **전체 역 대상**으로 자동 확장했습니다."
                        )
                    else:
                        st.info(
                            f"설정한 {max_stops}정거장 이내 교집합 후보가 부족해 "
                            f"탐색 반경을 **{rec_result['used_max_stops']}정거장**으로 자동 확장했습니다."
                        )

                # BFS 필터링 효과 요약 지표
                total_st = rec_result["total_stations"]
                cand_st = rec_result["bfs_candidate_count"]
                pruned_pct = ((total_st - cand_st) / total_st * 100.0) if total_st > 0 else 0.0

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("전체 역 수", f"{total_st}개")
                s2.metric("BFS 필터링 후보역", f"{cand_st}개", delta=f"-{pruned_pct:.1f}% 축소", delta_color="off")
                s3.metric("1위 추천 중간역", f"{recs[0]['station_name']} ({recs[0]['line']})")
                s4.metric("전체 연산 시간", f"{rec_result['elapsed_ms']}ms")

                # 병합 정렬 Top-5 테이블
                table_rows = [
                    {
                        "순위": f"{rank}위",
                        "추천 중간역": item["station_name"],
                        "추천 호선": item["line"],
                        "최대 소요시간(분) [공평성]": item["max_time"],
                        "평균 소요시간(분)": item["avg_time"],
                        "평균 혼잡도(%)": item["avg_congestion"],
                    }
                    for rank, item in enumerate(recs, start=1)
                ]
                st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

                # 지도 + 선택 추천역 기준 참여자별 소요시간 차트
                res_col1, res_col2 = st.columns([1.2, 1.0])
                with res_col1:
                    st.markdown("#### 🗺️ 출발역 & 추천 중간역 위치")
                    meet_map = _build_meeting_map(network, selected_starts, recs)
                    st_folium(meet_map, height=400, use_container_width=True, returned_objects=[])

                with res_col2:
                    st.markdown("#### 👥 추천역별 참여자 이동 시간 비교")
                    rank_options = [
                        f"{i}위: {item['station_name']} ({item['line']})"
                        for i, item in enumerate(recs, start=1)
                    ]
                    chosen_label = st.selectbox("상세 확인할 추천역 선택", rank_options)
                    chosen_idx = rank_options.index(chosen_label)
                    chosen_rec = recs[chosen_idx]

                    person_rows = [
                        {
                            "참여자": p_label,
                            "소요시간(분)": info["time"],
                            "평균 혼잡도(%)": info["avg_congestion"],
                            "환승 횟수": info["transfers"],
                        }
                        for p_label, info in chosen_rec["per_person"].items()
                    ]
                    df_person = pd.DataFrame(person_rows)

                    bar_chart = (
                        alt.Chart(df_person)
                        .mark_bar(cornerRadiusEnd=6, color="#10B981")
                        .encode(
                            x=alt.X("소요시간(분):Q", title="예상 소요시간 (분)"),
                            y=alt.Y("참여자:N", title="", sort="-x"),
                            tooltip=["참여자", "소요시간(분)", "평균 혼잡도(%)", "환승 횟수"],
                        )
                        .properties(height=210)
                    )
                    st.altair_chart(bar_chart, use_container_width=True)
                    st.dataframe(df_person, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()