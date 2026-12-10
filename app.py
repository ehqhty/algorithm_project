"""
탐욕(Greedy) 전략이 적용된 수도권 지하철 혼잡도 회피 쾌적 경로 & 약속 중간역 추천 서비스
- 실행 환경: Python 3.10+, Streamlit Web Prototype
- 실행 명령: streamlit run app.py
"""

from __future__ import annotations

import html
import math
import re
from pathlib import Path

import altair as alt
from branca.element import MacroElement
import folium
from jinja2 import Template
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
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    """외부 CSS 파일(assets/styles.css)을 로드해 디자인 토큰과 컴포넌트 스타일 적용"""
    css_path = Path(__file__).resolve().parent / "assets" / "styles.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="지하철 네트워크 및 혼잡도 데이터를 불러오는 중...")
def get_network() -> SubwayNetwork:
    """최초 1회만 CSV 전처리 및 그래프·해시 테이블 구축 후 캐싱"""
    raw_dir = Path(__file__).resolve().parent / "data" / "raw"
    return load_subway_network(raw_dir=str(raw_dir))


def _extract_line_number(line: str) -> str:
    """호선 문자열에서 원형 배지용 숫자(1~8) 추출"""
    match = re.search(r"([1-8])", line)
    return match.group(1) if match else line[:1]


def _group_path_into_legs(
    network: SubwayNetwork,
    path: list[str],
) -> list[dict[str, object]]:
    """연속된 동일 호선 노드들을 구간(Leg) 단위로 묶어 타임라인 데이터 생성"""
    if not path:
        return []

    legs: list[dict[str, object]] = []
    for node_id in path:
        meta = network.station_meta[node_id]
        line = meta["line"]
        name = meta["name"]
        if not legs or legs[-1]["line"] != line:
            legs.append({
                "line": line,
                "line_num": _extract_line_number(line),
                "color": LINE_COLORS.get(line, "#475569"),
                "stations": [name],
            })
        else:
            stations: list[str] = legs[-1]["stations"]  # type: ignore[assignment]
            if stations[-1] != name:
                stations.append(name)

    for leg in legs:
        stations_list: list[str] = leg["stations"]  # type: ignore[assignment]
        leg["stop_count"] = max(0, len(stations_list) - 1)
    return legs


def _render_route_timeline_html(network: SubwayNetwork, path: list[str]) -> str:
    """한국 지하철 앱 스타일의 노선 구간별 타임라인 HTML 생성"""
    if not path:
        return '<div class="panel-caption">경로 없음</div>'

    legs = _group_path_into_legs(network, path)
    if len(path) == 1 and legs:
        only_leg = legs[0]
        only_name = html.escape(str(only_leg["stations"][0]))  # type: ignore[index]
        only_line = html.escape(str(only_leg["line"]))
        only_num = html.escape(str(only_leg["line_num"]))
        only_color = html.escape(str(only_leg["color"]))
        return (
            '<div class="route-timeline">'
            '<div class="leg-row">'
            '<div class="leg-rail">'
            f'<span class="line-circle" style="background-color:{only_color};">{only_num}</span>'
            '</div>'
            '<div class="leg-body">'
            '<div class="leg-head">'
            f'<span class="leg-station-span">{only_name}</span>'
            f'<span class="leg-line-meta">{only_line} · 출발/도착 동일역</span>'
            '</div>'
            '</div>'
            '</div>'
            '</div>'
        )

    rows_html: list[str] = ['<div class="route-timeline">']
    for idx, leg in enumerate(legs):
        stations: list[str] = leg["stations"]  # type: ignore[assignment]
        line = html.escape(str(leg["line"]))
        line_num = html.escape(str(leg["line_num"]))
        color = html.escape(str(leg["color"]))
        stop_count = int(leg["stop_count"])  # type: ignore[arg-type]

        start_st = html.escape(stations[0])
        end_st = html.escape(stations[-1])
        span_text = f"{start_st} → {end_st}" if len(stations) >= 2 else start_st

        middle_html = ""
        if len(stations) > 2:
            middle_names = " · ".join(html.escape(st_name) for st_name in stations[1:-1])
            middle_html = f'<div class="leg-stops-list">경유: {middle_names}</div>'

        transfer_html = ""
        if idx < len(legs) - 1:
            next_line = html.escape(str(legs[idx + 1]["line"]))
            transfer_html = f'<div class="leg-transfer-tag">{end_st} 환승 · {next_line}</div>'

        stem_html = (
            f'<div class="leg-stem" style="background-color:{color};"></div>'
            if idx < len(legs) - 1
            else ""
        )

        rows_html.append(
            '<div class="leg-row">'
            '<div class="leg-rail">'
            f'<span class="line-circle" style="background-color:{color};">{line_num}</span>'
            f'{stem_html}'
            '</div>'
            '<div class="leg-body">'
            '<div class="leg-head">'
            f'<span class="leg-station-span">{span_text}</span>'
            f'<span class="leg-line-meta">{line} · {stop_count}개 역 이동</span>'
            '</div>'
            f'{middle_html}'
            f'{transfer_html}'
            '</div>'
            '</div>'
        )

    rows_html.append("</div>")
    return "".join(rows_html)


def _format_delta_chip(delta: float, unit: str) -> str:
    """비교 수치 변화량 델타 칩 HTML 생성 (음수=개선, 양수=증가)"""
    if abs(delta) < 1e-9:
        return f'<span class="delta-chip is-flat">0.0{html.escape(unit)}</span>'
    cls = "is-good" if delta < 0 else "is-bad"
    return f'<span class="delta-chip {cls}">{delta:+.1f}{html.escape(unit)}</span>'


def _render_route_card_html(
    network: SubwayNetwork,
    route: RouteResult,
    title: str,
    badge_text: str,
    variant: str,
    baseline: RouteResult | None = None,
) -> str:
    """경로 비교 카드(핵심 시간 + 보조 지표 + 노선 타임라인) HTML 생성"""
    safe_title = html.escape(title)
    safe_badge = html.escape(badge_text)

    time_delta_html = ""
    avg_delta_html = ""
    max_delta_html = ""
    if baseline is not None:
        if route["path"] == baseline["path"]:
            time_delta_html = '<span class="delta-chip is-flat">최단 경로와 동일</span>'
        else:
            time_delta = round(route["total_time"] - baseline["total_time"], 1)
            cong_delta = round(route["avg_congestion"] - baseline["avg_congestion"], 1)
            max_delta = round(route["max_congestion"] - baseline["max_congestion"], 1)
            time_delta_html = _format_delta_chip(time_delta, "분")
            avg_delta_html = _format_delta_chip(cong_delta, "%p")
            max_delta_html = _format_delta_chip(max_delta, "%p")

    timeline_html = _render_route_timeline_html(network, route["path"])
    return (
        f'<div class="route-card is-{variant}">'
        '<div class="route-card-head">'
        '<div class="route-card-title-wrap">'
        f'<span class="status-dot is-{variant}"></span>'
        f'<h3 class="route-card-title">{safe_title}</h3>'
        '</div>'
        f'<span class="route-card-badge is-{variant}">{safe_badge}</span>'
        '</div>'
        '<div class="route-hero">'
        '<div class="route-time-group">'
        f'<span class="route-time-value">{route["total_time"]}</span>'
        '<span class="route-time-unit">분</span>'
        f'{time_delta_html}'
        '</div>'
        f'<span class="leg-line-meta">누적 쾌적 비용 {route["total_cost"]}</span>'
        '</div>'
        '<div class="route-submetrics">'
        '<div class="submetric-item">'
        '<div class="submetric-label">평균 혼잡도</div>'
        '<div class="submetric-val-row">'
        f'<span class="submetric-val">{route["avg_congestion"]}%</span>'
        f'{avg_delta_html}'
        '</div>'
        '</div>'
        '<div class="submetric-item">'
        '<div class="submetric-label">최대 혼잡도</div>'
        '<div class="submetric-val-row">'
        f'<span class="submetric-val">{route["max_congestion"]}%</span>'
        f'{max_delta_html}'
        '</div>'
        '</div>'
        '<div class="submetric-item">'
        '<div class="submetric-label">환승 / 정거장</div>'
        '<div class="submetric-val-row">'
        f'<span class="submetric-val">{route["transfers"]}회 / {route["stops"]}역</span>'
        '</div>'
        '</div>'
        '</div>'
        f'{timeline_html}'
        '</div>'
    )


def _render_insight_banner_html(
    kind: str,
    message_html: str,
    tag_text: str = "",
) -> str:
    """상태 도트와 1px 보더로 구성된 단일 요약 배너 HTML 생성"""
    tag_html = f'<span class="insight-tag">{html.escape(tag_text)}</span>' if tag_text else ""
    return (
        f'<div class="insight-banner is-{kind}">'
        '<div class="insight-main">'
        f'<span class="status-dot is-{kind}"></span>'
        f'<span class="insight-text">{message_html}</span>'
        '</div>'
        f'{tag_html}'
        '</div>'
    )


def _render_kpi_strip_html(items: list[dict[str, str]]) -> str:
    """글자 잘림이 없는 4열 반응형 KPI 스트립 HTML 생성"""
    cells: list[str] = ['<div class="kpi-strip">']
    for item in items:
        label = html.escape(item["label"])
        value = html.escape(item["value"])
        sub = item.get("sub", "")
        sub_cls = item.get("sub_class", "")
        sub_html = (
            f'<div class="kpi-sub {sub_cls}">{html.escape(sub)}</div>'
            if sub
            else ""
        )
        cells.append(
            '<div class="kpi-cell">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'{sub_html}'
            '</div>'
        )
    cells.append("</div>")
    return "".join(cells)


def _render_html_table(
    headers: list[tuple[str, str]],
    rows: list[list[str]],
    highlight_row: int | None = None,
    raw_html_cols: set[int] | None = None,
) -> str:
    """텍스트 좌측·숫자 우측 정렬이 헤더와 값 모두 일치하는 커스텀 HTML 테이블 생성"""
    raw_cols = raw_html_cols or set()
    ths = "".join(
        f'<th class="col-{"right" if align == "right" else "left"}">{html.escape(label)}</th>'
        for label, align in headers
    )
    body_rows: list[str] = []
    for r_idx, row in enumerate(rows):
        row_cls = ' class="row-highlight"' if r_idx == highlight_row else ""
        tds: list[str] = []
        for c_idx, cell in enumerate(row):
            align = headers[c_idx][1] if c_idx < len(headers) else "left"
            cls = f'col-{"right" if align == "right" else "left"}'
            content = cell if c_idx in raw_cols else html.escape(cell)
            tds.append(f'<td class="{cls}">{content}</td>')
        body_rows.append(f'<tr{row_cls}>{"".join(tds)}</tr>')

    return (
        '<div class="data-table-wrap">'
        '<table class="data-table">'
        f'<thead><tr>{ths}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        '</table>'
        '</div>'
    )


def _div_pill_icon(text: str, bg: str, fg: str, border: str) -> folium.DivIcon:
    """지도 위 깔끔한 pill 라벨용 커스텀 DivIcon 생성"""
    safe_text = html.escape(text)
    html_str = (
        '<div style="'
        'display:inline-flex;align-items:center;white-space:nowrap;'
        f'padding:3px 9px;border-radius:999px;background:{bg};color:{fg};'
        f'border:1.5px solid {border};'
        'font-family:Pretendard,Apple SD Gothic Neo,Malgun Gothic,sans-serif;'
        'font-size:11px;font-weight:700;line-height:1.2;'
        'box-shadow:0 2px 6px rgba(15,23,42,0.18);'
        'transform:translate(-50%,-50%);'
        f'">{safe_text}</div>'
    )
    return folium.DivIcon(html=html_str, icon_size=(0, 0), icon_anchor=(0, 0))


class _FitBoundsOnResize(MacroElement):
    """숨겨진 탭 등에서 지도 컨테이너 크기가 확정될 때 fitBounds 재적용"""

    _template = Template(
        """
        {% macro script(this, kwargs) %}
        (function() {
            var m = {{ this._parent.get_name() }};
            var bounds = {{ this.bounds }};
            var pad = {{ this.padding }};
            var userInteracted = false;
            m.on("dragstart", function() { userInteracted = true; });
            function applyFit() {
                if (userInteracted) { return; }
                var c = m.getContainer();
                if (c && c.offsetWidth > 50 && c.offsetHeight > 50) {
                    m.invalidateSize(false);
                    m.fitBounds(bounds, {padding: pad, maxZoom: 14, animate: false});
                }
            }
            applyFit();
            if (typeof ResizeObserver !== "undefined") {
                var ro = new ResizeObserver(function() {
                    var c = m.getContainer();
                    if (c && c.offsetWidth > 50 && c.offsetHeight > 50) {
                        applyFit();
                        ro.disconnect();
                    }
                });
                ro.observe(m.getContainer());
            }
        })();
        {% endmacro %}
        """
    )

    def __init__(self, bounds: list[list[float]], padding: list[int]) -> None:
        super().__init__()
        self.bounds = bounds
        self.padding = padding


def _estimate_initial_zoom(coords: list[tuple[float, float]]) -> int:
    """좌표 분포 폭을 기준으로 Leaflet 초기 줌 레벨 산출"""
    unique = list(dict.fromkeys(coords))
    if len(unique) < 2:
        return 12
    lats = [c[0] for c in unique]
    lngs = [c[1] for c in unique]
    lat_span = max(lats) - min(lats)
    lng_span = max(lngs) - min(lngs)
    span = max(lng_span * 1.45, lat_span * 1.75, 1e-4)
    zoom = int(math.floor(math.log2(360.0 / span)))
    return max(10, min(14, zoom))


def _fit_map_bounds(m: folium.Map, coords: list[tuple[float, float]]) -> None:
    """마커·경로 좌표가 한눈에 들어오도록 뷰포트 자동 맞춤"""
    unique = list(dict.fromkeys(coords))
    if len(unique) < 2:
        return
    lats = [c[0] for c in unique]
    lngs = [c[1] for c in unique]
    if max(lats) - min(lats) > 1e-4 or max(lngs) - min(lngs) > 1e-4:
        bounds = [[min(lats), min(lngs)], [max(lats), max(lngs)]]
        m.fit_bounds(bounds, padding=(48, 36))
        m.add_child(_FitBoundsOnResize(bounds, padding=[48, 36]))


def _build_route_map(
    network: SubwayNetwork,
    shortest: RouteResult,
    comfort: RouteResult,
) -> folium.Map:
    """일반 최단 경로(코발트 블루 점선)와 쾌적 우회 경로(에메랄드 실선) 오버레이 지도 생성"""
    all_nodes = shortest["path"] + comfort["path"]
    route_coords = [
        (network.station_meta[n]["lat"], network.station_meta[n]["lng"])
        for n in all_nodes
    ]
    if route_coords:
        lats = [c[0] for c in route_coords]
        lngs = [c[1] for c in route_coords]
        center = [sum(lats) / len(lats), sum(lngs) / len(lngs)]
    else:
        center = [37.5400, 126.9800]

    m = folium.Map(
        location=center,
        zoom_start=_estimate_initial_zoom(route_coords),
        tiles="OpenStreetMap",
    )
    m.get_root().html.add_child(
        folium.Element(
            "<style>.leaflet-tile-pane{filter:saturate(0.28) brightness(1.05) contrast(0.95);}</style>"
        )
    )

    if len(comfort["path"]) >= 2:
        c_coords = [
            [network.station_meta[n]["lat"], network.station_meta[n]["lng"]]
            for n in comfort["path"]
        ]
        folium.PolyLine(
            locations=c_coords,
            color="#059669",
            weight=6,
            opacity=0.85,
            tooltip=f"쾌적 우회 경로 ({comfort['total_time']}분 / 평균 혼잡도 {comfort['avg_congestion']}%)",
        ).add_to(m)

    if len(shortest["path"]) >= 2:
        s_coords = [
            [network.station_meta[n]["lat"], network.station_meta[n]["lng"]]
            for n in shortest["path"]
        ]
        folium.PolyLine(
            locations=s_coords,
            color="#2563EB",
            weight=3.5,
            opacity=0.95,
            dash_array="6 8",
            tooltip=f"일반 최단 경로 ({shortest['total_time']}분 / 평균 혼잡도 {shortest['avg_congestion']}%)",
        ).add_to(m)

    if comfort["path"]:
        start_meta = network.station_meta[comfort["path"][0]]
        end_meta = network.station_meta[comfort["path"][-1]]

        for seg in comfort["segment_details"]:
            if seg["is_transfer"]:
                t_meta = network.station_meta[seg["to_node"]]
                folium.CircleMarker(
                    location=[t_meta["lat"], t_meta["lng"]],
                    radius=5.5,
                    color="#0F172A",
                    weight=2.5,
                    fill=True,
                    fill_color="#FFFFFF",
                    fill_opacity=1.0,
                    tooltip=f"환승: {t_meta['name']} ({t_meta['line']})",
                ).add_to(m)

        folium.Marker(
            location=[start_meta["lat"], start_meta["lng"]],
            popup=f"출발: {start_meta['name']} ({start_meta['line']})",
            tooltip=f"출발: {start_meta['name']}",
            icon=_div_pill_icon(f"출발 · {start_meta['name']}", "#0F172A", "#FFFFFF", "#FFFFFF"),
        ).add_to(m)

        folium.Marker(
            location=[end_meta["lat"], end_meta["lng"]],
            popup=f"도착: {end_meta['name']} ({end_meta['line']})",
            tooltip=f"도착: {end_meta['name']}",
            icon=_div_pill_icon(f"도착 · {end_meta['name']}", "#059669", "#FFFFFF", "#FFFFFF"),
        ).add_to(m)

    if len(route_coords) >= 2:
        _fit_map_bounds(m, route_coords)

    legend_html = (
        '<div style="'
        'position:fixed;bottom:14px;left:14px;z-index:999;'
        'background:rgba(255,255,255,0.95);border:1px solid #E2E8F0;border-radius:8px;'
        'padding:7px 10px;box-shadow:0 2px 6px rgba(15,23,42,0.08);'
        'font-family:Pretendard,Apple SD Gothic Neo,Malgun Gothic,sans-serif;'
        'font-size:11px;color:#0F172A;display:flex;flex-direction:column;gap:4px;'
        '">'
        '<div style="display:flex;align-items:center;gap:7px;">'
        '<span style="width:18px;border-top:2.5px dashed #2563EB;display:inline-block;"></span>'
        '<span>일반 최단</span>'
        '</div>'
        '<div style="display:flex;align-items:center;gap:7px;">'
        '<span style="width:18px;border-top:3px solid #059669;display:inline-block;"></span>'
        '<span>쾌적 경로</span>'
        '</div>'
        '<div style="display:flex;align-items:center;gap:7px;">'
        '<span style="width:9px;height:9px;border-radius:999px;background:#FFFFFF;border:2px solid #0F172A;display:inline-block;margin:0 4px;"></span>'
        '<span>환승역</span>'
        '</div>'
        '</div>'
    )
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


def _build_meeting_map(
    network: SubwayNetwork,
    start_names: list[str],
    recommendations: list[dict],
) -> folium.Map:
    """출발역과 추천 약속 중간역 Top-K 커스텀 DivIcon 지도 생성"""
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

    m = folium.Map(
        location=center,
        zoom_start=_estimate_initial_zoom(coords),
        tiles="OpenStreetMap",
    )
    m.get_root().html.add_child(
        folium.Element(
            "<style>.leaflet-tile-pane{filter:saturate(0.28) brightness(1.05) contrast(0.95);}</style>"
        )
    )

    for idx, s_name in enumerate(start_names, start=1):
        nodes = network.name_to_nodes.get(s_name, [])
        if not nodes:
            continue
        meta = network.station_meta[nodes[0]]
        folium.Marker(
            location=[meta["lat"], meta["lng"]],
            popup=f"출발 {idx}: {s_name}",
            tooltip=f"출발 {idx}: {s_name}",
            icon=_div_pill_icon(f"출발 {idx} · {s_name}", "#0F172A", "#FFFFFF", "#FFFFFF"),
        ).add_to(m)

    for rank, rec in enumerate(recommendations, start=1):
        meta = network.station_meta[rec["node_id"]]
        is_top1 = rank == 1
        bg = "#059669" if is_top1 else "#FFFFFF"
        fg = "#FFFFFF" if is_top1 else "#0F172A"
        border = "#FFFFFF" if is_top1 else "#475569"
        folium.Marker(
            location=[meta["lat"], meta["lng"]],
            popup=(
                f"{rank}위 추천: {rec['station_name']} ({rec['line']})<br>"
                f"최대 소요: {rec['max_time']}분 / 평균: {rec['avg_time']}분"
            ),
            tooltip=f"{rank}위: {rec['station_name']} (최대 {rec['max_time']}분)",
            icon=_div_pill_icon(f"{rank}위 · {rec['station_name']}", bg, fg, border),
        ).add_to(m)

    _fit_map_bounds(m, coords)

    legend_html = (
        '<div style="'
        'position:fixed;bottom:14px;left:14px;z-index:999;'
        'background:rgba(255,255,255,0.95);border:1px solid #E2E8F0;border-radius:8px;'
        'padding:7px 10px;box-shadow:0 2px 6px rgba(15,23,42,0.08);'
        'font-family:Pretendard,Apple SD Gothic Neo,Malgun Gothic,sans-serif;'
        'font-size:11px;color:#0F172A;display:flex;flex-direction:column;gap:4px;'
        '">'
        '<div style="display:flex;align-items:center;gap:6px;">'
        '<span style="width:9px;height:9px;border-radius:999px;background:#0F172A;display:inline-block;"></span>'
        '<span>참여자 출발역</span>'
        '</div>'
        '<div style="display:flex;align-items:center;gap:6px;">'
        '<span style="width:9px;height:9px;border-radius:999px;background:#059669;display:inline-block;"></span>'
        '<span>1위 추천 중간역</span>'
        '</div>'
        '<div style="display:flex;align-items:center;gap:6px;">'
        '<span style="width:9px;height:9px;border-radius:999px;background:#FFFFFF;border:1.5px solid #475569;display:inline-block;"></span>'
        '<span>2~5위 후보 중간역</span>'
        '</div>'
        '</div>'
    )
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


def _build_congestion_chart(
    shortest: RouteResult,
    comfort: RouteResult,
) -> alt.LayerChart | None:
    """경유 구간별 혼잡도 비교 Altair 차트 (기준선 100%/130% 포함)"""
    chart_rows: list[dict[str, object]] = []
    for route_label, route in (("일반 최단", shortest), ("쾌적 우회", comfort)):
        for idx, seg in enumerate(route["segment_details"], start=1):
            desc = (
                f"{seg['to_name']} (환승 → {seg['line']})"
                if seg["is_transfer"]
                else f"{seg['to_name']} ({seg['line']})"
            )
            chart_rows.append({
                "경로 유형": route_label,
                "순서": idx,
                "역명": desc,
                "혼잡도(%)": seg["congestion"],
            })

    if not chart_rows:
        return None

    df_chart = pd.DataFrame(chart_rows)
    max_val = max(float(df_chart["혼잡도(%)"].max()), 140.0)
    y_top = max(max_val * 1.18, 150.0)

    color_scale = alt.Scale(domain=["일반 최단", "쾌적 우회"], range=["#2563EB", "#059669"])
    dash_scale = alt.Scale(domain=["일반 최단", "쾌적 우회"], range=[[6, 4], [1, 0]])
    chart_legend = alt.Legend(
        orient="top",
        direction="horizontal",
        title=None,
        symbolType="stroke",
        symbolStrokeWidth=3,
        symbolSize=200,
        labelFontSize=12,
        columnPadding=16,
        offset=8,
    )

    df_comfort = df_chart[df_chart["경로 유형"] == "쾌적 우회"]
    df_shortest = df_chart[df_chart["경로 유형"] == "일반 최단"]

    comfort_line = (
        alt.Chart(df_comfort)
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=54), strokeWidth=3.0, opacity=0.85)
        .encode(
            x=alt.X(
                "순서:O",
                title="이동 구간 순서",
                axis=alt.Axis(grid=False, labelAngle=0, tickSize=4),
            ),
            y=alt.Y(
                "혼잡도(%):Q",
                title="도착역 혼잡도 (%)",
                scale=alt.Scale(domain=[0, y_top]),
                axis=alt.Axis(grid=True),
            ),
            color=alt.Color("경로 유형:N", scale=color_scale, legend=chart_legend),
            strokeDash=alt.StrokeDash("경로 유형:N", scale=dash_scale, legend=None),
            tooltip=["경로 유형", "순서", "역명", "혼잡도(%)"],
        )
    )

    shortest_line = (
        alt.Chart(df_shortest)
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=34), strokeWidth=2.3, opacity=0.95)
        .encode(
            x=alt.X(
                "순서:O",
                title="이동 구간 순서",
                axis=alt.Axis(grid=False, labelAngle=0, tickSize=4),
            ),
            y=alt.Y(
                "혼잡도(%):Q",
                title="도착역 혼잡도 (%)",
                scale=alt.Scale(domain=[0, y_top]),
                axis=alt.Axis(grid=True),
            ),
            color=alt.Color("경로 유형:N", scale=color_scale, legend=chart_legend),
            strokeDash=alt.StrokeDash("경로 유형:N", scale=dash_scale, legend=None),
            tooltip=["경로 유형", "순서", "역명", "혼잡도(%)"],
        )
    )

    ref_100_df = pd.DataFrame([{"level": 100.0, "label": "정원 기준 100%"}])
    ref_130_df = pd.DataFrame([{"level": 130.0, "label": "혼잡 주의 130%"}])
    ref_100_rule = (
        alt.Chart(ref_100_df)
        .mark_rule(strokeDash=[4, 4], strokeWidth=1.1, color="#64748B")
        .encode(y="level:Q")
    )
    ref_100_label = (
        alt.Chart(ref_100_df)
        .mark_text(align="right", baseline="bottom", dx=-6, dy=-5, fontSize=11, fontWeight=500, color="#475569")
        .encode(y="level:Q", x=alt.value("width"), text="label:N")
    )
    ref_130_rule = (
        alt.Chart(ref_130_df)
        .mark_rule(strokeDash=[4, 4], strokeWidth=1.1, color="#DC2626", opacity=0.5)
        .encode(y="level:Q")
    )
    ref_130_label = (
        alt.Chart(ref_130_df)
        .mark_text(align="right", baseline="bottom", dx=-6, dy=-5, fontSize=11, fontWeight=600, color="#B91C1C")
        .encode(y="level:Q", x=alt.value("width"), text="label:N")
    )

    return (
        alt.layer(ref_100_rule, ref_100_label, ref_130_rule, ref_130_label, comfort_line, shortest_line)
        .properties(height=400, padding={"top": 8, "right": 14, "bottom": 4, "left": 4})
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="#E2E8F0",
            gridDash=[3, 3],
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
            labelColor="#334155",
            titleColor="#334155",
            labelFont="Pretendard Variable, Apple SD Gothic Neo, Malgun Gothic, sans-serif",
            titleFont="Pretendard Variable, Apple SD Gothic Neo, Malgun Gothic, sans-serif",
        )
    )


def _build_meeting_bar_chart(df_person: pd.DataFrame) -> alt.LayerChart:
    """참여자별 소요시간 가로 막대 차트 (값 라벨 포함)"""
    bars = (
        alt.Chart(df_person)
        .mark_bar(cornerRadiusEnd=5, color="#059669", height=22)
        .encode(
            x=alt.X(
                "소요시간(분):Q",
                title="예상 소요시간 (분)",
                scale=alt.Scale(domain=[0, max(float(df_person["소요시간(분)"].max()) * 1.22, 10.0)]),
                axis=alt.Axis(grid=True),
            ),
            y=alt.Y("참여자:N", title=None, sort="-x", axis=alt.Axis(grid=False, domain=False, ticks=False)),
            tooltip=["참여자", "소요시간(분)", "평균 혼잡도(%)", "환승 횟수"],
        )
    )
    labels = (
        alt.Chart(df_person)
        .mark_text(align="left", baseline="middle", dx=6, fontSize=11.5, fontWeight=600, color="#0F172A")
        .encode(
            x=alt.X("소요시간(분):Q"),
            y=alt.Y("참여자:N", sort="-x"),
            text=alt.Text("소요시간(분):Q", format=".1f"),
        )
    )
    return (
        alt.layer(bars, labels)
        .properties(height=205)
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="#E2E8F0",
            gridDash=[3, 3],
            domainColor="#CBD5E1",
            labelColor="#334155",
            titleColor="#334155",
            labelFont="Pretendard Variable, Apple SD Gothic Neo, Malgun Gothic, sans-serif",
            titleFont="Pretendard Variable, Apple SD Gothic Neo, Malgun Gothic, sans-serif",
        )
    )


def _apply_preset(preset: dict[str, object]) -> None:
    """시연용 프리셋 클릭 시 사이드바·경로 입력 위젯 상태 일괄 갱신"""
    st.session_state["day_type"] = str(preset["day_type"])
    st.session_state["time_slot"] = str(preset["time_slot"])
    st.session_state["route_start"] = str(preset["start"])
    st.session_state["route_goal"] = str(preset["goal"])
    st.session_state["route_alpha"] = float(preset["alpha"])


def _init_session_state(station_names: list[str]) -> None:
    """초기 실행 시 세션 상태 기본값 설정"""
    first_preset = DEMO_ROUTE_PRESETS[0] if DEMO_ROUTE_PRESETS else {}
    default_start = str(first_preset.get("start", "잠실"))
    default_goal = str(first_preset.get("goal", "종로3가"))
    defaults: dict[str, object] = {
        "day_type": str(first_preset.get("day_type", "평일")),
        "time_slot": str(first_preset.get("time_slot", "08:00")),
        "route_start": default_start if default_start in station_names else station_names[0],
        "route_goal": default_goal if default_goal in station_names else station_names[-1],
        "route_alpha": float(first_preset.get("alpha", 1.2)),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    _inject_styles()
    network = get_network()
    station_names = network.get_all_station_names()
    _init_session_state(station_names)

    is_public_csv = network.data_source_mode == "public_csv"
    data_status_text = "실제 공공데이터 CSV 적용 중" if is_public_csv else "내장 서울 1~8호선 샘플 모드"
    data_dot_class = "is-comfort" if is_public_csv else "is-warn"

    # ── 사이드바: 전역 시간대 설정 & 프로젝트 메타정보 ────────────────────────
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">'
            '<div class="sidebar-brand-title">탐색 환경 설정</div>'
            '<p class="sidebar-brand-sub">서울교통공사 1~8호선 기준</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        day_type = st.selectbox("요일 구분", DAY_TYPES, key="day_type")
        time_slot = st.select_slider("출발 시간대 (30분 단위)", options=TIME_SLOTS, key="time_slot")

        st.markdown('<div class="sidebar-section-label">네트워크 데이터 현황</div>', unsafe_allow_html=True)
        note_html = (
            ""
            if is_public_csv
            else '<div class="sidebar-status-note">data/raw/ CSV 추가 시 자동 전환</div>'
        )
        st.markdown(
            '<div class="sidebar-status">'
            '<div class="sidebar-status-head">'
            f'<span class="status-dot {data_dot_class}"></span>'
            f'<span>{html.escape(data_status_text)}</span>'
            '</div>'
            f'{note_html}'
            '<div class="sidebar-stat-grid">'
            '<div class="sidebar-stat-row"><span class="sidebar-stat-key">호선별 노드 수</span>'
            f'<span class="sidebar-stat-val">{network.stats.get("nodes", 0):,}개</span></div>'
            '<div class="sidebar-stat-row"><span class="sidebar-stat-key">고유 역 수</span>'
            f'<span class="sidebar-stat-val">{network.stats.get("unique_stations", 0):,}개</span></div>'
            '<div class="sidebar-stat-row"><span class="sidebar-stat-key">연결 간선 (환승 포함)</span>'
            f'<span class="sidebar-stat-val">{network.stats.get("edges", 0):,}개</span></div>'
            '<div class="sidebar-stat-row"><span class="sidebar-stat-key">혼잡도 해시 엔트리</span>'
            f'<span class="sidebar-stat-val">{network.stats.get("congestion_entries", 0):,}건</span></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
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
                st.caption(f"· {desc}")

    # ── 메인 헤더 ────────────────────────────────────────────────────────────
    st.markdown(
        '<header class="app-header">'
        '<div>'
        '<h1 class="app-title">수도권 지하철 쾌적 경로 &amp; 약속 중간역 추천</h1>'
        '<p class="app-subtitle">탐욕(Greedy) &amp; 분할 정복(Divide &amp; Conquer) 전략 기반 시간대별 혼잡도 회피 노선 분석</p>'
        '</div>'
        '<div class="app-header-meta">'
        f'<span class="meta-pill">조회 기준 · {html.escape(day_type)} {html.escape(time_slot)}</span>'
        '<span class="meta-pill is-muted">'
        f'<span class="status-dot {data_dot_class}"></span>'
        f'{html.escape("공공데이터 CSV" if is_public_csv else "샘플 네트워크")}'
        '</span>'
        '</div>'
        '</header>',
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs([
        "쾌적 경로 탐색 · Dijkstra vs A*",
        "약속 중간역 추천 · BFS & Merge Sort",
    ])

    # ════════════════════════════════════════════════════════════════════════
    # 탭 1: 혼잡도 회피 쾌적 경로 탐색 및 Dijkstra vs A* 비교
    # ════════════════════════════════════════════════════════════════════════
    with tab1:
        with st.container(border=True):
            st.markdown('<div class="control-label">빠른 시연 프리셋</div>', unsafe_allow_html=True)
            preset_cols = st.columns(len(DEMO_ROUTE_PRESETS))
            curr_day = st.session_state.get("day_type")
            curr_slot = st.session_state.get("time_slot")
            curr_start = st.session_state.get("route_start")
            curr_goal = st.session_state.get("route_goal")
            curr_alpha = float(st.session_state.get("route_alpha", 1.2))
            for idx, (col, preset) in enumerate(zip(preset_cols, DEMO_ROUTE_PRESETS)):
                if preset["start"] in station_names and preset["goal"] in station_names:
                    is_active = (
                        curr_day == str(preset["day_type"])
                        and curr_slot == str(preset["time_slot"])
                        and curr_start == str(preset["start"])
                        and curr_goal == str(preset["goal"])
                        and abs(curr_alpha - float(preset["alpha"])) < 1e-6
                    )
                    col.button(
                        str(preset["label"]),
                        key=f"preset_{idx}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                        on_click=_apply_preset,
                        args=(preset,),
                    )

            st.markdown('<div class="control-divider"></div>', unsafe_allow_html=True)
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
            st.markdown(
                _render_insight_banner_html(
                    "error",
                    "선택한 출발역과 도착역 사이에 연결된 경로를 찾을 수 없습니다.",
                    "경로 탐색 불가",
                ),
                unsafe_allow_html=True,
            )
        else:
            # 단일 요약 배너
            if shortest["path"] != comfort["path"]:
                cong_diff = round(shortest["avg_congestion"] - comfort["avg_congestion"], 1)
                time_diff = round(comfort["total_time"] - shortest["total_time"], 1)
                if cong_diff > 0:
                    st.markdown(
                        _render_insight_banner_html(
                            "comfort",
                            f"<strong>쾌적 우회 경로 탐색 완료</strong> — 소요시간 <strong>{time_diff:+.1f}분</strong> 차이로 평균 혼잡도를 <strong>{cong_diff:.1f}%p 절감</strong>합니다.",
                            f"α={alpha:.1f} 우회 적용",
                        ),
                        unsafe_allow_html=True,
                    )
                else:
                    max_diff = round(shortest["max_congestion"] - comfort["max_congestion"], 1)
                    extra = f" (최대 혼잡도 {max_diff:.1f}%p 완화)" if max_diff > 0 else ""
                    st.markdown(
                        _render_insight_banner_html(
                            "neutral",
                            f"<strong>혼잡도 가중치 기반 대안 경로 탐색됨</strong> — 소요시간 <strong>{time_diff:+.1f}분</strong> 차이로 총 쾌적 비용이 더 낮은 경로를 선택했습니다{extra}.",
                            f"α={alpha:.1f} 대안 경로",
                        ),
                        unsafe_allow_html=True,
                    )
            elif alpha == 0.0:
                st.markdown(
                    _render_insight_banner_html(
                        "neutral",
                        "혼잡도 회피 강도(α)가 0.0이므로 일반 최단 시간 경로와 동일하게 탐색됩니다.",
                        "최단 시간 기준",
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    _render_insight_banner_html(
                        "neutral",
                        "현재 시간대와 회피 강도에서는 일반 최단 경로가 이미 가장 효율적인 쾌적 경로입니다. 출근(08:00)·퇴근(18:30) 시간대나 α 값을 높여 우회 효과를 확인해 보세요.",
                        "최적 경로 일치",
                    ),
                    unsafe_allow_html=True,
                )

            # 2열 경로 비교 카드
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    _render_route_card_html(
                        network=network,
                        route=shortest,
                        title="일반 최단 시간 경로",
                        badge_text="Dijkstra · α=0.0",
                        variant="shortest",
                    ),
                    unsafe_allow_html=True,
                )

            with c2:
                st.markdown(
                    _render_route_card_html(
                        network=network,
                        route=comfort,
                        title="혼잡 회피 쾌적 경로",
                        badge_text=f"Dijkstra · α={alpha:.1f}",
                        variant="comfort",
                        baseline=shortest,
                    ),
                    unsafe_allow_html=True,
                )

            # 지도 + 구간 혼잡도 차트 (카드 통일 및 높이 정렬)
            vis_col1, vis_col2 = st.columns([1.3, 1.0])
            with vis_col1:
                with st.container(border=True):
                    st.markdown(
                        '<div class="section-head">'
                        '<h3 class="section-title">경로 오버레이 지도</h3>'
                        '<p class="section-desc">파란 점선은 일반 최단 경로, 초록 실선은 혼잡 회피 쾌적 경로입니다.</p>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    route_map = _build_route_map(network, shortest, comfort)
                    st_folium(route_map, height=400, use_container_width=True, returned_objects=[])

            with vis_col2:
                with st.container(border=True):
                    st.markdown(
                        '<div class="section-head">'
                        '<h3 class="section-title">경유 구간별 혼잡도 비교 (%)</h3>'
                        '<p class="section-desc">도착역 기준 혼잡도와 정원(100%)·혼잡 주의(130%) 기준선을 함께 표시합니다.</p>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    cong_chart = _build_congestion_chart(shortest, comfort)
                    if cong_chart is not None:
                        st.altair_chart(cong_chart, use_container_width=True)
                    else:
                        st.markdown(
                            '<div class="panel-caption">출발역과 도착역이 동일해 구간 차트를 표시할 항목이 없습니다.</div>',
                            unsafe_allow_html=True,
                        )

            # Dijkstra vs A* 탐색 효율 비교 패널
            saved_nodes = comfort["visited_count"] - astar_res["visited_count"]
            saved_pct = (
                (saved_nodes / comfort["visited_count"] * 100.0)
                if comfort["visited_count"] > 0
                else 0.0
            )
            if saved_nodes > 0:
                saved_text = f"A* 방문 노드 {saved_nodes}개 절감 ({saved_pct:.1f}% 감소)"
            elif saved_nodes == 0:
                saved_text = "A* 방문 노드 동일 (0개 차이)"
            else:
                saved_text = f"A* 방문 노드 {abs(saved_nodes)}개 추가 탐색"

            cost_match = abs(comfort["total_cost"] - astar_res["total_cost"]) < 1e-2
            match_dot = "is-comfort" if cost_match else "is-warn"
            match_label = "최적해 100% 일치 (Admissible Heuristic)" if cost_match else "최적해 확인 필요"

            with st.container(border=True):
                st.markdown(
                    '<div class="analysis-header">'
                    '<div>'
                    '<h3 class="section-title">알고리즘 탐색 효율 비교 (Dijkstra vs A*)</h3>'
                    '<p class="section-desc">동일 쾌적 비용 조건에서 방문 노드 수와 탐색 시간을 비교합니다.</p>'
                    '</div>'
                    '<div class="analysis-badges">'
                    f'<span class="meta-pill"><span class="status-dot {match_dot}"></span>{match_label}</span>'
                    f'<span class="meta-pill is-muted">{saved_text}</span>'
                    '</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

                eff_table_html = _render_html_table(
                    headers=[
                        ("알고리즘", "left"),
                        ("최적 쾌적 비용", "right"),
                        ("실제 소요시간 (분)", "right"),
                        ("방문 노드 수", "right"),
                        ("실행 시간 (ms)", "right"),
                    ],
                    rows=[
                        [
                            "다익스트라 (Dijkstra / 탐욕 전략)",
                            f"{comfort['total_cost']:.2f}",
                            f"{comfort['total_time']:.1f}",
                            f"{comfort['visited_count']:,}",
                            f"{comfort['elapsed_ms']:.2f}",
                        ],
                        [
                            "A* 탐색 (위·경도 직선거리 휴리스틱)",
                            f"{astar_res['total_cost']:.2f}",
                            f"{astar_res['total_time']:.1f}",
                            f"{astar_res['visited_count']:,}",
                            f"{astar_res['elapsed_ms']:.2f}",
                        ],
                    ],
                )
                st.markdown(eff_table_html, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # 탭 2: 최소 정거장 탐색(BFS) & 약속 중간역 추천(Merge Sort)
    # ════════════════════════════════════════════════════════════════════════
    with tab2:
        # ── 섹션 A: BFS 최소 정거장 탐색 ─────────────────────────────────────
        with st.expander("보조 분석 · BFS 기반 최소 정거장 경로 조회", expanded=False):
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
                st.markdown(
                    _render_kpi_strip_html([
                        {"label": "최소 정거장 수", "value": f"{bfs_res['stops']}역"},
                        {"label": "환승 횟수", "value": f"{bfs_res['transfers']}회"},
                        {"label": "BFS 방문 노드", "value": f"{bfs_res['visited_count']}개"},
                        {"label": "실행 시간", "value": f"{bfs_res['elapsed_ms']}ms"},
                    ]),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="timeline-box">{_render_route_timeline_html(network, bfs_res["path"])}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    _render_insight_banner_html("warn", "두 역을 연결하는 경로를 찾지 못했습니다."),
                    unsafe_allow_html=True,
                )

        # ── 섹션 B: 다인원 약속 중간역 추천 (BFS 필터링 + 해시 테이블 + 병합 정렬) ──
        st.markdown(
            '<div class="section-head">'
            '<h3 class="section-title">다인원 약속 중간역 추천 (BFS 반경 필터링 → 병합 정렬 Top-5)</h3>'
            '<p class="section-desc">정렬 기준(분할 정복 병합 정렬): 1순위 최대 소요시간(공평성) → 2순위 평균 소요시간 → 3순위 평균 혼잡도</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        default_meeting_starts = [
            s for s in ["홍대입구", "잠실", "사당"] if s in station_names
        ]
        if len(default_meeting_starts) < 2:
            default_meeting_starts = station_names[:2]

        with st.container(border=True):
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
            st.markdown(
                _render_insight_banner_html(
                    "warn",
                    "약속 중간역을 계산하려면 최소 2개 이상의 출발역을 선택해 주세요.",
                ),
                unsafe_allow_html=True,
            )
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
                st.markdown(
                    _render_insight_banner_html(
                        "error",
                        "선택한 출발역들의 공통 도달 가능 중간역을 찾지 못했습니다.",
                    ),
                    unsafe_allow_html=True,
                )
            else:
                if rec_result["auto_expanded"]:
                    if rec_result["used_max_stops"] >= rec_result["total_stations"]:
                        st.markdown(
                            _render_insight_banner_html(
                                "neutral",
                                f"설정한 {max_stops}정거장 이내 교집합 후보가 부족해 탐색 범위를 <strong>전체 역 대상</strong>으로 자동 확장했습니다.",
                                "탐색 범위 확장",
                            ),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            _render_insight_banner_html(
                                "neutral",
                                f"설정한 {max_stops}정거장 이내 교집합 후보가 부족해 탐색 반경을 <strong>{rec_result['used_max_stops']}정거장</strong>으로 자동 확장했습니다.",
                                "탐색 범위 확장",
                            ),
                            unsafe_allow_html=True,
                        )

                # BFS 필터링 효과 요약 지표 (글자 잘림 없는 4열 KPI 스트립)
                total_st = rec_result["total_stations"]
                cand_st = rec_result["bfs_candidate_count"]
                pruned_pct = ((total_st - cand_st) / total_st * 100.0) if total_st > 0 else 0.0

                st.markdown(
                    _render_kpi_strip_html([
                        {"label": "전체 역 수", "value": f"{total_st}개"},
                        {
                            "label": "BFS 필터링 후보역",
                            "value": f"{cand_st}개",
                            "sub": f"-{pruned_pct:.1f}% 탐색 축소",
                            "sub_class": "is-comfort",
                        },
                        {
                            "label": "1위 추천 중간역",
                            "value": recs[0]["station_name"],
                            "sub": recs[0]["line"],
                        },
                        {"label": "전체 연산 시간", "value": f"{rec_result['elapsed_ms']}ms"},
                    ]),
                    unsafe_allow_html=True,
                )

                # 병합 정렬 Top-5 테이블 (일관된 카드 & 커스텀 HTML 정렬 표)
                with st.container(border=True):
                    st.markdown(
                        '<div class="section-head">'
                        '<h3 class="section-title">병합 정렬 Top-5 추천 중간역</h3>'
                        '<p class="section-desc">최대 소요시간(공평성) → 평균 소요시간 → 평균 혼잡도 순으로 정렬한 결과입니다.</p>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    top5_rows = [
                        [
                            f'<span class="rank-pill{" is-top1" if rank == 1 else ""}">{rank}위</span>',
                            item["station_name"],
                            item["line"],
                            f"{item['max_time']:.1f}",
                            f"{item['avg_time']:.1f}",
                            f"{item['avg_congestion']:.1f}",
                        ]
                        for rank, item in enumerate(recs, start=1)
                    ]
                    top5_html = _render_html_table(
                        headers=[
                            ("순위", "left"),
                            ("추천 중간역", "left"),
                            ("운행 노선", "left"),
                            ("최대 소요시간 (분)", "right"),
                            ("평균 소요시간 (분)", "right"),
                            ("평균 혼잡도 (%)", "right"),
                        ],
                        rows=top5_rows,
                        highlight_row=0,
                        raw_html_cols={0},
                    )
                    st.markdown(top5_html, unsafe_allow_html=True)

                # 지도 + 선택 추천역 기준 참여자별 소요시간 차트 (카드 통일 및 높이 정렬)
                res_col1, res_col2 = st.columns([1.2, 1.0])
                with res_col1:
                    with st.container(border=True):
                        st.markdown(
                            '<div class="section-head">'
                            '<h3 class="section-title">출발역 &amp; 추천 중간역 위치</h3>'
                            '<p class="section-desc">1위 추천역(초록), 2~5위 후보역(흰색) 및 참여자 출발역 위치를 표시합니다.</p>'
                            '</div>',
                            unsafe_allow_html=True,
                        )
                        meet_map = _build_meeting_map(network, selected_starts, recs)
                        st_folium(meet_map, height=460, use_container_width=True, returned_objects=[])

                with res_col2:
                    with st.container(border=True):
                        st.markdown(
                            '<div class="section-head">'
                            '<h3 class="section-title">추천역별 참여자 이동 시간 비교</h3>'
                            '<p class="section-desc">후보역을 선택해 참여자별 소요시간·혼잡도·환승 횟수를 확인합니다.</p>'
                            '</div>',
                            unsafe_allow_html=True,
                        )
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

                        bar_chart = _build_meeting_bar_chart(df_person)
                        st.altair_chart(bar_chart, use_container_width=True)

                        person_table_rows = [
                            [
                                p_label,
                                f"{info['time']:.1f}",
                                f"{info['avg_congestion']:.1f}",
                                f"{info['transfers']}회",
                            ]
                            for p_label, info in chosen_rec["per_person"].items()
                        ]
                        person_table_html = _render_html_table(
                            headers=[
                                ("참여자", "left"),
                                ("소요시간 (분)", "right"),
                                ("평균 혼잡도 (%)", "right"),
                                ("환승 횟수", "right"),
                            ],
                            rows=person_table_rows,
                        )
                        st.markdown(person_table_html, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
