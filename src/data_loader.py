"""
공공데이터 CSV 4종 로드, 전처리 및 지하철 네트워크 자료구조 구축 모듈

[Input 데이터 출처]
# 서울교통공사_지하철혼잡도정보: 공공데이터포털 (data.go.kr) / 서울 열린데이터광장
# 서울교통공사_역간거리: 국가철도공단 / 공공데이터포털 (data.go.kr)
# 서울교통공사_환승역거리 소요시간 정보: 공공데이터포털 (data.go.kr)
# 서울교통공사_1_8호선 역사 좌표(위경도) 정보: 공공데이터포털 (data.go.kr)
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from data.sample_builder import STATION_COORDS, build_sample_subway_network
from src.config import (
    DEFAULT_CONGESTION,
    DEFAULT_SEGMENT_TIME_MIN,
    DEFAULT_TRANSFER_TIME_MIN,
    MIN_EDGE_TIME_MIN,
    RAW_DATA_FILENAMES,
    SUPPORTED_LINES,
)
from src.models import EdgeInfo, StationMeta, SubwayNetwork

# 4개 공공데이터 파일 간 구 역명·지선 표기 불일치 통합 매핑
STATION_ALIASES: dict[str, str] = {
    "서울": "서울역",
    "이수": "총신대입구",
    "당고개": "불암산",
    "뚝섬유원지": "자양",
    "성수E": "성수",
    "응암S": "응암",
}

# 원본 좌표 CSV(seoul_coords.csv)의 누락(신설역) 및 오기 좌표 보정
# - 용답: 원본에 서울광장 좌표로 오기입 → 실제 역 좌표로 보정 (A* Admissible 보장)
# - 잠실새내/신답: 원본 좌표 오차 보정 / 암사역사공원: 8호선 연장 신설역 보완
COORD_OVERRIDES: dict[str, tuple[float, float]] = {
    "8호선_암사역사공원": (37.5594, 127.1369),
    "2호선_용답": (37.5619, 127.0508),
    "2호선_신답": (37.5700, 127.0465),
    "2호선_잠실새내": (37.5117, 127.0861),
}


def _resolve_file_ci(base_dir: Path, filename: str) -> Path | None:
    """대소문자를 구분하는 Linux(Streamlit Cloud) 환경에서도 .CSV / .csv 모두 인식"""
    direct = base_dir / filename
    if direct.exists():
        return direct
    if not base_dir.exists():
        return None
    target_lower = filename.lower()
    for entry in base_dir.iterdir():
        if entry.is_file() and entry.name.lower() == target_lower:
            return entry
    return None


def _raise_if_corrupted(df: pd.DataFrame, filepath: str | Path) -> None:
    """한글이 '�'(U+FFFD)로 덮어써진 손상 파일을 감지하여 명확한 오류 발생"""
    bad_char = "\ufffd"
    header_bad = any(bad_char in str(c) for c in df.columns)
    sample = df.head(200).select_dtypes(include=["object", "string"])
    cell_bad = any(
        sample[col].astype(str).str.contains(bad_char, regex=False).any()
        for col in sample.columns
    )
    if header_bad or cell_bad:
        raise ValueError(
            f"파일 인코딩이 손상되었습니다(한글이 '�'로 깨져 저장됨): {filepath}\n"
            "→ 원본 CSV를 공공데이터포털(data.go.kr)에서 다시 내려받아 "
            "data/raw/ 에 넣어 주세요. (편집기에서 열어 저장하지 마세요)"
        )


def read_csv_flexible(filepath: str | Path) -> pd.DataFrame:
    """UTF-8 / CP949 / EUC-KR 인코딩을 순차 시도하여 공공데이터 CSV 로드"""
    last_error: Exception | None = None
    for enc in ("utf-8-sig", "cp949", "euc-kr", "utf-8"):
        try:
            df = pd.read_csv(filepath, encoding=enc)
            df.columns = [str(c).strip() for c in df.columns]
            _raise_if_corrupted(df, filepath)
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"CSV 인코딩을 해석할 수 없습니다: {filepath}") from last_error


def normalize_station_name(raw_name: object) -> str:
    """
    역명 정규화
    - 괄호 부기명 제거: '서울대입구(관악구청)' -> '서울대입구'
    - 앞뒤 공백 및 불필요한 끝 '역' 제거 (단, '서울역'은 예외 유지)
    - 파일 간 별칭(이수↔총신대입구, 당고개↔불암산 등) 통일
    """
    if pd.isna(raw_name):
        return ""
    text = str(raw_name).strip()
    text = re.sub(r"\([^)]*\)", "", text).strip()
    text = re.sub(r"\s+", "", text)
    if text in STATION_ALIASES:
        return STATION_ALIASES[text]
    if text != "서울역" and len(text) >= 2 and text.endswith("역"):
        text = text[:-1]
    return STATION_ALIASES.get(text, text)


def normalize_line_name(raw_line: object) -> str:
    """호선 표기 통일: 2, '02호선', '2호선' -> '2호선'"""
    if pd.isna(raw_line):
        return ""
    text = str(raw_line).strip()
    match = re.fullmatch(r"0*([1-8])(?:호선)?", text)
    if match:
        return f"{int(match.group(1))}호선"
    return text


def normalize_day_type(raw_day: object) -> str:
    """요일 구분 통일: 평일 / 토요일 / 일요일"""
    text = str(raw_day).strip()
    if "평일" in text:
        return "평일"
    if "토" in text:
        return "토요일"
    return "일요일"


def normalize_time_slot(col_name: str) -> str | None:
    """'5시30분', '05:30', '23시00분', '00시30분' -> 'HH:MM' 포맷 변환"""
    match = re.search(r"(\d{1,2})\s*(?:시|:)\s*(\d{2})", str(col_name))
    if not match:
        return None
    hour = int(match.group(1)) % 24
    minute = int(match.group(2))
    return f"{hour:02d}:{minute:02d}"


def parse_duration_to_minutes(
    raw_value: object,
    default_min: float = DEFAULT_SEGMENT_TIME_MIN,
) -> float:
    """
    소요시간 문자열/숫자를 분(float) 단위로 변환
    - '02:13' -> 2.22분, '00:02:30' -> 2.5분, 150(초) -> 2.5분, 2.5(분) -> 2.5분
    """
    if pd.isna(raw_value):
        return max(MIN_EDGE_TIME_MIN, default_min)
    text = str(raw_value).strip()
    if not text:
        return max(MIN_EDGE_TIME_MIN, default_min)

    if ":" in text:
        parts = text.split(":")
        try:
            if len(parts) == 2:
                minutes, seconds = float(parts[0]), float(parts[1])
                total = minutes + seconds / 60.0
            elif len(parts) == 3:
                hours, minutes, seconds = float(parts[0]), float(parts[1]), float(parts[2])
                total = hours * 60.0 + minutes + seconds / 60.0
            else:
                total = default_min
            return round(max(MIN_EDGE_TIME_MIN, total), 2)
        except ValueError:
            return max(MIN_EDGE_TIME_MIN, default_min)

    try:
        numeric = float(re.sub(r"[^0-9.]", "", text))
        if numeric > 20.0:
            numeric = numeric / 60.0
        return round(max(MIN_EDGE_TIME_MIN, numeric), 2)
    except ValueError:
        return max(MIN_EDGE_TIME_MIN, default_min)


def distance_km_to_minutes(dist_km: float) -> float:
    """
    역간거리(km)를 예상 주행 소요시간(분)으로 환산
    - 서울 지하철 평균 표정속도 약 34 km/h + 역 정차·가감속 시간 0.5분 반영
    """
    return round(max(1.2, (max(0.1, dist_km) / 34.0) * 60.0 + 0.5), 2)


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """완전 일치 컬럼을 우선 탐색하고, 없으면 부분 일치 컬럼 반환"""
    for cand in candidates:
        if cand in df.columns:
            return cand
    for cand in candidates:
        for col in df.columns:
            if cand in col:
                return col
    return None


def build_congestion_table(df_cong: pd.DataFrame) -> dict[tuple[str, str, str], float]:
    """
    공공데이터 혼잡도 CSV를 해시 테이블로 구축
    - 키: (요일구분, node_id, 시간대)
    - 값: 혼잡도(%) — 상/하선(내/외선) 복수 행은 평균값으로 통합
    """
    # 자료구조: 해시 테이블 (dict)
    accumulator: dict[tuple[str, str, str], list[float]] = {}

    day_col = _find_column(df_cong, ["요일구분", "요일", "구분"])
    line_col = _find_column(df_cong, ["호선", "선명", "노선명"])
    station_col = _find_column(df_cong, ["출발역", "역명", "역사명"])

    if not (day_col and line_col and station_col):
        raise ValueError("혼잡도 CSV에서 필수 컬럼(구분/요일, 호선, 역명)을 찾을 수 없습니다.")

    time_cols: list[tuple[str, str]] = []
    for col in df_cong.columns:
        slot = normalize_time_slot(col)
        if slot is not None:
            time_cols.append((col, slot))

    for _, row in df_cong.iterrows():
        line = normalize_line_name(row[line_col])
        if line not in SUPPORTED_LINES:
            continue
        station = normalize_station_name(row[station_col])
        if not station:
            continue
        day_type = normalize_day_type(row[day_col])
        node_id = f"{line}_{station}"

        for raw_col, slot in time_cols:
            raw_val = row[raw_col]
            if pd.isna(raw_val):
                continue
            try:
                val = float(str(raw_val).strip())
            except ValueError:
                continue
            if val > 0:
                accumulator.setdefault((day_type, node_id, slot), []).append(val)

    # 자료구조: 해시 테이블 (dict) — O(1) 평균 시간복잡도로 시간대별 혼잡도 조회
    congestion_map: dict[tuple[str, str, str], float] = {
        key: round(sum(vals) / len(vals), 1) if vals else DEFAULT_CONGESTION
        for key, vals in accumulator.items()
    }
    return congestion_map


def build_subway_graph(
    df_edges: pd.DataFrame,
    df_transfers: pd.DataFrame | None = None,
) -> tuple[dict[str, dict[str, EdgeInfo]], dict[str, list[str]]]:
    """
    역간거리/소요시간 CSV 및 환승 정보 CSV로부터 가중치 그래프(인접 리스트) 구축
    - 지선·분기점(2호선 성수/신정지선, 5호선 하남/마천선) 오연결 방지
    - 2호선 본선 순환(을지로입구↔시청) 및 6호선 응암순환(구산↔응암↔새절) 반영
    """
    # 자료구조: 가중치 그래프 (인접 리스트)
    graph: dict[str, dict[str, EdgeInfo]] = {}
    # 자료구조: 해시 테이블 (dict) — 역명 → 노드 ID 목록 매핑
    name_to_nodes: dict[str, list[str]] = {}

    def _register_node(line: str, name: str) -> str:
        node_id = f"{line}_{name}"
        graph.setdefault(node_id, {})
        name_to_nodes.setdefault(name, [])
        if node_id not in name_to_nodes[name]:
            name_to_nodes[name].append(node_id)
        return node_id

    def _add_edge(u: str, v: str, time_min: float, dist_km: float, is_transfer: bool = False) -> None:
        edge: EdgeInfo = {
            "time": round(max(MIN_EDGE_TIME_MIN, time_min), 2),
            "distance_km": round(max(0.1, dist_km), 2),
            "is_transfer": is_transfer,
        }
        graph.setdefault(u, {})[v] = edge
        graph.setdefault(v, {})[u] = edge

    line_col = _find_column(df_edges, ["호선", "선명", "노선명", "노선"])
    from_col = _find_column(df_edges, ["출발역", "이전역"])
    to_col = _find_column(df_edges, ["도착역", "다음역"])
    station_col = _find_column(df_edges, ["역명", "역사명"])
    time_col = _find_column(df_edges, ["소요시간", "시간"])
    dist_col = _find_column(df_edges, ["역간거리", "거리"])

    if not line_col:
        raise ValueError("역간거리 CSV에서 호선/선명 컬럼을 찾을 수 없습니다.")

    if from_col and to_col:
        # 형식 A: 명시적 (출발역, 도착역) 간선 리스트
        for _, row in df_edges.iterrows():
            line = normalize_line_name(row[line_col])
            if line not in SUPPORTED_LINES:
                continue
            s_from = normalize_station_name(row[from_col])
            s_to = normalize_station_name(row[to_col])
            if not s_from or not s_to or s_from == s_to:
                continue
            u = _register_node(line, s_from)
            v = _register_node(line, s_to)
            try:
                d_km = float(row[dist_col]) if dist_col and pd.notna(row[dist_col]) else 1.1
            except ValueError:
                d_km = 1.1
            t_min = (
                parse_duration_to_minutes(row[time_col])
                if time_col and pd.notna(row[time_col])
                else distance_km_to_minutes(d_km)
            )
            _add_edge(u, v, t_min, d_km, is_transfer=False)
    elif station_col:
        # 형식 B: 호선별 역 순서 나열형 CSV (국가철도공단 / 서울교통공사 역간거리)
        prev_line: str | None = None
        prev_node: str | None = None
        prev_dist: float | None = None
        prev_was_new = False
        in_line2_branch = False
        seen_in_line: set[str] = set()
        line_row_idx = 0

        for _, row in df_edges.iterrows():
            line = normalize_line_name(row[line_col])
            if line not in SUPPORTED_LINES:
                continue
            name = normalize_station_name(row[station_col])
            if not name:
                continue

            if line != prev_line:
                seen_in_line = set()
                prev_node = None
                prev_dist = None
                prev_was_new = False
                in_line2_branch = False
                line_row_idx = 0

            curr_dist: float | None = None
            if dist_col and pd.notna(row[dist_col]):
                try:
                    curr_dist = float(row[dist_col])
                except ValueError:
                    curr_dist = None

            curr_node = _register_node(line, name)
            curr_is_new = curr_node not in seen_in_line
            if line == "2호선" and not curr_is_new:
                in_line2_branch = True

            # 지선 종착역(NaN/0.0) 및 새 지선 시작점(예: 2호선 을지로입구 -> 성수) 분절 처리
            should_connect = True
            if prev_node is None or prev_node == curr_node:
                should_connect = False
            elif prev_dist is None:
                should_connect = False
            elif line_row_idx > 1 and prev_dist == 0.0:
                should_connect = False
            elif prev_was_new and not curr_is_new:
                should_connect = False

            if should_connect and prev_node is not None:
                # 1호선 및 2호선 본선(시청~을지로입구)은 '이전역→현재역' 거리(curr_dist),
                # 2호선 지선(성수·신정지선) 및 3~8호선은 '현재역→다음역' 거리(prev_dist) 사용
                if line == "1호선" or (line == "2호선" and not in_line2_branch):
                    d_km = curr_dist if (curr_dist is not None and curr_dist > 0) else 1.0
                else:
                    d_km = (
                        prev_dist
                        if (prev_dist is not None and prev_dist > 0)
                        else (curr_dist if (curr_dist is not None and curr_dist > 0) else 1.1)
                    )
                t_min = (
                    parse_duration_to_minutes(row[time_col])
                    if time_col and pd.notna(row[time_col])
                    else distance_km_to_minutes(d_km)
                )
                _add_edge(prev_node, curr_node, t_min, d_km, is_transfer=False)

            seen_in_line.add(curr_node)
            prev_line = line
            prev_node = curr_node
            prev_dist = curr_dist
            prev_was_new = curr_is_new
            line_row_idx += 1

        # 2호선 본선 순환 연결 보장 (을지로입구 <-> 시청, 0.7km)
        if "2호선_을지로입구" in graph and "2호선_시청" in graph:
            _add_edge("2호선_을지로입구", "2호선_시청", distance_km_to_minutes(0.7), 0.7, is_transfer=False)

        # 6호선 응암순환선 보정 (구산↔새절 제거, 구산↔응암↔새절 연결)
        if "6호선_구산" in graph and "6호선_새절" in graph and "6호선_응암" in graph:
            graph["6호선_구산"].pop("6호선_새절", None)
            graph["6호선_새절"].pop("6호선_구산", None)
            _add_edge("6호선_구산", "6호선_응암", distance_km_to_minutes(1.5), 1.5, is_transfer=False)
            _add_edge("6호선_응암", "6호선_새절", distance_km_to_minutes(0.9), 0.9, is_transfer=False)
    else:
        raise ValueError("역간거리 CSV에서 역명 컬럼을 찾을 수 없습니다.")

    # 환승 간선 연결 (공공데이터 환승 CSV 우선 적용)
    if df_transfers is not None and not df_transfers.empty:
        t_line_col = _find_column(df_transfers, ["호선", "선명"])
        t_station_col = _find_column(df_transfers, ["환승역명", "역명"])
        t_target_line_col = _find_column(df_transfers, ["환승노선", "연결호선"])
        t_time_col = _find_column(df_transfers, ["환승소요시간", "소요시간"])

        if t_line_col and t_station_col and t_target_line_col:
            for _, row in df_transfers.iterrows():
                l1 = normalize_line_name(row[t_line_col])
                l2 = normalize_line_name(row[t_target_line_col])
                name = normalize_station_name(row[t_station_col])
                u, v = f"{l1}_{name}", f"{l2}_{name}"
                if u in graph and v in graph and u != v:
                    t_min = parse_duration_to_minutes(
                        row[t_time_col] if t_time_col else None,
                        default_min=DEFAULT_TRANSFER_TIME_MIN,
                    )
                    _add_edge(u, v, t_min, 0.15, is_transfer=True)

    # 환승 CSV에 누락된 동일 역명 환승 쌍 자동 보완
    for _, nodes in name_to_nodes.items():
        if len(nodes) < 2:
            continue
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = nodes[i], nodes[j]
                if v not in graph[u]:
                    _add_edge(u, v, DEFAULT_TRANSFER_TIME_MIN, 0.15, is_transfer=True)

    return graph, name_to_nodes


def build_station_meta(
    graph: dict[str, dict[str, EdgeInfo]],
    df_coords: pd.DataFrame | None = None,
) -> dict[str, StationMeta]:
    """역사 좌표 CSV를 해시 테이블(StationMeta)로 구축하고 원본 누락·오기 좌표를 보정"""
    # 자료구조: 해시 테이블 (dict)
    coord_by_node: dict[str, tuple[float, float]] = {}
    coord_by_name: dict[str, tuple[float, float]] = dict(STATION_COORDS)

    if df_coords is not None and not df_coords.empty:
        line_col = _find_column(df_coords, ["호선", "선명", "노선명", "노선"])
        name_col = _find_column(df_coords, ["역사명", "역명"])
        lat_col = _find_column(df_coords, ["위도", "lat", "LAT"])
        lng_col = _find_column(df_coords, ["경도", "lng", "lon", "LNG", "LON"])

        if name_col and lat_col and lng_col:
            for _, row in df_coords.iterrows():
                name = normalize_station_name(row[name_col])
                if not name:
                    continue
                try:
                    lat = float(row[lat_col])
                    lng = float(row[lng_col])
                except (ValueError, TypeError):
                    continue
                coord_by_name[name] = (lat, lng)
                if line_col:
                    line = normalize_line_name(row[line_col])
                    coord_by_node[f"{line}_{name}"] = (lat, lng)

    # 원본 좌표 누락·오기 보정치 최종 덮어쓰기
    coord_by_node.update(COORD_OVERRIDES)

    station_meta: dict[str, StationMeta] = {}
    for node_id in graph:
        line, name = node_id.split("_", 1)
        lat, lng = coord_by_node.get(
            node_id,
            coord_by_name.get(name, (37.5665, 126.9780)),
        )
        station_meta[node_id] = {
            "node_id": node_id,
            "name": name,
            "line": line,
            "lat": lat,
            "lng": lng,
        }
    return station_meta


def load_subway_network(raw_dir: str = "data/raw") -> SubwayNetwork:
    """
    지하철 네트워크 로드 진입점
    - data/raw/ 에 필수 공공데이터 CSV(혼잡도, 역간거리)가 존재하면 실제 데이터로 구축
    - 파일이 없으면 내장 서울 1~8호선 샘플 네트워크로 자동 폴백
    """
    base_path = Path(raw_dir)
    cong_path = _resolve_file_ci(base_path, RAW_DATA_FILENAMES["congestion"])
    edges_path = _resolve_file_ci(base_path, RAW_DATA_FILENAMES["edges"])
    transfers_path = _resolve_file_ci(base_path, RAW_DATA_FILENAMES["transfers"])
    coords_path = _resolve_file_ci(base_path, RAW_DATA_FILENAMES["coords"])

    if not (cong_path and edges_path):
        return build_sample_subway_network()

    df_cong = read_csv_flexible(cong_path)
    df_edges = read_csv_flexible(edges_path)
    df_transfers = read_csv_flexible(transfers_path) if transfers_path else None
    df_coords = read_csv_flexible(coords_path) if coords_path else None

    congestion_map = build_congestion_table(df_cong)
    graph, name_to_nodes = build_subway_graph(df_edges, df_transfers)
    station_meta = build_station_meta(graph, df_coords)

    edge_count = sum(len(nbrs) for nbrs in graph.values()) // 2
    sources = [
        f"서울교통공사_지하철혼잡도정보 ({len(df_cong):,}행) — 공공데이터포털",
        f"서울교통공사_역간거리 ({len(df_edges):,}행) — 공공데이터포털",
    ]
    if df_transfers is not None:
        sources.append(f"서울교통공사_환승역거리 소요시간 ({len(df_transfers):,}행) — 공공데이터포털")
    if df_coords is not None:
        sources.append(f"서울교통공사_1~8호선 역사 좌표 ({len(df_coords):,}행) — 공공데이터포털")

    return SubwayNetwork(
        graph=graph,
        congestion_map=congestion_map,
        station_meta=station_meta,
        name_to_nodes=name_to_nodes,
        data_source_mode="public_csv",
        source_descriptions=sources,
        stats={
            "nodes": len(graph),
            "unique_stations": len(name_to_nodes),
            "edges": edge_count,
            "congestion_entries": len(congestion_map),
        },
    )


if __name__ == "__main__":
    net = load_subway_network()
    print(f"[로드 완료] 모드: {net.data_source_mode}, 통계: {net.stats}")