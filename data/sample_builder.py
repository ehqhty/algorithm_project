"""
서울교통공사 1~8호선 주요 노선 및 환승역 내장 샘플 네트워크 생성기
- 용도: data/raw/ 에 공공데이터포털 CSV 4종이 아직 배치되지 않은 환경에서도
        즉시 실행 및 테스트(Dijkstra vs A*, 쾌적 우회, BFS, 병합정렬)가 가능하도록 지원
- 실제 서울 지하철 역사 위·경도 좌표 및 출퇴근 시간대 혼잡 특성을 반영
"""

from __future__ import annotations

import math

from src.config import DAY_TYPES, DEFAULT_TRANSFER_TIME_MIN, TIME_SLOTS
from src.models import EdgeInfo, StationMeta, SubwayNetwork

# 실제 서울 주요 지하철역 위·경도 좌표 (역명: (lat, lng))
STATION_COORDS: dict[str, tuple[float, float]] = {
    # 1호선 & 도심
    "서울역": (37.5547, 126.9707),
    "시청": (37.5657, 126.9769),
    "종각": (37.5702, 126.9830),
    "종로3가": (37.5716, 126.9918),
    "동대문": (37.5714, 127.0097),
    "신설동": (37.5753, 127.0249),
    "청량리": (37.5802, 127.0468),
    "용산": (37.5299, 126.9648),
    "노량진": (37.5142, 126.9424),
    "신길": (37.5171, 126.9171),
    "영등포": (37.5156, 126.9076),
    "신도림": (37.5088, 126.8913),
    # 2호선 주요 순환선
    "충정로": (37.5599, 126.9637),
    "신촌": (37.5551, 126.9369),
    "홍대입구": (37.5572, 126.9245),
    "합정": (37.5495, 126.9138),
    "당산": (37.5344, 126.9023),
    "영등포구청": (37.5249, 126.8959),
    "대림": (37.4933, 126.8958),
    "신림": (37.4842, 126.9297),
    "서울대입구": (37.4812, 126.9527),
    "사당": (37.4765, 126.9816),
    "교대": (37.4934, 127.0141),
    "강남": (37.4979, 127.0276),
    "역삼": (37.5006, 127.0364),
    "선릉": (37.5045, 127.0490),
    "삼성": (37.5088, 127.0631),
    "종합운동장": (37.5109, 127.0736),
    "잠실": (37.5133, 127.1001),
    "강변": (37.5351, 127.0947),
    "건대입구": (37.5404, 127.0692),
    "성수": (37.5446, 127.0560),
    "왕십리": (37.5615, 127.0377),
    "동대문역사문화공원": (37.5651, 127.0079),
    "을지로4가": (37.5669, 126.9980),
    "을지로3가": (37.5663, 126.9910),
    # 3호선 주요역
    "불광": (37.6105, 126.9299),
    "경복궁": (37.5758, 126.9736),
    "안국": (37.5765, 126.9854),
    "충무로": (37.5612, 126.9943),
    "약수": (37.5543, 127.0106),
    "옥수": (37.5407, 127.0179),
    "압구정": (37.5270, 127.0285),
    "고속터미널": (37.5049, 127.0049),
    "양재": (37.4841, 127.0341),
    "수서": (37.4874, 127.1014),
    "가락시장": (37.4925, 127.1182),
    # 4호선 주요역
    "노원": (37.6551, 127.0614),
    "성신여대입구": (37.5927, 127.0165),
    "혜화": (37.5823, 127.0019),
    "명동": (37.5609, 126.9863),
    "숙대입구": (37.5445, 126.9721),
    "삼각지": (37.5348, 126.9731),
    "이촌": (37.5223, 126.9743),
    "동작": (37.5029, 126.9793),
    # 5호선 주요역
    "김포공항": (37.5624, 126.8012),
    "까치산": (37.5318, 126.8467),
    "여의도": (37.5216, 126.9242),
    "공덕": (37.5440, 126.9516),
    "광화문": (37.5710, 126.9769),
    "군자": (37.5571, 127.0795),
    "천호": (37.5384, 127.1238),
    "올림픽공원": (37.5161, 127.1308),
    # 6호선 주요역
    "디지털미디어시티": (37.5767, 126.9009),
    "효창공원앞": (37.5392, 126.9613),
    "이태원": (37.5345, 126.9946),
    "신당": (37.5660, 127.0178),
    "석계": (37.6148, 127.0659),
    # 7호선 주요역
    "태릉입구": (37.6179, 127.0751),
    "강남구청": (37.5172, 127.0413),
    "논현": (37.5111, 127.0214),
    "이수": (37.4853, 126.9817),
    "보라매": (37.4999, 126.9204),
    "가산디지털단지": (37.4810, 126.8826),
    # 8호선 주요역
    "암사": (37.5502, 127.1275),
    "석촌": (37.5054, 127.1070),
    "복정": (37.4707, 127.1267),
    "모란": (37.4321, 127.1290),
}

# 노선별 역 순서 (인접 역 간 양방향 간선 생성; 2호선은 순환선 처리)
LINE_SEQUENCES: dict[str, list[str]] = {
    "1호선": [
        "청량리", "신설동", "동대문", "종로3가", "종각",
        "시청", "서울역", "용산", "노량진", "신길", "영등포", "신도림",
    ],
    "2호선": [
        "시청", "을지로3가", "동대문역사문화공원", "신당", "왕십리",
        "성수", "건대입구", "강변", "잠실", "종합운동장", "삼성",
        "선릉", "역삼", "강남", "교대", "사당", "서울대입구",
        "신림", "대림", "신도림", "영등포구청", "당산", "합정",
        "홍대입구", "신촌", "충정로",
    ],
    "3호선": [
        "불광", "경복궁", "안국", "종로3가", "을지로3가",
        "충무로", "약수", "옥수", "압구정", "고속터미널",
        "교대", "양재", "수서", "가락시장",
    ],
    "4호선": [
        "노원", "성신여대입구", "혜화", "동대문", "동대문역사문화공원",
        "충무로", "명동", "서울역", "숙대입구", "삼각지",
        "이촌", "동작", "이수", "사당",
    ],
    "5호선": [
        "김포공항", "까치산", "영등포구청", "신길", "여의도",
        "공덕", "충정로", "광화문", "종로3가", "을지로4가",
        "동대문역사문화공원", "왕십리", "군자", "천호", "올림픽공원",
    ],
    "6호선": [
        "불광", "디지털미디어시티", "합정", "공덕", "효창공원앞",
        "삼각지", "이태원", "약수", "신당", "석계", "태릉입구",
    ],
    "7호선": [
        "노원", "태릉입구", "군자", "건대입구", "강남구청",
        "논현", "고속터미널", "이수", "보라매", "대림", "가산디지털단지",
    ],
    "8호선": [
        "암사", "천호", "잠실", "석촌", "가락시장", "복정", "모란",
    ],
}

# 환승역별 실제 체감 환승 소요시간 (분) — 미지정 환승역은 기본값 3.5분 적용
CUSTOM_TRANSFER_MINUTES: dict[tuple[str, str, str], float] = {
    ("노원", "4호선", "7호선"): 4.5,
    ("서울역", "1호선", "4호선"): 4.0,
    ("시청", "1호선", "2호선"): 3.5,
    ("종로3가", "1호선", "3호선"): 4.0,
    ("종로3가", "1호선", "5호선"): 5.5,
    ("종로3가", "3호선", "5호선"): 3.5,
    ("동대문역사문화공원", "2호선", "4호선"): 3.0,
    ("동대문역사문화공원", "2호선", "5호선"): 4.5,
    ("동대문역사문화공원", "4호선", "5호선"): 4.5,
    ("교대", "2호선", "3호선"): 3.5,
    ("사당", "2호선", "4호선"): 3.5,
    ("고속터미널", "3호선", "7호선"): 4.0,
    ("건대입구", "2호선", "7호선"): 3.0,
    ("잠실", "2호선", "8호선"): 4.0,
    ("신도림", "1호선", "2호선"): 3.0,
    ("대림", "2호선", "7호선"): 3.0,
    ("영등포구청", "2호선", "5호선"): 3.0,
    ("공덕", "5호선", "6호선"): 3.0,
    ("왕십리", "2호선", "5호선"): 3.0,
}

# 출퇴근 피크 시 혼잡도가 특히 높은 핵심 구간 (기준 혼잡도 배수)
HIGH_CONGESTION_STATIONS: dict[str, float] = {
    "2호선_신도림": 1.65,
    "2호선_대림": 1.58,
    "2호선_신림": 1.62,
    "2호선_서울대입구": 1.55,
    "2호선_사당": 1.60,
    "2호선_교대": 1.52,
    "2호선_강남": 1.65,
    "2호선_역삼": 1.50,
    "2호선_선릉": 1.48,
    "2호선_삼성": 1.45,
    "2호선_종합운동장": 1.38,
    "2호선_잠실": 1.45,
    "4호선_사당": 1.52,
    "4호선_이수": 1.48,
    "4호선_동작": 1.42,
    "4호선_삼각지": 1.35,
    "4호선_서울역": 1.40,
    "1호선_신도림": 1.45,
    "1호선_영등포": 1.38,
    "1호선_노량진": 1.42,
    "7호선_가산디지털단지": 1.45,
    "7호선_대림": 1.38,
    "7호선_고속터미널": 1.32,
}

# 상대적으로 쾌적한 노선별 기본 혼잡도 계수
LINE_BASE_FACTOR: dict[str, float] = {
    "1호선": 0.95,
    "2호선": 1.15,
    "3호선": 0.88,
    "4호선": 1.05,
    "5호선": 0.78,
    "6호선": 0.68,
    "7호선": 0.92,
    "8호선": 0.80,
}


def _approx_distance_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """두 좌표 간 구면 직선거리(km) 계산"""
    radius = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lng = math.radians(lng2 - lng1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lng / 2) ** 2
    )
    return 2 * radius * math.asin(min(1.0, math.sqrt(a)))


def _time_slot_profile(day_type: str, time_slot: str) -> float:
    """요일 및 시간대별 서울 지하철 평균 혼잡도 기준선(%) 생성"""
    hour, minute = map(int, time_slot.split(":"))
    t = hour + minute / 60.0
    if hour == 0:
        t = 24.0 + minute / 60.0

    if day_type == "평일":
        # 출근 피크 (07:30~09:00), 퇴근 피크 (17:30~19:30)
        morning_peak = 75.0 * math.exp(-((t - 8.2) ** 2) / 0.65)
        evening_peak = 70.0 * math.exp(-((t - 18.5) ** 2) / 0.85)
        midday = 34.0 if 10.0 <= t <= 16.5 else 20.0
        return max(15.0, midday + morning_peak + evening_peak)
    if day_type == "토요일":
        afternoon_peak = 45.0 * math.exp(-((t - 15.0) ** 2) / 6.0)
        return max(15.0, 22.0 + afternoon_peak)
    # 일요일
    afternoon_peak = 32.0 * math.exp(-((t - 15.5) ** 2) / 6.5)
    return max(12.0, 18.0 + afternoon_peak)


def build_sample_subway_network() -> SubwayNetwork:
    """
    서울 1~8호선 주요 노선 기반 샘플 지하철 네트워크 생성
    - CSV 원본이 없는 환경에서도 앱 및 테스트가 100% 동작하도록 보장
    """
    # 자료구조: 가중치 그래프 (인접 리스트)
    graph: dict[str, dict[str, EdgeInfo]] = {}
    # 자료구조: 해시 테이블 (dict) — 역 메타데이터 및 역명→노드 매핑
    station_meta: dict[str, StationMeta] = {}
    name_to_nodes: dict[str, list[str]] = {}
    # 자료구조: 해시 테이블 (dict) — (요일, 노드ID, 시간대) → 혼잡도(%)
    congestion_map: dict[tuple[str, str, str], float] = {}

    # 1. 노드 등록 및 동일 노선 간선 연결
    for line, stations in LINE_SEQUENCES.items():
        node_ids: list[str] = []
        for name in stations:
            node_id = f"{line}_{name}"
            lat, lng = STATION_COORDS.get(name, (37.5665, 126.9780))
            node_ids.append(node_id)

            graph.setdefault(node_id, {})
            station_meta[node_id] = {
                "node_id": node_id,
                "name": name,
                "line": line,
                "lat": lat,
                "lng": lng,
            }
            name_to_nodes.setdefault(name, [])
            if node_id not in name_to_nodes[name]:
                name_to_nodes[name].append(node_id)

        # 인접 역 간 양방향 간선 생성
        pairs = list(zip(node_ids[:-1], node_ids[1:]))
        if line == "2호선":
            # 2호선은 순환선이므로 마지막 역(충정로)과 첫 역(시청) 연결
            pairs.append((node_ids[-1], node_ids[0]))

        for u, v in pairs:
            dist_km = _approx_distance_km(
                station_meta[u]["lat"], station_meta[u]["lng"],
                station_meta[v]["lat"], station_meta[v]["lng"],
            )
            # 실거리(직선거리 × 굴곡계수 1.2) 기준 평균 표정속도 33km/h + 정차시간 반영
            travel_min = round(max(1.5, (dist_km * 1.2 / 33.0) * 60.0 + 0.6), 2)
            edge: EdgeInfo = {
                "time": travel_min,
                "distance_km": round(dist_km, 2),
                "is_transfer": False,
            }
            graph[u][v] = edge
            graph[v][u] = edge

    # 2. 환승역 간선 연결 (동일 역명을 공유하는 서로 다른 호선 노드 연결)
    for name, nodes in name_to_nodes.items():
        if len(nodes) < 2:
            continue
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = nodes[i], nodes[j]
                l1, l2 = station_meta[u]["line"], station_meta[v]["line"]
                transfer_time = (
                    CUSTOM_TRANSFER_MINUTES.get((name, l1, l2))
                    or CUSTOM_TRANSFER_MINUTES.get((name, l2, l1))
                    or DEFAULT_TRANSFER_TIME_MIN
                )
                t_edge: EdgeInfo = {
                    "time": transfer_time,
                    "distance_km": 0.15,
                    "is_transfer": True,
                }
                graph[u][v] = t_edge
                graph[v][u] = t_edge

    # 3. 요일·시간대별 혼잡도 해시 테이블 생성
    for node_id, meta in station_meta.items():
        line_factor = LINE_BASE_FACTOR.get(meta["line"], 0.9)
        station_factor = HIGH_CONGESTION_STATIONS.get(node_id, 1.0)
        for day_type in DAY_TYPES:
            for time_slot in TIME_SLOTS:
                base = _time_slot_profile(day_type, time_slot)
                # 평일 출퇴근 시간대에 핵심 혼잡역 가중 극대화
                if day_type == "평일" and time_slot in {
                    "07:30", "08:00", "08:30", "09:00",
                    "18:00", "18:30", "19:00",
                }:
                    val = base * line_factor * station_factor
                else:
                    val = base * line_factor * (0.85 + 0.15 * station_factor)
                congestion_map[(day_type, node_id, time_slot)] = round(
                    min(185.0, max(12.0, val)), 1
                )

    edge_count = sum(len(nbrs) for nbrs in graph.values()) // 2
    return SubwayNetwork(
        graph=graph,
        congestion_map=congestion_map,
        station_meta=station_meta,
        name_to_nodes=name_to_nodes,
        data_source_mode="sample_fallback",
        source_descriptions=[
            "내장 서울 1~8호선 주요 노선 샘플 데이터 (data/raw/ 공공데이터 CSV 4종 배치 시 자동 전환)"
        ],
        stats={
            "nodes": len(graph),
            "unique_stations": len(name_to_nodes),
            "edges": edge_count,
            "congestion_entries": len(congestion_map),
        },
    )