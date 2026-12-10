"""
모듈 간 입·출력 데이터 스키마 정의
- TypedDict 및 dataclass를 사용해 경로 탐색/중간역 추천/UI 간 데이터 계약을 명확히 유지
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypedDict


class EdgeInfo(TypedDict):
    """가중치 그래프 간선 정보"""
    time: float          # 기본 소요시간 (분, 항상 > 0)
    distance_km: float   # 역간 거리 (km)
    is_transfer: bool    # 환승 간선 여부


class StationMeta(TypedDict):
    """지하철 역 메타데이터 (해시 테이블 값)"""
    node_id: str         # 고유 노드 ID (예: "2호선_강남")
    name: str            # 정규화된 역명 (예: "강남")
    line: str            # 정규화된 호선 (예: "2호선")
    lat: float           # 위도
    lng: float           # 경도


class SegmentDetail(TypedDict):
    """경로 내 구간별 상세 정보 (UI 차트·타임라인 표시용)"""
    from_node: str
    to_node: str
    from_name: str
    to_name: str
    line: str
    time: float
    cost: float
    congestion: float
    is_transfer: bool


class RouteResult(TypedDict):
    """경로 탐색 결과 (Dijkstra / A* 공통 반환 형식)"""
    found: bool
    algorithm: str
    path: list[str]
    total_time: float
    total_cost: float
    avg_congestion: float
    max_congestion: float
    transfers: int
    stops: int
    visited_count: int
    elapsed_ms: float
    segment_details: list[SegmentDetail]


class BFSRouteResult(TypedDict):
    """BFS 최소 정거장 탐색 결과"""
    found: bool
    path: list[str]
    stops: int
    transfers: int
    visited_count: int
    elapsed_ms: float


class PersonTravelInfo(TypedDict):
    """약속 중간역 추천 시 개별 출발자의 이동 지표"""
    start_station: str
    time: float
    avg_congestion: float
    transfers: int


class MeetingCandidate(TypedDict):
    """약속 중간역 후보 1건의 집계 지표 (병합 정렬 대상)"""
    station_name: str
    node_id: str
    line: str
    max_time: float
    avg_time: float
    avg_congestion: float
    per_person: dict[str, PersonTravelInfo]


class MeetingRecommendationResult(TypedDict):
    """약속 중간역 추천 전체 반환 결과"""
    recommendations: list[MeetingCandidate]
    total_stations: int
    bfs_candidate_count: int
    used_max_stops: int
    auto_expanded: bool
    elapsed_ms: float


@dataclass
class SubwayNetwork:
    """전처리 완료된 수도권 지하철 네트워크 컨테이너"""
    # 자료구조: 가중치 그래프 (인접 리스트) — {node_id: {neighbor_id: EdgeInfo}}
    graph: dict[str, dict[str, EdgeInfo]] = field(default_factory=dict)

    # 자료구조: 해시 테이블 (dict) — {(day_type, node_id, time_slot): congestion_pct}
    congestion_map: dict[tuple[str, str, str], float] = field(default_factory=dict)

    # 자료구조: 해시 테이블 (dict) — {node_id: StationMeta}
    station_meta: dict[str, StationMeta] = field(default_factory=dict)

    # 자료구조: 해시 테이블 (dict) — {station_name: [node_id, ...]}
    name_to_nodes: dict[str, list[str]] = field(default_factory=dict)

    data_source_mode: str = "sample_fallback"  # "public_csv" | "sample_fallback"
    source_descriptions: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)

    def get_all_station_names(self) -> list[str]:
        """UI 드롭다운용 가나다순 전체 역명 목록 반환"""
        return sorted(self.name_to_nodes.keys())