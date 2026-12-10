"""
[메뉴 1] 혼잡도 회피 쾌적 경로 탐색 엔진
- 적용 전략: 탐욕(Greedy) 전략 + 휴리스틱 기반 탐색
- 사용 자료구조: 가중치 그래프(인접 리스트), 우선순위 큐(최소 힙, heapq), 해시 테이블(dict)
- 사용 알고리즘: 다익스트라(Dijkstra), A* 탐색(A-Star)
"""

from __future__ import annotations

import heapq
import math
import time

from src.config import (
    DEFAULT_CONGESTION,
    MAX_SUBWAY_SPEED_KM_PER_MIN,
    TRANSFER_CONGESTION_FACTOR,
)
from src.models import (
    EdgeInfo,
    RouteResult,
    SegmentDetail,
    StationMeta,
    SubwayNetwork,
)


def get_station_congestion(
    congestion_map: dict[tuple[str, str, str], float],
    day_type: str,
    node_id: str,
    time_slot: str,
) -> float:
    """해시 테이블(dict)에서 특정 요일·노드·시간대의 혼잡도(%)를 O(1)에 조회"""
    return congestion_map.get((day_type, node_id, time_slot), DEFAULT_CONGESTION)


def calculate_edge_cost(
    edge: EdgeInfo,
    dest_congestion: float,
    alpha: float,
) -> float:
    """
    간선 가중치(쾌적 비용) 계산
    - alpha == 0.0: 순수 이동/환승 소요시간(분)
    - alpha > 0.0 : 기본 소요시간 * (1 + alpha * 보정계수 * (도착역 혼잡도 / 100))
    - 모든 입력이 양수이므로 반환 비용은 항상 edge["time"] 이상인 양수 보장
    """
    base_time = edge["time"]
    if alpha <= 0.0:
        return base_time

    factor = TRANSFER_CONGESTION_FACTOR if edge["is_transfer"] else 1.0
    penalty_ratio = alpha * factor * (dest_congestion / 100.0)
    return base_time * (1.0 + penalty_ratio)


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """두 위·경도 좌표 사이의 구면 직선거리(km) 계산"""
    earth_radius_km = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lng = math.radians(lng2 - lng1)
    a = (
        math.sin(d_lat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lng / 2.0) ** 2
    )
    return 2.0 * earth_radius_km * math.asin(min(1.0, math.sqrt(a)))


def heuristic_minutes(
    node_id: str,
    goal_nodes: set[str],
    station_meta: dict[str, StationMeta],
) -> float:
    """
    A* 알고리즘용 허용 휴리스틱 함수 h(n)
    - 현재 역에서 도착역(복수 호선 노드 중 최단 직선거리)까지의 직선거리(km)를
      지하철 최고 표정속도(1.0 km/min = 60 km/h)로 나눈 최소 예상 시간(분)
    - h(n) <= 실제 최단 소요시간 h*(n) 을 만족(Admissible)하므로 최적해를 보장
    """
    if node_id in goal_nodes:
        return 0.0

    curr_meta = station_meta.get(node_id)
    if curr_meta is None:
        return 0.0

    min_dist_km = float("inf")
    for g_node in goal_nodes:
        g_meta = station_meta.get(g_node)
        if g_meta is None:
            continue
        dist_km = haversine_km(
            curr_meta["lat"], curr_meta["lng"],
            g_meta["lat"], g_meta["lng"],
        )
        if dist_km < min_dist_km:
            min_dist_km = dist_km

    if math.isinf(min_dist_km):
        return 0.0
    return min_dist_km / MAX_SUBWAY_SPEED_KM_PER_MIN


def _empty_route_result(algorithm: str, elapsed_ms: float = 0.0) -> RouteResult:
    """경로를 찾지 못했거나 잘못된 역 입력 시 반환할 기본 결과 객체"""
    return {
        "found": False,
        "algorithm": algorithm,
        "path": [],
        "total_time": 0.0,
        "total_cost": 0.0,
        "avg_congestion": 0.0,
        "max_congestion": 0.0,
        "transfers": 0,
        "stops": 0,
        "visited_count": 0,
        "elapsed_ms": round(elapsed_ms, 3),
        "segment_details": [],
    }


def _reconstruct_route_result(
    algorithm: str,
    network: SubwayNetwork,
    came_from: dict[str, str | None],
    end_node: str,
    day_type: str,
    time_slot: str,
    alpha: float,
    visited_count: int,
    elapsed_ms: float,
) -> RouteResult:
    """부모 포인터(came_from)로부터 역순 추적하여 상세 경로 지표 계산"""
    path: list[str] = []
    curr: str | None = end_node
    while curr is not None:
        path.append(curr)
        curr = came_from.get(curr)
    path.reverse()

    # 출발역과 도착역이 동일한 경우
    if len(path) == 1:
        only_node = path[0]
        cong = get_station_congestion(network.congestion_map, day_type, only_node, time_slot)
        return {
            "found": True,
            "algorithm": algorithm,
            "path": path,
            "total_time": 0.0,
            "total_cost": 0.0,
            "avg_congestion": round(cong, 1),
            "max_congestion": round(cong, 1),
            "transfers": 0,
            "stops": 0,
            "visited_count": visited_count,
            "elapsed_ms": round(elapsed_ms, 3),
            "segment_details": [],
        }

    total_time = 0.0
    total_cost = 0.0
    weighted_cong_sum = 0.0
    max_cong = 0.0
    transfers = 0
    stops = 0
    segment_details: list[SegmentDetail] = []

    for u, v in zip(path[:-1], path[1:]):
        edge = network.graph[u][v]
        dest_cong = get_station_congestion(network.congestion_map, day_type, v, time_slot)
        seg_time = edge["time"]
        seg_cost = calculate_edge_cost(edge, dest_cong, alpha)

        total_time += seg_time
        total_cost += seg_cost
        weighted_cong_sum += dest_cong * seg_time
        if dest_cong > max_cong:
            max_cong = dest_cong

        if edge["is_transfer"]:
            transfers += 1
        else:
            stops += 1

        u_meta = network.station_meta[u]
        v_meta = network.station_meta[v]
        segment_details.append({
            "from_node": u,
            "to_node": v,
            "from_name": u_meta["name"],
            "to_name": v_meta["name"],
            "line": v_meta["line"],
            "time": round(seg_time, 2),
            "cost": round(seg_cost, 2),
            "congestion": round(dest_cong, 1),
            "is_transfer": edge["is_transfer"],
        })

    avg_cong = (weighted_cong_sum / total_time) if total_time > 0 else DEFAULT_CONGESTION

    return {
        "found": True,
        "algorithm": algorithm,
        "path": path,
        "total_time": round(total_time, 1),
        "total_cost": round(total_cost, 2),
        "avg_congestion": round(avg_cong, 1),
        "max_congestion": round(max_cong, 1),
        "transfers": transfers,
        "stops": stops,
        "visited_count": visited_count,
        "elapsed_ms": round(elapsed_ms, 3),
        "segment_details": segment_details,
    }


def dijkstra_route(
    network: SubwayNetwork,
    start_name: str,
    goal_name: str,
    day_type: str,
    time_slot: str,
    alpha: float = 0.0,
) -> RouteResult:
    """
    다익스트라(Dijkstra) 알고리즘 기반 최단·쾌적 경로 탐색
    - 탐욕(Greedy) 전략: 미방문 정점 중 현재 누적 비용이 가장 작은 정점을 우선순위 큐에서 꺼내 확정
    - 환승역의 경우 해당 역의 모든 호선 노드를 초기 비용 0으로 삽입하여 최적 승차 노선을 자동 결정
    """
    t0 = time.perf_counter()
    algo_label = "Dijkstra (일반 최단)" if alpha <= 0.0 else f"Dijkstra (쾌적 α={alpha:.1f})"

    start_nodes = network.name_to_nodes.get(start_name, [])
    goal_nodes = set(network.name_to_nodes.get(goal_name, []))
    if not start_nodes or not goal_nodes:
        return _empty_route_result(algo_label, (time.perf_counter() - t0) * 1000.0)

    if start_name == goal_name:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return _reconstruct_route_result(
            algo_label, network, {start_nodes[0]: None}, start_nodes[0],
            day_type, time_slot, alpha, visited_count=1, elapsed_ms=elapsed,
        )

    # 자료구조: 우선순위 큐 (최소 힙, heapq) — (누적비용, 삽입순서, 노드ID)
    priority_queue: list[tuple[float, int, str]] = []
    # 자료구조: 해시 테이블 (dict) — 최단 누적 비용 및 부모 노드 기록
    best_cost: dict[str, float] = {}
    came_from: dict[str, str | None] = {}
    settled: set[str] = set()

    seq = 0
    for s_node in start_nodes:
        best_cost[s_node] = 0.0
        came_from[s_node] = None
        heapq.heappush(priority_queue, (0.0, seq, s_node))
        seq += 1

    visited_count = 0
    reached_goal: str | None = None

    # 최단경로탐색(탐욕 전략): 다익스트라 알고리즘
    while priority_queue:
        curr_cost, _, u = heapq.heappop(priority_queue)

        if u in settled:
            continue
        settled.add(u)
        visited_count += 1

        # 도착역의 어느 호선 플랫폼이든 최초 확정되는 순간이 전역 최적해
        if u in goal_nodes:
            reached_goal = u
            break

        # 인접 간선 완화(Relaxation)
        for v, edge in network.graph.get(u, {}).items():
            if v in settled:
                continue
            dest_cong = get_station_congestion(network.congestion_map, day_type, v, time_slot)
            next_cost = curr_cost + calculate_edge_cost(edge, dest_cong, alpha)

            if next_cost < best_cost.get(v, float("inf")):
                best_cost[v] = next_cost
                came_from[v] = u
                heapq.heappush(priority_queue, (next_cost, seq, v))
                seq += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if reached_goal is None:
        return _empty_route_result(algo_label, elapsed_ms)

    return _reconstruct_route_result(
        algo_label, network, came_from, reached_goal,
        day_type, time_slot, alpha, visited_count, elapsed_ms,
    )


def astar_route(
    network: SubwayNetwork,
    start_name: str,
    goal_name: str,
    day_type: str,
    time_slot: str,
    alpha: float = 0.0,
) -> RouteResult:
    """
    A* (A-Star) 알고리즘 기반 휴리스틱 최단·쾌적 경로 탐색
    - 평가 함수: f(n) = g(n) + h(n)
      · g(n): 출발역에서 현재 역 n까지의 실제 누적 비용
      · h(n): 현재 역 n에서 도착역까지의 직선거리 기반 최소 예상 시간 (Admissible Heuristic)
    - 다익스트라와 동일한 최적 경로를 도출하면서 목적지 반대 방향 탐색을 억제해 방문 노드 수 절감
    """
    t0 = time.perf_counter()
    algo_label = f"A* 탐색 (쾌적 α={alpha:.1f})" if alpha > 0.0 else "A* 탐색 (일반 최단)"

    start_nodes = network.name_to_nodes.get(start_name, [])
    goal_nodes = set(network.name_to_nodes.get(goal_name, []))
    if not start_nodes or not goal_nodes:
        return _empty_route_result(algo_label, (time.perf_counter() - t0) * 1000.0)

    if start_name == goal_name:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return _reconstruct_route_result(
            algo_label, network, {start_nodes[0]: None}, start_nodes[0],
            day_type, time_slot, alpha, visited_count=1, elapsed_ms=elapsed,
        )

    # 자료구조: 우선순위 큐 (최소 힙, heapq) — (예상총비용 f(n), 실제누적비용 g(n), 삽입순서, 노드ID)
    open_heap: list[tuple[float, float, int, str]] = []
    g_score: dict[str, float] = {}
    came_from: dict[str, str | None] = {}
    closed: set[str] = set()

    seq = 0
    for s_node in start_nodes:
        g_score[s_node] = 0.0
        came_from[s_node] = None
        h_val = heuristic_minutes(s_node, goal_nodes, network.station_meta)
        heapq.heappush(open_heap, (h_val, 0.0, seq, s_node))
        seq += 1

    visited_count = 0
    reached_goal: str | None = None

    # 휴리스틱 최단경로탐색: A* 알고리즘
    while open_heap:
        _, curr_g, _, u = heapq.heappop(open_heap)

        if u in closed:
            continue
        closed.add(u)
        visited_count += 1

        if u in goal_nodes:
            reached_goal = u
            break

        for v, edge in network.graph.get(u, {}).items():
            if v in closed:
                continue
            dest_cong = get_station_congestion(network.congestion_map, day_type, v, time_slot)
            tentative_g = curr_g + calculate_edge_cost(edge, dest_cong, alpha)

            if tentative_g < g_score.get(v, float("inf")):
                g_score[v] = tentative_g
                came_from[v] = u
                f_val = tentative_g + heuristic_minutes(v, goal_nodes, network.station_meta)
                heapq.heappush(open_heap, (f_val, tentative_g, seq, v))
                seq += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if reached_goal is None:
        return _empty_route_result(algo_label, elapsed_ms)

    return _reconstruct_route_result(
        algo_label, network, came_from, reached_goal,
        day_type, time_slot, alpha, visited_count, elapsed_ms,
    )


def dijkstra_all_targets(
    network: SubwayNetwork,
    start_name: str,
    day_type: str,
    time_slot: str,
    alpha: float = 0.0,
) -> dict[str, dict[str, float | int]]:
    """
    단일 출발역에서 전체 네트워크의 모든 노드까지의 최단 소요시간·혼잡도 일괄 계산
    - [메뉴 2] 다인원 약속 중간역 추천 엔진에서 각 참여자별 이동 비용 산출 시 호출
    """
    start_nodes = network.name_to_nodes.get(start_name, [])
    if not start_nodes:
        return {}

    # 자료구조: 우선순위 큐 (최소 힙, heapq)
    pq: list[tuple[float, int, str]] = []
    # 노드별 최적 상태: (최적비용, 실제소요시간, 시간가중혼잡도합, 환승횟수)
    best_state: dict[str, tuple[float, float, float, int]] = {}
    settled: set[str] = set()

    seq = 0
    for s_node in start_nodes:
        init_cong = get_station_congestion(network.congestion_map, day_type, s_node, time_slot)
        best_state[s_node] = (0.0, 0.0, init_cong, 0)
        heapq.heappush(pq, (0.0, seq, s_node))
        seq += 1

    # 단일 출발점 전체 정점 최단경로탐색(탐욕 전략): 다익스트라 알고리즘
    while pq:
        curr_cost, _, u = heapq.heappop(pq)
        if u in settled:
            continue
        settled.add(u)

        _, curr_time, curr_w_cong, curr_transfers = best_state[u]

        for v, edge in network.graph.get(u, {}).items():
            if v in settled:
                continue
            dest_cong = get_station_congestion(network.congestion_map, day_type, v, time_slot)
            next_cost = curr_cost + calculate_edge_cost(edge, dest_cong, alpha)
            prev_best_cost = best_state[v][0] if v in best_state else float("inf")

            if next_cost < prev_best_cost:
                next_time = curr_time + edge["time"]
                next_w_cong = (curr_w_cong if curr_time > 0 else 0.0) + dest_cong * edge["time"]
                next_transfers = curr_transfers + (1 if edge["is_transfer"] else 0)
                best_state[v] = (next_cost, next_time, next_w_cong, next_transfers)
                heapq.heappush(pq, (next_cost, seq, v))
                seq += 1

    results: dict[str, dict[str, float | int]] = {}
    for node_id, (cost_val, time_val, w_cong_val, tr_val) in best_state.items():
        avg_cong = (w_cong_val / time_val) if time_val > 0 else w_cong_val
        results[node_id] = {
            "cost": round(cost_val, 2),
            "time": round(time_val, 1),
            "avg_congestion": round(avg_cong, 1),
            "transfers": tr_val,
        }
    return results


def compare_routing_modes(
    network: SubwayNetwork,
    start_name: str,
    goal_name: str,
    day_type: str,
    time_slot: str,
    alpha: float,
) -> dict[str, RouteResult]:
    """
    동일 출발·도착 조건에서 3가지 탐색 결과를 한 번에 생성
    1) shortest      : Dijkstra 일반 최단 시간 경로 (alpha=0.0)
    2) comfort       : Dijkstra 혼잡도 회피 쾌적 경로 (alpha=사용자 설정값)
    3) astar_comfort : A* 휴리스틱 쾌적 경로 (Dijkstra comfort와 최적해 일치·방문노드 비교용)
    """
    return {
        "shortest": dijkstra_route(network, start_name, goal_name, day_type, time_slot, alpha=0.0),
        "comfort": dijkstra_route(network, start_name, goal_name, day_type, time_slot, alpha=alpha),
        "astar_comfort": astar_route(network, start_name, goal_name, day_type, time_slot, alpha=alpha),
    }