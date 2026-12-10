"""
[메뉴 2] 최소 정거장 탐색 & 다인원 약속 중간역 추천 엔진
- 적용 전략: 분할 정복(Divide & Conquer) 전략
- 사용 자료구조: 큐(collections.deque), 해시 테이블(dict)
- 사용 알고리즘: 너비 우선 탐색(BFS), 병합 정렬(Merge Sort)
"""

from __future__ import annotations

from collections import deque
import time

from src.models import (
    BFSRouteResult,
    MeetingCandidate,
    MeetingRecommendationResult,
    PersonTravelInfo,
    SubwayNetwork,
)
from src.routing_engine import dijkstra_all_targets


def bfs_min_stops(
    network: SubwayNetwork,
    start_name: str,
    goal_name: str,
) -> BFSRouteResult:
    """
    너비 우선 탐색(BFS) 기반 최소 정거장 경로 탐색 (0-1 BFS)
    - 일반 이동 간선은 가중치 +1(append), 환승 간선은 정거장 수 증가 0(appendleft)으로 처리해 실제 정거장 수 최소화
    - 시간 복잡도: O(V + E)
    """
    t0 = time.perf_counter()
    start_nodes = network.name_to_nodes.get(start_name, [])
    goal_nodes = set(network.name_to_nodes.get(goal_name, []))

    if not start_nodes or not goal_nodes:
        return {
            "found": False,
            "path": [],
            "stops": 0,
            "transfers": 0,
            "visited_count": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if start_name == goal_name:
        return {
            "found": True,
            "path": [start_nodes[0]],
            "stops": 0,
            "transfers": 0,
            "visited_count": 1,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # 자료구조: 큐 (collections.deque) — 0-1 BFS 양방향 덱 (환승 0단계, 일반 이동 +1단계)
    queue: deque[str] = deque()
    # 자료구조: 해시 테이블 (dict) — 방문 여부 및 경로 역추적용 부모 노드 저장
    parent: dict[str, str | None] = {}
    dist: dict[str, int] = {}
    settled: set[str] = set()

    for s_node in start_nodes:
        parent[s_node] = None
        dist[s_node] = 0
        queue.append(s_node)

    visited_count = 0
    reached_goal: str | None = None

    # 최소정거장탐색: 너비 우선 탐색 (BFS)
    while queue:
        u = queue.popleft()
        if u in settled:
            continue
        settled.add(u)
        visited_count += 1

        if u in goal_nodes:
            reached_goal = u
            break

        u_dist = dist[u]
        for v, edge in network.graph.get(u, {}).items():
            # 환승 간선은 정거장 수 증가 0(appendleft), 일반 이동은 +1(append) — 0-1 BFS
            step_cost = 0 if edge["is_transfer"] else 1
            next_dist = u_dist + step_cost
            if next_dist < dist.get(v, 10**9):
                dist[v] = next_dist
                parent[v] = u
                if step_cost == 0:
                    queue.appendleft(v)
                else:
                    queue.append(v)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if reached_goal is None:
        return {
            "found": False,
            "path": [],
            "stops": 0,
            "transfers": 0,
            "visited_count": visited_count,
            "elapsed_ms": round(elapsed_ms, 3),
        }

    path: list[str] = []
    curr: str | None = reached_goal
    while curr is not None:
        path.append(curr)
        curr = parent.get(curr)
    path.reverse()

    stops = 0
    transfers = 0
    for u, v in zip(path[:-1], path[1:]):
        if network.graph[u][v]["is_transfer"]:
            transfers += 1
        else:
            stops += 1

    return {
        "found": True,
        "path": path,
        "stops": stops,
        "transfers": transfers,
        "visited_count": visited_count,
        "elapsed_ms": round(elapsed_ms, 3),
    }


def bfs_reachable_within(
    network: SubwayNetwork,
    start_name: str,
    max_stops: int,
) -> set[str]:
    """
    출발역에서 max_stops 이내로 도달 가능한 역명 집합을 BFS로 추출
    - 약속 중간역 추천 시 지나치게 먼 외곽역을 사전 제외(Pruning)하는 필터로 활용
    """
    start_nodes = network.name_to_nodes.get(start_name, [])
    if not start_nodes:
        return set()

    # 자료구조: 큐 (collections.deque) — 0-1 BFS 양방향 덱 (환승 0단계, 일반 이동 +1단계)
    queue: deque[str] = deque()
    # 자료구조: 해시 테이블 (dict) — 노드별 최소 도달 깊이 기록
    depth_map: dict[str, int] = {}
    settled: set[str] = set()
    reachable_stations: set[str] = {start_name}

    for s_node in start_nodes:
        depth_map[s_node] = 0
        queue.append(s_node)

    # 후보역 반경 필터링: 너비 우선 탐색 (BFS)
    while queue:
        u = queue.popleft()
        if u in settled:
            continue
        settled.add(u)
        depth = depth_map[u]
        if depth >= max_stops:
            continue

        for v, edge in network.graph.get(u, {}).items():
            # 환승 간선은 정거장 수 증가 없이 동일 깊이 유지 (0-1 BFS)
            step_cost = 0 if edge["is_transfer"] else 1
            next_depth = depth + step_cost
            if next_depth <= max_stops and next_depth < depth_map.get(v, 10**9):
                depth_map[v] = next_depth
                v_meta = network.station_meta.get(v)
                if v_meta is not None:
                    reachable_stations.add(v_meta["name"])
                if step_cost == 0:
                    queue.appendleft(v)
                else:
                    queue.append(v)

    return reachable_stations


def _is_better_or_equal(left: MeetingCandidate, right: MeetingCandidate) -> bool:
    """
    중간역 후보 다중 정렬 기준 비교 함수 (left <= right 이면 True)
    - 1순위: max_time 오름차순 (친구 중 가장 오래 걸리는 사람의 시간 최소화 → 공평성)
    - 2순위: avg_time 오름차순 (전체 평균 이동 시간 최소화 → 효율성)
    - 3순위: avg_congestion 오름차순 (평균 탑승 혼잡도 최소화 → 쾌적성)
    - 동점일 때 True를 반환하여 병합 정렬의 안정 정렬(Stable Sort) 성질을 보존
    """
    left_key = (left["max_time"], left["avg_time"], left["avg_congestion"])
    right_key = (right["max_time"], right["avg_time"], right["avg_congestion"])
    return left_key <= right_key


def _merge_sorted_halves(
    left: list[MeetingCandidate],
    right: list[MeetingCandidate],
) -> list[MeetingCandidate]:
    """정렬된 두 부분 리스트(left, right)를 하나로 병합(Conquer/Combine)"""
    merged: list[MeetingCandidate] = []
    i = 0
    j = 0
    len_l = len(left)
    len_r = len(right)

    while i < len_l and j < len_r:
        if _is_better_or_equal(left[i], right[j]):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    if i < len_l:
        merged.extend(left[i:])
    if j < len_r:
        merged.extend(right[j:])
    return merged


def merge_sort_candidates(candidates: list[MeetingCandidate]) -> list[MeetingCandidate]:
    """
    분할 정복(Divide & Conquer) 전략 기반 병합 정렬(Merge Sort) 직접 구현
    - 시간 복잡도: 최선·평균·최악 모두 O(N log N) 보장
    - 안정 정렬(Stable Sort)이므로 다중 기준 정렬 시 기존 순서를 일관되게 유지
    """
    # 후보역 다중기준 정렬(분할 정복 전략): 병합 정렬 (Merge Sort)
    n = len(candidates)
    if n <= 1:
        return list(candidates)

    mid = n // 2
    left_sorted = merge_sort_candidates(candidates[:mid])
    right_sorted = merge_sort_candidates(candidates[mid:])
    return _merge_sorted_halves(left_sorted, right_sorted)


def recommend_meeting_stations(
    network: SubwayNetwork,
    start_names: list[str],
    day_type: str,
    time_slot: str,
    max_stops: int = 15,
    alpha: float = 0.0,
    top_k: int = 5,
) -> MeetingRecommendationResult:
    """
    2~4인 출발역 기준 공평·쾌적 약속 중간역 Top-K 추천
    1단계: 각 출발역에서 BFS로 max_stops 이내 도달 가능 역 교집합 산출 (외곽역 조기 제거)
    2단계: 각 출발역별 다익스트라 최단 시간·혼잡도를 해시 테이블에 후보역 단위로 집계
    3단계: 직접 구현한 병합 정렬(Merge Sort)로 다중 기준 순위 산출
    """
    t0 = time.perf_counter()
    valid_starts = [s for s in start_names if s in network.name_to_nodes]
    total_stations = len(network.name_to_nodes)

    if len(valid_starts) < 2:
        return {
            "recommendations": [],
            "total_stations": total_stations,
            "bfs_candidate_count": 0,
            "used_max_stops": max_stops,
            "auto_expanded": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # 1단계: BFS 기반 도달 가능 역 교집합 필터링
    used_max_stops = max_stops
    auto_expanded = False
    unique_starts = list(dict.fromkeys(valid_starts))

    def _intersect_reachable(limit: int) -> set[str]:
        sets = [bfs_reachable_within(network, s, limit) for s in unique_starts]
        common = set(sets[0])
        for s_set in sets[1:]:
            common &= s_set
        return common

    candidate_names = _intersect_reachable(used_max_stops)
    if len(candidate_names) < top_k:
        # 교집합 후보가 부족하면 +10정거장씩 단계적 확장, 끝까지 부족하면 전체 역까지 확장
        auto_expanded = True
        while len(candidate_names) < top_k and used_max_stops < total_stations:
            used_max_stops = min(used_max_stops + 10, total_stations)
            candidate_names = _intersect_reachable(used_max_stops)

    # 2단계: 출발자별 다익스트라 비용 계산 및 해시 테이블 집계
    # 동일 역에서 출발하는 인원도 구분할 수 있도록 참여자 라벨 부여
    participant_labels: list[tuple[str, str]] = []
    for idx, s_name in enumerate(valid_starts):
        participant_labels.append((f"출발{idx + 1} ({s_name})", s_name))

    # 출발역명 중복 시 다익스트라 결과 재사용
    all_targets_cache: dict[str, dict[str, dict[str, float | int]]] = {}
    for s_name in unique_starts:
        all_targets_cache[s_name] = dijkstra_all_targets(
            network, s_name, day_type, time_slot, alpha=alpha
        )

    # 자료구조: 해시 테이블 (dict) — {역명: 각 참여자별 최단 도달 플랫폼 기준 MeetingCandidate}
    candidate_table: dict[str, MeetingCandidate] = {}

    for st_name in candidate_names:
        platform_nodes = sorted(network.name_to_nodes.get(st_name, []))
        if not platform_nodes:
            continue

        per_person: dict[str, PersonTravelInfo] = {}
        times: list[float] = []
        congs: list[float] = []
        reachable_all = True

        for label, s_name in participant_labels:
            # 약속 장소에서는 하차 후 개찰구 밖에서 만나므로, 참여자별 최단 도달 플랫폼을 개별 선택
            best_target_info: dict[str, float | int] | None = None
            best_key: tuple[float, float, int] | None = None

            for node_id in platform_nodes:
                target_info = all_targets_cache[s_name].get(node_id)
                if target_info is None:
                    continue
                key = (
                    float(target_info["time"]),
                    float(target_info["avg_congestion"]),
                    int(target_info["transfers"]),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_target_info = target_info

            if best_target_info is None:
                reachable_all = False
                break

            t_val = float(best_target_info["time"])
            c_val = float(best_target_info["avg_congestion"])
            tr_val = int(best_target_info["transfers"])
            times.append(t_val)
            congs.append(c_val)
            per_person[label] = {
                "start_station": s_name,
                "time": t_val,
                "avg_congestion": c_val,
                "transfers": tr_val,
            }

        if not reachable_all or not times:
            continue

        rep_node_id = platform_nodes[0]
        rep_line = "/".join(
            sorted({network.station_meta[nid]["line"] for nid in platform_nodes})
        )
        candidate_table[st_name] = {
            "station_name": st_name,
            "node_id": rep_node_id,
            "line": rep_line,
            "max_time": round(max(times), 1),
            "avg_time": round(sum(times) / len(times), 1),
            "avg_congestion": round(sum(congs) / len(congs), 1),
            "per_person": per_person,
        }

    # 3단계: 분할 정복 병합 정렬(Merge Sort)로 최종 순위 결정
    sorted_candidates = merge_sort_candidates(list(candidate_table.values()))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "recommendations": sorted_candidates[:top_k],
        "total_stations": total_stations,
        "bfs_candidate_count": len(candidate_table),
        "used_max_stops": used_max_stops,
        "auto_expanded": auto_expanded,
        "elapsed_ms": round(elapsed_ms, 3),
    }