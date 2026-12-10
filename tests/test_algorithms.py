"""
핵심 자료구조 및 알고리즘 정확성·성능 자동 검증 테스트
- 실행 명령: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from src.data_loader import load_subway_network
from src.meeting_engine import (
    bfs_min_stops,
    bfs_reachable_within,
    merge_sort_candidates,
    recommend_meeting_stations,
)
from src.models import MeetingCandidate
from src.routing_engine import astar_route, compare_routing_modes, dijkstra_route


class TestSubwayAlgorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.network = load_subway_network()

    def test_dijkstra_and_astar_optimality_and_efficiency(self) -> None:
        """Dijkstra와 A*의 최적 비용이 100% 일치하고, A* 방문 노드 수가 더 적거나 같은지 검증"""
        test_pairs = [
            ("신도림", "잠실", 0.0),
            ("신도림", "잠실", 1.2),
            ("강남", "여의도", 1.0),
            ("노원", "사당", 0.8),
            ("홍대입구", "수서", 1.5),
        ]
        for start, goal, alpha in test_pairs:
            d_res = dijkstra_route(self.network, start, goal, "평일", "08:00", alpha=alpha)
            a_res = astar_route(self.network, start, goal, "평일", "08:00", alpha=alpha)

            self.assertTrue(d_res["found"], f"Dijkstra 경로 미발견: {start} -> {goal}")
            self.assertTrue(a_res["found"], f"A* 경로 미발견: {start} -> {goal}")
            self.assertAlmostEqual(
                d_res["total_cost"],
                a_res["total_cost"],
                places=2,
                msg=f"최적 비용 불일치 ({start}->{goal}, alpha={alpha})",
            )
            self.assertLessEqual(
                a_res["visited_count"],
                d_res["visited_count"],
                msg=f"A* 방문 노드 수 초과 ({start}->{goal})",
            )

    def test_comfort_mode_reduces_or_maintains_congestion(self) -> None:
        """출근 피크 시간대 혼잡 회피(alpha > 0) 적용 시 평균 혼잡도가 일반 최단 경로 이하인지 검증"""
        comp = compare_routing_modes(
            self.network, "신도림", "잠실", "평일", "08:00", alpha=1.5
        )
        shortest = comp["shortest"]
        comfort = comp["comfort"]

        self.assertTrue(shortest["found"] and comfort["found"])
        self.assertLessEqual(comfort["avg_congestion"], shortest["avg_congestion"])

    def test_same_station_boundary(self) -> None:
        """출발역과 도착역이 동일할 때 경계값 처리 검증"""
        d_res = dijkstra_route(self.network, "강남", "강남", "평일", "08:00", alpha=1.0)
        b_res = bfs_min_stops(self.network, "강남", "강남")

        self.assertTrue(d_res["found"])
        self.assertEqual(d_res["total_time"], 0.0)
        self.assertEqual(d_res["stops"], 0)
        self.assertTrue(b_res["found"])
        self.assertEqual(b_res["stops"], 0)

    def test_bfs_min_stops(self) -> None:
        """BFS 최소 정거장 탐색 정확성 검증"""
        adj_res = bfs_min_stops(self.network, "강남", "역삼")
        self.assertTrue(adj_res["found"])
        self.assertEqual(adj_res["stops"], 1)
        self.assertEqual(adj_res["transfers"], 0)

        reachable = bfs_reachable_within(self.network, "강남", max_stops=2)
        self.assertIn("강남", reachable)
        self.assertIn("역삼", reachable)
        self.assertIn("선릉", reachable)

    def test_merge_sort_multikey_and_stability(self) -> None:
        """병합 정렬의 다중 기준(최대시간->평균시간->평균혼잡도) 및 안정 정렬(Stability) 검증"""
        c1: MeetingCandidate = {
            "station_name": "동점역A",
            "node_id": "2호선_동점역A",
            "line": "2호선",
            "max_time": 25.0,
            "avg_time": 20.0,
            "avg_congestion": 80.0,
            "per_person": {},
        }
        c2: MeetingCandidate = {
            "station_name": "느린역",
            "node_id": "2호선_느린역",
            "line": "2호선",
            "max_time": 35.0,
            "avg_time": 18.0,
            "avg_congestion": 50.0,
            "per_person": {},
        }
        c3: MeetingCandidate = {
            "station_name": "동점역B",
            "node_id": "3호선_동점역B",
            "line": "3호선",
            "max_time": 25.0,
            "avg_time": 20.0,
            "avg_congestion": 80.0,
            "per_person": {},
        }
        c4: MeetingCandidate = {
            "station_name": "쾌적역",
            "node_id": "5호선_쾌적역",
            "line": "5호선",
            "max_time": 25.0,
            "avg_time": 20.0,
            "avg_congestion": 45.0,
            "per_person": {},
        }

        sorted_list = merge_sort_candidates([c1, c2, c3, c4])
        names = [item["station_name"] for item in sorted_list]
        # 1위: 쾌적역(혼잡도 45), 2위: 동점역A(원래 앞순서 유지), 3위: 동점역B, 4위: 느린역(max_time 35)
        self.assertEqual(names, ["쾌적역", "동점역A", "동점역B", "느린역"])

    def test_recommend_meeting_stations_end_to_end(self) -> None:
        """다인원 약속 중간역 추천 전체 파이프라인 검증"""
        rec = recommend_meeting_stations(
            self.network,
            start_names=["홍대입구", "잠실", "사당"],
            day_type="평일",
            time_slot="18:30",
            max_stops=15,
            alpha=0.5,
            top_k=5,
        )
        self.assertEqual(len(rec["recommendations"]), 5)
        top1 = rec["recommendations"][0]
        self.assertEqual(len(top1["per_person"]), 3)
        # 정렬 단조 증가 확인
        max_times = [item["max_time"] for item in rec["recommendations"]]
        self.assertEqual(max_times, sorted(max_times))


if __name__ == "__main__":
    unittest.main(verbosity=2)