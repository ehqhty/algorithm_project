"""
핵심 자료구조 및 알고리즘 정확성·성능 자동 검증 테스트
- 실행 명령: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import pandas as pd

from src.config import MAX_SUBWAY_SPEED_KM_PER_MIN
from src.data_loader import (
    _raise_if_corrupted,
    load_subway_network,
    normalize_line_name,
)
from src.meeting_engine import (
    bfs_min_stops,
    bfs_reachable_within,
    merge_sort_candidates,
    recommend_meeting_stations,
)
from src.models import MeetingCandidate
from src.routing_engine import (
    astar_route,
    compare_routing_modes,
    dijkstra_route,
    haversine_km,
)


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

    def test_line2_and_branch_topology_and_distances(self) -> None:
        """2호선 본선/지선 거리, 지선 분절, 5호선 분기, 6호선 응암순환 토폴로지 검증"""
        if self.network.data_source_mode != "public_csv":
            self.skipTest("공공데이터 CSV 모드에서만 실제 역간거리·지선 분절 검증")

        g = self.network.graph
        # 2호선 본선 (이전역->현재역 기준 거리)
        self.assertAlmostEqual(g["2호선_합정"]["2호선_당산"]["distance_km"], 2.0, places=2)
        self.assertAlmostEqual(g["2호선_당산"]["2호선_영등포구청"]["distance_km"], 1.1, places=2)
        self.assertAlmostEqual(g["2호선_시청"]["2호선_을지로입구"]["distance_km"], 0.7, places=2)
        self.assertAlmostEqual(g["2호선_시청"]["2호선_충정로"]["distance_km"], 1.1, places=2)

        # 2호선 지선 분절 및 거리 (현재역->다음역 기준)
        self.assertNotIn("2호선_성수", g["2호선_을지로입구"])
        self.assertNotIn("2호선_신도림", g["2호선_신설동"])
        self.assertAlmostEqual(g["2호선_성수"]["2호선_용답"]["distance_km"], 1.2, places=2)
        self.assertAlmostEqual(g["2호선_용두"]["2호선_신설동"]["distance_km"], 1.2, places=2)
        self.assertAlmostEqual(g["2호선_신정네거리"]["2호선_까치산"]["distance_km"], 1.4, places=2)

        # 5호선 분기 (강동에서 하남선/마천선 분기, 하남검단산↔방화 오연결 방지)
        self.assertNotIn("5호선_방화", g["5호선_하남검단산"])
        self.assertIn("5호선_길동", g["5호선_강동"])
        self.assertIn("5호선_둔촌동", g["5호선_강동"])

        # 6호선 응암순환 보정 (구산↔새절 제거, 구산↔응암↔새절 연결)
        self.assertNotIn("6호선_새절", g["6호선_구산"])
        self.assertIn("6호선_구산", g["6호선_응암"])
        self.assertIn("6호선_새절", g["6호선_응암"])

    def test_astar_admissibility_all_edges(self) -> None:
        """전체 간선에서 직선거리 휴리스틱이 실제 소요시간 이하(Admissible)인지 검증"""
        g = self.network.graph
        meta = self.network.station_meta
        for u, nbrs in g.items():
            for v, edge in nbrs.items():
                if u >= v:
                    continue
                dist_km = haversine_km(
                    meta[u]["lat"], meta[u]["lng"],
                    meta[v]["lat"], meta[v]["lng"],
                )
                h_min = dist_km / MAX_SUBWAY_SPEED_KM_PER_MIN
                self.assertLessEqual(
                    h_min,
                    edge["time"],
                    msg=f"A* 휴리스틱 허용성 위반: {u} <-> {v} (h={h_min:.3f} > time={edge['time']})",
                )

    def test_invalid_station_and_corrupted_csv_handling(self) -> None:
        """미존재 역 조회 경계값, 손상 CSV 감지 및 호선 정규화 검증"""
        d_bad = dijkstra_route(self.network, "없는역A", "강남", "평일", "08:00")
        a_bad = astar_route(self.network, "강남", "없는역B", "평일", "08:00")
        b_bad = bfs_min_stops(self.network, "없는역A", "강남")
        m_bad = recommend_meeting_stations(
            self.network, ["없는역A", "강남"], "평일", "08:00"
        )
        self.assertFalse(d_bad["found"])
        self.assertFalse(a_bad["found"])
        self.assertFalse(b_bad["found"])
        self.assertEqual(m_bad["recommendations"], [])

        ok_df = pd.DataFrame({"호선": ["2호선"], "역명": ["강남"]})
        _raise_if_corrupted(ok_df, "ok.csv")

        bad_df = pd.DataFrame({"호선": ["2호선"], "역명": ["강\ufffd"]})
        with self.assertRaises(ValueError):
            _raise_if_corrupted(bad_df, "bad.csv")

        self.assertEqual(normalize_line_name("02호선"), "2호선")
        self.assertEqual(normalize_line_name(2), "2호선")
        self.assertEqual(normalize_line_name("인천1호선"), "인천1호선")
        self.assertEqual(normalize_line_name("10호선"), "10호선")

    def test_meeting_station_no_destination_transfer_penalty(self) -> None:
        """약속 중간역(환승역) 집계 시 각 참여자별 최단 플랫폼을 선택해 불필요한 환승 페널티가 없는지 검증"""
        rec = recommend_meeting_stations(
            self.network,
            start_names=["강남", "서울역"],
            day_type="평일",
            time_slot="14:00",
            max_stops=20,
            alpha=0.0,
            top_k=len(self.network.name_to_nodes),
        )
        sadang = next(
            (item for item in rec["recommendations"] if item["station_name"] == "사당"),
            None,
        )
        self.assertIsNotNone(sadang)
        assert sadang is not None
        self.assertIn("2호선", sadang["line"])
        self.assertIn("4호선", sadang["line"])
        for info in sadang["per_person"].values():
            self.assertEqual(info["transfers"], 0)

    def test_bfs_zero_one_transfer_handling(self) -> None:
        """0-1 BFS 기반 최소 정거장 탐색 및 반경 필터링의 환승(0단계) 처리 검증"""
        res = bfs_min_stops(self.network, "강남", "고속터미널")
        self.assertTrue(res["found"])
        self.assertEqual(res["stops"], 2)
        self.assertEqual(res["transfers"], 1)

        reachable = bfs_reachable_within(self.network, "교대", max_stops=1)
        self.assertIn("강남", reachable)
        self.assertIn("고속터미널", reachable)


if __name__ == "__main__":
    unittest.main(verbosity=2)