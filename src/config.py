"""
프로젝트 전역 상수 및 설정 정의
- 실행 환경: Python 3.10+
"""

from __future__ import annotations

# 지원하는 요일 구분
DAY_TYPES: list[str] = ["평일", "토요일", "일요일"]

# 서울교통공사 혼잡도 데이터 기준 30분 단위 시간대 (05:30 ~ 00:30)
TIME_SLOTS: list[str] = [
    "05:30", "06:00", "06:30", "07:00", "07:30", "08:00", "08:30", "09:00",
    "09:30", "10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00",
    "13:30", "14:00", "14:30", "15:00", "15:30", "16:00", "16:30", "17:00",
    "17:30", "18:00", "18:30", "19:00", "19:30", "20:00", "20:30", "21:00",
    "21:30", "22:00", "22:30", "23:00", "23:30", "00:00", "00:30",
]

# 서울교통공사 1~8호선 공식 브랜드 컬러 (지도·차트 시각화용)
LINE_COLORS: dict[str, str] = {
    "1호선": "#0052A4",
    "2호선": "#00A84D",
    "3호선": "#EF7C1C",
    "4호선": "#00A4E3",
    "5호선": "#996CAC",
    "6호선": "#CD7C2F",
    "7호선": "#747F00",
    "8호선": "#E6186C",
}

# 지원 대상 호선 (서울교통공사 운영 1~8호선)
SUPPORTED_LINES: set[str] = set(LINE_COLORS.keys())

# 알고리즘 및 전처리 기본 파라미터
DEFAULT_CONGESTION: float = 30.0          # 결측 시 보간 기본 혼잡도 (%)
DEFAULT_SEGMENT_TIME_MIN: float = 2.0     # 역간 소요시간 결측 시 기본값 (분)
DEFAULT_TRANSFER_TIME_MIN: float = 3.5    # 환승 소요시간 결측 시 기본값 (분)
MIN_EDGE_TIME_MIN: float = 0.5            # 모든 간선 양수 가중치 보장을 위한 하한값 (분)
TRANSFER_CONGESTION_FACTOR: float = 0.5   # 환승 간선 이동 시 혼잡도 페널티 반영 비율

# A* 휴리스틱용 지하철 최고 표정속도 (60 km/h = 1.0 km/min)
# 실제 지하철 평균 표정속도(약 32~35 km/h)보다 크므로 h(n) <= h*(n) (Admissible) 보장
MAX_SUBWAY_SPEED_KM_PER_MIN: float = 1.0

# 기본 공공데이터 CSV 파일 경로명
RAW_DATA_FILENAMES: dict[str, str] = {
    "congestion": "seoul_congestion.csv",
    "edges": "seoul_edges.csv",
    "transfers": "seoul_transfers.csv",
    "coords": "seoul_coords.csv",
}

# 시연 및 발표용 추천 프리셋 (출퇴근 혼잡 시간대 우회 효과가 뚜렷한 구간)
DEMO_ROUTE_PRESETS: list[dict[str, object]] = [
    {
        "label": "출근길 도심 우회 (잠실 → 종로3가)",
        "start": "잠실",
        "goal": "종로3가",
        "day_type": "평일",
        "time_slot": "08:00",
        "alpha": 1.2,
    },
    {
        "label": "퇴근길 2호선 회피 (잠실 → 홍대입구)",
        "start": "잠실",
        "goal": "홍대입구",
        "day_type": "평일",
        "time_slot": "18:30",
        "alpha": 1.2,
    },
    {
        "label": "출근길 남북 쾌적 직통 (노원 → 사당)",
        "start": "노원",
        "goal": "사당",
        "day_type": "평일",
        "time_slot": "08:00",
        "alpha": 1.2,
    },
]