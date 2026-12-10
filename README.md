# 🚇 탐욕(Greedy) 전략이 적용된 수도권 지하철 혼잡도 회피 쾌적 경로 & 약속 중간역 추천 서비스

2026년 알고리즘 과정 기말 프로젝트 프로토타입입니다.  
서울교통공사 1~8호선 시간대별 혼잡도 및 역간·환승 소요시간 데이터를 기반으로 **(1) 혼잡도 회피 쾌적 경로 탐색 및 Dijkstra vs A\* 탐색 효율 비교**, **(2) BFS 최소 정거장 탐색 및 병합 정렬 기반 다인원 약속 중간역 추천** 기능을 제공합니다.

- **배포 URL (Streamlit Community Cloud):** https://algorithmproject.streamlit.app/
- **실행 환경:** Python 3.10+, VS Code, Streamlit

---

## 1. 적용 알고리즘 전략 · 자료구조 · 알고리즘

| 구분 | 내용 | 구현 파일 및 위치 |
| :--- | :--- | :--- |
| **메인 전략** | 탐욕(Greedy) 전략 + 휴리스틱 기반 탐색 | `src/routing_engine.py` |
| **보조 전략** | 분할 정복(Divide & Conquer) 전략 | `src/meeting_engine.py` |
| **자료구조 (4종)** | 가중치 그래프(인접 리스트), 우선순위 큐(최소 힙, `heapq`), 큐(`collections.deque`), 해시 테이블(`dict`) | `src/data_loader.py`, `src/routing_engine.py`, `src/meeting_engine.py` |
| **알고리즘 (4종)** | 다익스트라(Dijkstra), A\* 탐색(A-Star), 너비 우선 탐색(BFS), 병합 정렬(Merge Sort) | `src/routing_engine.py`, `src/meeting_engine.py` |

> 모든 자료구조 및 알고리즘 핵심 구현부 상단에 `# 최단경로탐색(탐욕 전략): 다익스트라 알고리즘` 형식의 주석이 명시되어 있습니다.

---

## 2. 사용 데이터 및 출처 (`data/raw/`)

아래 공공데이터 CSV 4종을 `data/raw/` 폴더에 배치하면 실제 공공데이터 모드로 자동 동작합니다. (CSV 미배치 시 `data/sample_builder.py`의 서울 1~8호선 핵심 노선 샘플 데이터로 자동 실행)

1. `seoul_congestion.csv` — 서울교통공사_지하철혼잡도정보 (공공데이터포털)
        https://www.data.go.kr/data/15071311/fileData.do
2. `seoul_edges.csv` — 국가철도공단_서울교통공사 역간거리 (공공데이터포털)
        https://www.data.go.kr/data/15081860/fileData.do
3. `seoul_transfers.csv` — 서울교통공사_환승역거리 소요시간 정보 (공공데이터포털)
        https://www.data.go.kr/data/15044419/fileData.do
4. `seoul_coords.csv` — 서울교통공사_1_8호선 역사 좌표(위경도) 정보 (공공데이터포털)
        https://www.data.go.kr/data/15099316/fileData.do

---

## 3. 설치 및 실행 방법

```bash
# 1. 저장소 클론
git clone https://github.com/ehqhty/algorithm_project.git
cd cd algorithm_project

# 2. 가상환경 생성 및 활성화 (권장)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. 필수 라이브러리 설치
pip install -r requirements.txt

# 4. 핵심 알고리즘 자동 검증 테스트 실행
python -m unittest discover -s tests -v

# 5. Streamlit 웹 프로토타입 실행
streamlit run app.py
```