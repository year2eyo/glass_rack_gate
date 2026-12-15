# glass_rack_gate — VLM 게이트로 유리 렉 깊이 채우기

깊이 카메라는 유리 렉의 유리판을 잘 못 잰다(값이 비거나 유리 너머 거리가 찍힌다).
이 코드는 다음 두 조건이 모두 맞을 때만 유리판 자리의 깊이를 평면 값으로 채운다.

1. **기하 후보** (`rack_candidate`): 깊이 영상에서 렉의 금속 기둥을 찾아 유리면 평면을 계산한다.
2. **VLM 게이트** (`is_glass_rack`): moondream에 "이 사진에 투명 유리판이 있는 수납장이나 렉이 있나?"를 묻는다.
   답 `true`의 확률 P(true)가 `TAU = 0.7335` 이상일 때만 통과한다.

VLM은 기하 후보가 나온 프레임에서만 부른다.

## 준비
- Python 패키지: `numpy`, `opencv-python`
- ollama 서버와 moondream 모델: `ollama pull moondream`
  - 서버 주소는 환경 변수 `OLLAMA_URL`로 정한다(기본 `http://127.0.0.1:11434`).
  - 검증에 쓴 버전: ollama 0.30.7, `moondream:latest`(ID `55fc3abd3867`), RTX 5060 Ti.
  - 다른 버전이면 점수가 조금 달라질 수 있다.

## 사용법
```bash
# VLM 게이트만 (RGB 한 장)
python glass_rack_gate.py --rgb frame.png
# -> {"score": 0.83, "passed": true, "tau": 0.7335...}

# 기하 + VLM + 깊이 채우기 (깊이 PNG는 uint16, mm 단위, RGB와 정렬)
python glass_rack_gate.py --rgb frame.png --depth depth.png --K 607.97 608.03 320.62 242.65 --out filled.png
```

```python
from glass_rack_gate import vlm_p_true, is_glass_rack, rack_candidate, gate_and_fill
r = gate_and_fill("frame.png", "depth.png", fx, fy, cx, cy)   # r["fired"], r["score"], r["passed"], r["depth"]
```

## 고정된 설정 (바꾸지 말 것)
- 질문: `Is there a cabinet or rack with transparent glass panels in this image? Answer in JSON.`
- 출력 형식: JSON `{"glass_cabinet_visible": bool}`
- 디코딩: temperature 0, seed 0
- 점수 P(true): `true` 토큰 위치의 상위 5개 logprob에서 계산한 true / (true + false)
- `TAU`: 개발용 392장에서 F1이 가장 높은 값으로 정했다. 시험 데이터로 다시 맞추지 않았다.

## 검증
원래 실험 코드와 같은 결과가 나오는지 확인했다(2026-12-15).
- 기하 후보: 시험 프레임 1,380장(실험실 661장, 다른 건물 719장) 모두 원래 코드와 결과 배열이 같다.
- 깊이 채우기: 기하 후보가 나온 243장 모두 같다.
- VLM 점수: 30장(각 세트 15장)을 기록된 점수와 비교했다. 최대 차이 0.0, 통과 여부도 모두 같다.

## 알려진 한계
- **기하 후보의 조건이 우리 촬영에 맞춰져 있다.**
  - 640×480 영상, 깊이는 미터 단위로 변환해 넘긴다.
  - 렉이 화면 가운데 ±120픽셀 안에 있어야 한다.
  - 렉 거리는 0.5–2.8 m, 렉 높이는 160픽셀 이상이어야 한다.
  - 카메라나 렉이 다르면 후보가 안 나오거나 엉뚱한 곳에 나올 수 있다.
- **VLM 게이트가 못 거르는 것:** 플라스틱 수납함 선반을 유리 렉으로 답하는 경우가 있다(우리 데이터 21장 중 21장 통과).
- **속도:** VLM 호출이 장당 약 2.3초다. 기하 후보는 장당 2–8 ms다.
- **채우는 범위:** 렉 안쪽 유리 픽셀만 평면 깊이로 바꾼다. 다른 픽셀은 원본 그대로 둔다.

## 라이선스
MIT License. `LICENSE` 파일을 볼 것.
- moondream 모델과 ollama는 이 저장소에 포함되지 않으며, 각자의 라이선스를 따른다.
