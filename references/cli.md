# 실행 가이드

저장소 루트에서 `python -m pip install -r requirements.txt`로 실습용 라이브러리를 설치한다. 기존 제작 코드의 Blender, ComfyUI 및 PyTorch 환경은 별도다.

## 내 패스 사용하기

같은 크기와 색공간의 8비트 또는 16비트 PNG를 준비한다. 아래 형식으로 layers.json을 만들고 파일 위치를 기준으로 폴더를 배치한다. 배열의 첫 항목이 배경이고 마지막이 화면 맨 앞이다.

```json
{
  "layers": [
    {"path": "background/{frame:04d}.png", "mode": "straight"},
    {"path": "shadow/{frame:04d}.png", "mode": "premultiplied", "show": false},
    {"path": "actor/{frame:04d}.png", "mode": "straight"},
    {"path": "fx/{frame:04d}.png", "mode": "add"}
  ]
}
```

straight는 RGB에 알파를 한 번 곱한다. premultiplied는 저장된 RGB를 그대로 더한다. add와 subtract는 RGB 패스의 덧셈과 뺄셈이다. show를 false로 설정하면 합성은 진행하고 다음 레이어와 묶어서 공개한다. 마지막 레이어는 보여야 한다. 이 예제는 디스플레이용 RGB를 입력으로 받아 무음 H.264로 쓴다. EXR과 장면 선형 값은 작업 중인 컬러 관리 환경에서 먼저 변환한다.

## 명령

```bash
python scripts/demo.py demo-output
python scripts/jungle.py render demo-output/layers.json out/first.mp4 --stop 48 --edit rotate --first-pov 12
python scripts/jungle.py slides demo-output/layers.json out/process.mp4 --frame 24 --wipe 6 --hold 12
python scripts/jungle.py check out/first.mp4 --frames 48 --fps 24
```

stop은 포함하지 않는다. edit에 original, rotate, pov, reverse를 쓸 수 있다. rotate는 first-pov를 시작점으로 앞 구간을 뒤로 보낸다. pov는 앞 구간을 생략한다. reverse는 전체 프레임 순서를 뒤집는다. 예제의 12번은 순서 변경을 시험하는 임의의 프레임이다. 실제 15초 프로젝트는 stop 360, first-pov 72를 사용했다.

슬라이드 길이는 보이는 패스 수 × hold + 전환 수 × wipe다. check는 프레임 수, 해상도 변화, 프레임 시간과 디코딩 오류를 검사한다. 내용과 화질은 별도로 비교한다. 동일 경로의 파일이 있으면 새 이름을 선택한다.
