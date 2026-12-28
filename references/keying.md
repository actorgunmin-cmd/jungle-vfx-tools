# ComfyUI 키잉

## 준비

ComfyUI와 [ComfyUI-CorridorKey2](https://github.com/hashu786/ComfyUI-CorridorKey2), LoadImagesFromFolderKJ를 제공하는 KJNodes 및 모델 파일이 필요하다. 원래 작업은 ComfyUI 0.50.0과 CorridorKey2 노드 팩 1fc235e를 사용했다. 설치 환경에서 그래프를 열고 누락된 노드가 있는지 점검한다.

1. 고정 프레임레이트 촬영본을 ComfyUI의 input 폴더에 둔다. 같은 크기의 흑백 마스크를 별도 폴더에 0000.png부터 빈 번호 없이 정렬한다. 흰색이 피사체다. 제작 당시에는 VideoMaMa 매트를 보정해 힌트로 썼다.
2. `python scripts/prepare_key.py plate.mp4 path/to/hints out/graphs --fps 24`를 실행한다. 첫 번째 인자는 input 폴더 안의 파일 이름이다. 두 번째는 실제로 존재하는 힌트 폴더다. 결과는 새 폴더에만 생성된다.
3. `out/graphs/000000.json`을 ComfyUI로 드래그한다. 첫 프레임에서 인물과 힌트 위치를 확인한다. 서버가 다른 컴퓨터에 있으면 입력과 힌트도 서버에서 접근할 수 있게 하고 경로를 변경한다.
4. 16비트 RGBA와 미리보기를 비교한 다음 나머지 구간을 처리한다. 각 폴더의 첫 저장 이미지는 blocks.json의 first에 대응한다. 기본 출력 이름의 일련번호와 촬영 번호가 다를 수 있다.

[UI 그래프](../workflows/CorridorKey2_Rope_workflow.json) · [API 그래프](../workflows/CorridorKey2_Rope_api.json)

## 360프레임 사례

| 저장 범위 | 읽기 시작 | 읽는 장수 | 앞에서 제외 | 저장 장수 |
| --- | ---: | ---: | ---: | ---: |
| 0–31 | 0 | 36 | 0 | 32 |
| 32–63 | 28 | 40 | 4 | 32 |
| 352–359 | 348 | 12 | 4 | 8 |

구간 양쪽에 최대 네 장을 더 읽어 모델에 시간 문맥을 제공한다. 마지막 저장 장수의 합이 원본 장수와 같아야 한다. 이 그래프는 sRGB, hint quality 0.86, despill 0.72, window 8/4를 사용한다. 장면마다 머리카락과 모션 블러를 확인하고 조절한다.

[본편 키잉 코드](../production/AE/third/corridor.py)는 ComfyUI에 설치된 CorridorKey 2.0의 key_tensors 함수를 호출해 360장을 처리했다. UI 그래프는 같은 엔진을 재현한 구성으로 마지막 8장을 시험했다. 실제 합성 전에는 촬영 장비 제외 마스크와 알파 정리가 추가됐다. UI 입력용 8비트 힌트와 본편의 16비트 힌트에는 양자화 차이가 있다. 생성 도구는 파일명을 검사하며 영상과 마스크의 픽셀 대응은 사용자가 확인한다.
