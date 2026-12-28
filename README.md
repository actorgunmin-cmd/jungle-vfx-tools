# Jungle VFX Tools

그린스크린에서 밧줄을 탄 배우를 정글과 해적선 사이에 합성한 15초 작업의 제작 도구입니다. 3인칭 실사와 1인칭 3D를 섞을 때 총구와 표적을 맞추는 방법, 우파의 발과 그림자를 고정하는 방법, 같은 장면 위에 레이어를 쌓는 BTS 편집을 담았습니다.

[**ComfyUI 워크플로**](workflows/CorridorKey2_Rope_workflow.json) · [**한국어 제작 노트**](references/production.md) · [**AI 에이전트 스킬**](SKILL.md) · [**실행 가이드**](references/cli.md)

## ComfyUI에서 시작

[키잉 가이드](references/keying.md)를 따라 영상과 흑백 마스크를 준비하세요. 워크플로 JSON은 ComfyUI로 끌어다 놓고, API JSON은 자동화에서 사용합니다. 그래프의 기본 범위는 원래 테스트한 352~359번입니다. 아래 명령은 내 영상에 맞춘 구간별 그래프를 만듭니다.

```bash
python scripts/prepare_key.py plate.mp4 path/to/hint_alpha8 out/graphs --fps 24
```

## 원본 없이 실습

Python 3.11 이상을 권장합니다. 별도 가상환경에서 다음 명령을 실행하세요.

```bash
python -m pip install -r requirements.txt
python scripts/demo.py demo-output
python scripts/jungle.py check demo-output/demo.mp4 --frames 48
python -m unittest discover -s tests -v
```

실습은 반투명 가장자리, 접촉 그림자, 반사광을 계산하고 16비트 PNG와 2초 영상, 2.75초 브레이크다운을 만듭니다. 실제 정글 영상은 포함하지 않습니다.

## 어디부터 볼까요

| 경로 | 용도 |
| --- | --- |
| [workflows](workflows) | CorridorKey 2.0 UI 및 API 그래프 |
| [scripts](scripts) | 입력 준비, 레이어 합성, 시점 편집, 슬라이드, 프레임 검사 |
| [production](production) | 이 프로젝트의 실제 작업 코드와 단계별 보조 도구를 선별한 사본 |
| [references](references) | 촬영 소스, 패스 규격, 시점 전환, 주요 스크립트 안내 |

AI 에이전트에서 쓰려면 `SKILL.md`와 하위 폴더를 함께 유지하세요. Codex는 저장소 폴더를 사용자 스킬 경로의 `jungle-vfx-tools`로 복사해서 사용할 수 있습니다.

> $jungle-vfx-tools 로 24fps 촬영본과 마스크의 대응을 확인하고, 첫 구간용 ComfyUI 워크플로를 준비해 줘. 총구와 캐릭터가 같이 보이는 프레임으로 합성 순서도 검토해 줘.

## 포함 범위

실행 예제는 Blender·GPU 없이 작동합니다. 원 프로젝트 코드는 각각의 장면, 캐시, 모델, 사용자 노드 및 경로 설정에 의존합니다. 전체 프로젝트를 한 번에 재생성하는 빌드는 포함하지 않았습니다. 원본 영상, 배포용 영상, 텍스처, Blender 프로젝트, 모델 가중치 및 녹화 파일도 제외했습니다.

촬영 원본은 Blender Foundation의 [Tears of Steel](https://mango.blender.org/production/4-tb-original-4k-footage-available-as-cc-by/) 중 Rope Action 07_3f, © 2012 Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)입니다. 영상 작업에서는 키잉, 조명 변경, 3D 합성, 재편집을 거쳤습니다.
