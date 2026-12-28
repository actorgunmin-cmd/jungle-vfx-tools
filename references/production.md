# 정글 합성의 실제 작업 순서

아래 번호는 편집 전 24fps, 15초의 0–359번이다. 각 링크는 프로젝트에서 선별한 구현이다. 캐시, 장면과 마스크는 별도다. 원래 경로와 모듈의 관계를 남겼으므로 파일을 열어 필요한 계산만 옮긴다. Blender 장면을 비우거나 결과를 쓰는 코드도 있어 현재 작업 파일에서 통째로 실행하지 않는다.

| 공정 | 실제 구현 | 체크 포인트 |
| --- | --- | --- |
| 키잉 | [VideoMaMa](../production/Roto/matte.py) · [매트 정리](../production/Roto/refine.py) · [CorridorKey 2](../production/AE/third/corridor.py) | 360장. 그린 스필과 밧줄의 반투명 가장자리를 따로 확인했다. |
| 보조 마스크 | [손과 소매](../production/AE/third/grip_v4/make_mask.py) · [총](../production/AE/third/weapon_v4/sam_gun.py) | SAM 3.1로 분리했다. 최종 캐시에는 손·소매·밧줄 마스크 304장, 총 마스크 233장이 있다. |
| 매치무브 | [카메라 최적화](../production/Camera/tracking/opt.py) · [총구](../production/MuzzleLock/solve.py) · [밧줄](../production/CableLock/solve.py) | 캔버스의 픽셀과 세계 좌표를 구분하고 총구 방향까지 기록한다. |
| 정글과 해적선 | [숲](../production/AE/bgq/forest.py) · [바람](../production/AE/bgq/windgn2.py) · [배](../production/Pirates/ship.py) | Blender의 메시와 Geometry Nodes를 조합했다. [해적선 위치 보정](../production/QC/mix11/placed.py)은 전경의 투과율을 유지한다. |
| 1인칭 | [세트](../production/POVset/scripts/build_pov.py) · [손](../production/POV/v3/hand.py) · [카메라와 패스](../production/AE/early/axo5/pov_compA.py) | A 72–99, B 260–287, 합계 56장. 총기와 환경을 별도 렌더해 합성한다. |
| 우파 | [포즈](../production/Leap/v5_beauty3p/scripts/act.py) · [반사와 조명](../production/Leap/v5_beauty3p/play/beauty.py) · [접촉 그림자](../production/AE/third/contact/final_contact.py) | 발 아래에는 접촉 그림자, 발끝 위에는 음영을 둔다. 밧줄에서 총으로 넘어갈 때 지지점이 바뀐다. |
| 인물 리라이팅 | [MoGe-2](../production/AE/third/normals.py) · [광량과 대비](../production/QC/finish6/shape10.py) · [합성](../production/QC/finish6/relight9.py) | 실사 304장의 카메라 공간 노멀과 상대 깊이. 피부와 옷에만 푸른 키와 약한 녹색 환경광을 반영한다. |
| 하트와 입자 | [발사 궤도](../production/AE/early/life_third5.py) · [환경 효과](../production/AE/life/life_comp.py) | 가려진 총구에서는 우파의 몸 앞에 불꽃이 새지 않게 처리한다. |
| 합성 | [3인칭](../production/AE/third/third_comp_v4.py) · [패스 순서](../production/AE/third/v4_layers/_order.json) · [고해상도 교체](../production/AE/third/v5b/hires.py) | 장면 선형 계산과 AgX 변환 후 재조립하는 패스를 구별한다. 알파가 같다면 달라진 RGB에 앞 레이어의 투과율을 곱해 합성한다. |
| 카메라 전환 | [시점과 비행](../production/QC/mix10/angle2.py) · [최종 전환](../production/QC/mix12/native.py) | 총이 빠르게 올라올 때 합성 중간 프레임을 빼고 원래 속도로 재배치했다. |
| 인코딩 | [프레임 순서](../production/QC/mix12/reorder.py) · [출력](../production/AE/third/uhd/make_out.py) · [원본 대조](../production/AE/third/uhd/check_out.py) | PyAV와 libx264, BT.709, 24fps. 4K는 서로 다른 해상도의 패스를 조립한 UHD 출력이다. |
| BTS | [1인칭](../production/BTS/finish6/refinePOV3.py) · [3인칭](../production/BTS/finish6/refineThird.py) · [궤적 재현](../production/BTS/parts/sim/scene.py) | 작업 파일을 다시 열어 녹화한 화면과 실제 패스를 썼다. 36번, 90번, 315번의 같은 구도에서 레이어를 쌓았다. |

## 컷을 잇는 기준

1. 71→72번은 총구 섬광이 왼쪽 아래에 남고 총구가 향하는 쪽에 해적선이 보이게 한다. 총을 든 손을 뒤집지 않는다.
2. 99→100번은 우파가 프레임 바깥으로 빠지는 방향과 배우 쪽 도착 위치를 함께 확인한다.
3. 259→260번은 우파가 렌즈를 가릴 때 눈과 피부색이 이어지는지 확인한다. 287→288번은 물로 떨어지는 시선과 배우가 아래를 보는 동작으로 잇는다.
4. 1인칭 시작본은 72–359번 뒤에 0–71번을 붙인다. 단축본은 72–359번만 쓴다. 역재생은 359번부터 0번까지다.
