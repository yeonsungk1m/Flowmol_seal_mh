# 저장소 구성

## 폴더 구성

```
Flowmol_seal_mh/
├── train.py            # 모든 학습의 진입점 (task-net + 선택적으로 loss-net)
├── configs/            # 실행 config (YAML). `includes:`로 조각을 합쳐 씀
│   ├── data/qm9.yaml   #   데이터, epoch별 평가, 체크포인트, wandb (공통)
│   ├── tasknet/        #   flowmol.yaml, mega_large.yaml, mega_quick.yaml (+ megalodon_base.yaml)
│   ├── lossnet/        #   none, seal_single, seal_multi, mh_const, mh_conf, multi_lossnet
│   ├── experiments/qm9/<tasknet>/<실험>.yaml   # run 하나당 파일 하나 = data + tasknet + lossnet
│   ├── data_processing/geom.yaml  # GEOM 전처리 설정 (slurm/data/prepare_geom.sh)
│   └── qm9_ctmc.yaml   #   예전 FlowMol 단일 config (계속 사용 가능)
├── tasknet/            # 생성 모델 (task-net)
│   ├── flowmol/        #   SEAL 학습 루프(models/flowmol.py) + FlowMol3. models/megalodon_tasknet.py가 Megalodon을 연결
│   └── megalodon/      #   Megalodon 소스 (megalodon_tasknet.py를 통해 사용)
├── lossnet/            # SEAL loss-net과 그 loss (lossnet.<모듈> 로 import)
│   ├── lossnet.py      #   build_loss_net: 구조와 trunk를 고름
│   ├── linear.py       #   architecture=linear
│   ├── graphormer.py   #   architecture=graphormer
│   ├── gvpgnn.py       #   architecture=gvpgnn (+ multihead용 independent / branched trunk)
│   ├── features.py     #   topology 선택, padding, fake atom mask
│   ├── loss.py         #   scalar / multihead regression·margin loss
│   ├── head_confidence.py  # head별 confidence와 그로부터 만드는 가중치 (EMA / Hedge)
│   ├── margin/         #   학습 target: RMSE, MMFF 초과분, 기하 항, delta 합치기
│   └── negative/       #   negative 구조 생성 (interpolation, noise, top-k, Langevin)
├── evaluation/         # 생성과 지표 계산
│   ├── test.py         #   체크포인트에서 분자 N개를 생성하고 채점
│   ├── check_tasknet_interface.py  # task-net이 학습 루프 인터페이스를 지키는지 CPU에서 확인
│   ├── build_energy_dist.py  # 학습 데이터 MMFF 에너지 분포 (energy_js_div용)
│   ├── fm3_evals/      #   FlowMol3 논문 평가 스크립트
│   └── posthoc/        #   test-time GBI, loss-net 분석
├── utils/              # 데이터 준비 (process_qm9.py, process_geom.py; 실행은 slurm/data/)
├── slurm/              # Slurm 스크립트
│   ├── data/           #   데이터 다운로드와 전처리: download, prepare_qm9, prepare_geom
│   ├── qm9/            #   QM9 파이프라인: train, evaluate, submit_all, recipes
│   └── posthoc/        #   GBI / loss-net 분석 job
├── setup/              # 환경: build_env_pro6000.sh (flowmol_bw), build_env_seal3ds_mol.sh (seal3ds_mol)
├── etc/                # 이미지, notebook 예제, 예전 가이드
├── docs/               # 이 문서
├── data/               # 전처리된 데이터 (git 제외)
├── logs/               # Slurm 로그 (git 제외)
└── outputs/            # job마다 폴더 하나 (git 제외)
```

패키지를 자기 이름으로 import하기 때문에(`import flowmol`) `tasknet/`이 `PYTHONPATH`에 있어야 합니다.
Slurm 스크립트는 `PYTHONPATH="$PWD:$PWD/tasknet"`을 설정하고, Megalodon 어댑터는 `tasknet/megalodon/src`를 스스로 추가합니다. 저장소 루트에서 직접 실행할 때는 다음처럼 합니다.

```bash
export PYTHONPATH="$PWD:$PWD/tasknet"
python train.py --config configs/experiments/qm9/flowmol/mh_const.yaml --set training.trainer_args.max_epochs=5
```

## 환경

| 환경 | 만드는 스크립트 | 돌릴 수 있는 것 |
|------|-----------------|------------------|
| `flowmol_bw` | `setup/build_env_pro6000.sh` | FlowMol 실험 |
| `seal3ds_mol` | `setup/build_env_seal3ds_mol.sh` | FlowMol과 Megalodon (`torch_geometric`, `omegaconf` 추가) |

`slurm/qm9/train.sh`는 `experiments/qm9/mega*` config이면 `seal3ds_mol`, 아니면 `flowmol_bw`를 씁니다. `ENV_NAME=...`으로 직접 정할 수도 있습니다.

## 새 파일을 둘 위치

| 무엇 | 위치 | 비고 |
|------|------|------|
| 새 task-net | `tasknet/<이름>/` + `tasknet/flowmol/models/megalodon_tasknet.py` 같은 어댑터 | 어댑터가 `forward_train`, `predict_x`, `sample_graph`를 구현 |
| 새 loss-net 구조 | `lossnet/<이름>.py` + `lossnet/lossnet.py`의 `build_loss_net`에 분기 추가 | `seal_config.architecture`에 쓸 짧은 키를 정함 |
| 새 학습 target / loss | `lossnet/margin/` 또는 `lossnet/loss.py` | |
| 새 지표나 평가 스크립트 | `evaluation/` | |
| 새 실험 | `configs/experiments/<데이터셋>/<tasknet>/<이름>.yaml` | data, tasknet, lossnet 파일을 `includes:`로 불러오고 필요한 값만 덮어씀 |
| 새 config 조각 | `configs/{data,tasknet,lossnet}/<이름>.yaml` | |
| 새 Slurm 스크립트 | `slurm/<분야>/<하는_일>.sh` | `.sh`, 헤더는 기존 스크립트에서 가져옴 |
| 데이터 준비 | `utils/` | |

이름은 소문자 `snake_case`로, 하는 일이 드러나게 짓습니다. `_final`, `_new`, `_v2` 같은 꼬리표는 붙이지 않고, 실행 구분은 job ID와 config로 합니다.

## 결과와 로그

Slurm job은 job ID 이름의 폴더에 결과를 씁니다.

```
outputs/<jobid>/
├── config.yaml              # 합쳐진 config (includes + 덮어쓰기). 첫 줄: tasknet, 실험 파일, 덮어쓴 값
├── configs/                 # 이 run을 만든 조각, 종류마다 파일 하나:
│   ├── experiment.yaml      #   실험 파일 원본
│   ├── data.yaml            #   불러온 조각 (조각 안의 includes는 합친 상태)
│   ├── tasknet.yaml
│   └── lossnet.yaml
├── checkpoints/
│   ├── last.ckpt            # 마지막 epoch
│   └── best.ckpt            # checkpointing.monitor / mode 기준 best epoch
├── val_metrics.csv          # validation마다 한 줄. is_best: 그때 best를 갱신했는지
├── conf_probe.csv           # Hedge / EMA run만: head 가중치 probe마다 한 줄
├── plots/hedge.png          #   epoch마다 갱신: probe 정확도 c_k, task-net·loss-net head 가중치
├── data/                    # 생성 분자 (최종 평가)
│   ├── best_5k.sdf          #   best.ckpt로 생성한 분자 5000개
│   ├── best_5k_metrics.{txt,pkl}
│   ├── best_5k_xtb_{opt,init}.sdf   #   xTB-optimized / matching initial molecules
│   └── best_5k_xtb_relax.{txt,pkl}
└── test_metrics.csv         # 최종 지표 한 줄
```

Slurm 밖에서 실행하면(`SLURM_JOB_ID`가 없으면) 폴더 이름은 `outputs/<run 이름>_<wandb id>/`입니다.

| 경로 | 내용 |
|------|------|
| `logs/<jobid>_<job 이름>_out.log` / `_error.log` | job의 stdout / stderr |
| `outputs/wandb/` | wandb 로컬 파일. run은 `SEAL-multi_head/flowmol`에 동기화됨 |

## Git

`.gitignore`는 `data/`, `logs/`, `outputs/` 안의 내용을 제외합니다. `configs/`, `slurm/`, `docs/`는 추적되므로 실험에 쓴 config와 스크립트를 함께 커밋할 수 있습니다.
