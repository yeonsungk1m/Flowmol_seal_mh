# 규칙

저장소를 지금 구조로 유지하기 위한 규칙입니다. 코드, config, 실험을 추가할 때 지키고, 우회하지 않습니다.

## 한 문단 요약

**task-net**(생성 모델: FlowMol 또는 Megalodon)을 **loss-net**(SEAL 에너지 모델)과 함께 학습합니다. **학습 루프**인 `tasknet/flowmol/models/flowmol.py`(`FlowMol` LightningModule)가 데이터, SEAL 학습 과정, loss-net, 로깅, 평가를 맡습니다. task-net은 정해진 인터페이스로 학습 루프에 끼워지므로, task-net을 바꿔도 데이터, loss-net 입력, 학습 루프, 지표는 바뀌지 않습니다.

## 실험

- **run 하나 = 파일 하나**: `configs/experiments/<데이터셋>/<tasknet>/<실험>.yaml`. 이 파일에는 `includes:`(`data/`, `tasknet/`, `lossnet/` 조각 하나씩)와 그 run에만 해당하는 값(최소 `wandb.name`)만 둡니다.
- **공통 설정은 조각 파일에 둡니다.** 실험 파일에 넣지 않습니다. `configs/data/`(데이터, 평가, 체크포인트, wandb), `configs/tasknet/`(task-net과 그 고유 학습 설정), `configs/lossnet/`(SEAL 설정).
- **loss-net 설정은 task-net과 상관없이 같습니다.** 같은 실험의 FlowMol run과 Megalodon run은 `tasknet/` 조각만 달라야 합니다.
- **task-net마다 고유 학습 설정을 따릅니다**(epoch, batch, 옵티마이저, 스케줄). `tasknet/*.yaml`에 두고, 한 task-net의 설정을 다른 task-net에 강제하지 않습니다.
- **일회성 변경은 덮어쓰기로 합니다.** 새 파일을 만들지 않고 `--set key.path=value`나 `slurm/qm9/train.sh` 환경변수를 씁니다. 덮어쓴 값은 `outputs/<jobid>/config.yaml`에 기록됩니다. 임시 config 복사본을 만들지 않습니다(예전 `logs/derived_configs/` 방식은 없앴습니다).
- 계속 쓸 변경이면 새 실험 파일을 만들거나 조각 파일을 고칩니다.

## 결과, 로그, 스크립트

- job 결과는 `outputs/<jobid>/`에만 둡니다(합쳐진 `config.yaml`, `configs/{experiment,data,tasknet,lossnet}.yaml`, `checkpoints/{last,best}.ckpt`, `val_metrics.csv`, `data/`(생성 분자), `test_metrics.csv`).
- `logs/`에는 Slurm `.log` 파일만 둡니다(`<jobid>_<job이름>_{out,error}.log`).
- Slurm 스크립트는 `slurm/<분야>/` 아래 `.sh`로, 하는 일을 이름으로 짓습니다. 파티션 `gpu`, `--time=48:00:00`, `--mem=80GB`, `--gres=gpu:1`, 로그 `./logs/%A_%x_{out,error}.log`, 헤더는 `set -euo pipefail`, `cd "$SLURM_SUBMIT_DIR"`, `conda activate`.
- Python은 `-u`로 실행합니다. 학습과 평가는 로그인 노드가 아니라 Slurm으로 돌립니다.
- 이름은 소문자 `snake_case`로 짓고, `_final`, `_new`, `_v2` 같은 꼬리표는 붙이지 않습니다.
- 저장소 루트에 파일을 두지 않습니다. 임시 출력은 `outputs/`나 저장소 밖에 둡니다.

## Task-net 인터페이스

모든 task-net은 학습 루프의 DGL 원자 순서와 one-hot 크기(원자 종류는 `dataset.atom_map`, 전하 6종, kekulize 결합 4종)에 맞춰 아래를 제공해야 합니다.

| 메서드 | 돌려주는 것 |
|--------|-------------|
| `forward_train(g, epoch)` | `({x, a, c, e} loss, {'x': x_hat}, node_batch_idx)`. `x_hat`은 gradient 유지 |
| `predict_x(g)` | eval 모드, gradient 없이 `(x_hat, node_batch_idx)` (confidence probe용) |
| `sample_graph(n_atoms, n_timesteps)` | `x_1`, `a_1`, `c_1`, `e_1`이 든 DGL 배치 그래프 (학습 루프가 `SampledMolecule`로 바꿈) |
| `make_optimizer()`, `lr_scheduler_params`, `gradient_clip_value` | task-net 고유의 옵티마이저, 스케줄, clip |

loss-net에 넘기는 x̂은 task-net의 최종 예측입니다(self-conditioning을 거친 `x_t → x̂'_1 → x̂_1`). 기준 구현은 `tasknet/flowmol/models/megalodon_tasknet.py`입니다.

새 task-net 추가 절차:
1. `tasknet/<이름>/`에 소스를 두고, 위 표를 구현한 어댑터를 만듭니다.
2. 학습 루프에 `mol_fm.tasknet: <이름>` 분기를 추가합니다(`FlowMol.__init__`, `_forward_pass`, `_vf_predict_x`, `sample`, `configure_optimizers`). 해당 task-net의 의존성은 그 분기 안에서만 import합니다.
3. 고유 학습 설정을 담은 `configs/tasknet/<이름>.yaml`과 실험 파일을 만듭니다.
4. 확인: `python evaluation/check_tasknet_interface.py configs/experiments/qm9/<이름>/mh_const.yaml`
5. FlowMol 전용 기능(fake atom, 구조 왜곡)이 새 task-net에 영향을 주지 않아야 합니다.

## Loss-net

- architecture 키: `linear`, `graphormer`, `gvpgnn`, `megalodon`(예약만 됨, 아직 구현 안 함). 새 구조는 `lossnet/<이름>.py`에 두고 `lossnet/lossnet.py`의 `build_loss_net`에 분기를 추가합니다.
- 입력은 고정입니다: 좌표 + 정답 원자 종류·전하·결합(`input_mode=coords_plus_gt_ace`).
- 예전 키 `graph`, `denoiser`도 받습니다. 예전 체크포인트를 불러오기 위해서입니다.

## 동작

구조나 config를 바꿔도 기존 실험이 계산하거나 기록하는 값이 바뀌면 안 됩니다. 바꾸기 전후 run의 합쳐진 `config.yaml`을 비교해 확인합니다.

## 환경

`flowmol_bw`(FlowMol만)와 `seal3ds_mol`(FlowMol + Megalodon). 둘 다 계속 동작해야 하고, Megalodon 의존성은 `tasknet: megalodon`일 때만 import합니다.
