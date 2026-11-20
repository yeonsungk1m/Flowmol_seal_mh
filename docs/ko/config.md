# 설정 (config)

## 실행 설정이 정해지는 방식

run 하나 = `configs/experiments/<데이터셋>/<tasknet>/` 아래의 실험 파일 하나입니다. 공통 조각을 `includes:`로 불러오고, 그 실험에만 해당하는 값을 덧붙입니다.

```yaml
# configs/experiments/qm9/mega_large/mh_const.yaml
includes: [data/qm9, tasknet/mega_large, lossnet/mh_const]
wandb:
  name: qm9_mega_large_mh_const
```

| 조각 | 내용 |
|------|------|
| `configs/data/qm9.yaml` | 데이터, epoch별 평가, 체크포인트, wandb. 모든 task-net 공통 |
| `configs/tasknet/<이름>.yaml` | task-net과 그 task-net **고유의** 학습 설정 (epoch, batch, 옵티마이저) |
| `configs/lossnet/<이름>.yaml` | SEAL loss-net 설정. 모든 task-net 공통 |

`includes`는 순서대로 합칩니다(dict는 합치고, 리스트는 통째로 교체). 불러오는 파일 자신의 값이 가장 우선입니다. 불러온 파일이 또 다른 파일을 불러올 수도 있습니다(`mega_large.yaml` → `megalodon_base.yaml`).

합쳐진 설정 위에 실행할 때 값을 덮어쓸 수 있습니다. 뒤에 오는 것이 우선입니다.

1. **`train.py`의 `--set key.path=value`** (모든 키 가능, 값은 YAML로 읽음):
   `--set mol_fm.seal_config.conf_hedge_eta=30 training.trainer_args.max_epochs=50`
2. **`slurm/qm9/train.sh`가 읽는 환경변수** (`EPOCHS`, `HEDGE_ETA`, `EW` …, 또는 `SET="key=value key=value"`): `--set`으로 바뀌어 들어갑니다. 지정하지 않으면 config 값을 그대로 씁니다.
3. 예전 **CLI 플래그**(`--lr`, `--seal_energy_weight` 등, `tasknet/flowmol/model_utils/sweep_config.py`)도 `train.py` 인자로 그대로 쓸 수 있습니다.

```bash
sbatch slurm/qm9/train.sh flowmol/mh_conf --set mol_fm.seal_config.conf_hedge_eta=30
HEDGE_ETA=30 EPOCHS=50 bash slurm/qm9/submit_all.sh flowmol mh_conf
```

합쳐진 최종 설정은 `outputs/<jobid>/config.yaml`에 저장되고, 첫 줄에 task-net, 실험 파일, 덮어쓴 값이 기록됩니다. 예전 단일 FlowMol config `configs/qm9_ctmc.yaml`도 `train.py --config`로 계속 쓸 수 있습니다.

## config 섹션

아래 표의 "YAML만"은 전용 플래그가 없다는 뜻이고, `--set key.path=value`는 모든 키에 쓸 수 있습니다.

| 섹션 | 역할 |
|------|------|
| `training` | 결과 폴더, batch 크기, epoch 수, GPU 수, 검증·샘플링 주기 |
| `wandb` | 프로젝트, entity, run 이름, 모드 |
| `lr_scheduler` | task-net 옵티마이저 스케줄 |
| `dataset` | 전처리 데이터 폴더, 원자 종류, 데이터셋 이름 |
| `checkpointing` | 남길 체크포인트. `monitor` + `mode`로 최종 평가에 쓸 best를 고름 (`BEST_METRIC`, `BEST_MODE`). 예: `val_total_loss`/min, `pb_valid`/max |
| `mol_fm` | task-net 학습(flow matching loss, prior, 증강)과 `seal_config`(loss-net) |
| `vector_field` | task-net 네트워크 크기와 샘플링 옵션 |
| `interpolant_scheduler` | modality별 노이즈→데이터 보간 스케줄 |

## Task-net

연결된 task-net은 **FlowMol**(`configs/tasknet/flowmol.yaml`, 아래)과 **Megalodon**(`mega_large.yaml`, `mega_quick.yaml`, 다음 절) 두 가지입니다. `mol_fm.tasknet`으로 고릅니다.

### FlowMol — `configs/tasknet/flowmol.yaml`

### Flow 방식 — `mol_fm.parameterization`

| 값 | 의미 |
|----|------|
| `ctmc` (현재) | 좌표는 연속 flow matching, 원자 종류·전하·결합은 이산(CTMC) flow matching. FlowMol3 |
| `endpoint`, `vector-field`, `dirichlet` | 이전 FlowMol 버전의 방식 |

### 네트워크 — `vector_field`

| 키 | 현재 | 역할 | CLI |
|----|------|------|-----|
| `n_molecule_updates` | 6 | Molecule Update Block 수 | `--n_molecule_updates` |
| `n_hidden_scalars` | 256 | 원자당 스칼라 피쳐 수 | `--n_hidden_scalars` |
| `n_vec_channels` | 32 | 원자당 벡터 피쳐 수 | `--n_vec_channels` |
| `n_hidden_edge_feats` | 128 | 엣지당 피쳐 수 | `--n_hidden_edge_feats` |
| `n_message_gvps`, `n_update_gvps` | 3, 3 | 메시지 / 노드 업데이트당 GVP 층 수 | 있음 |
| `n_cp_feats` | 4 | GVP 안의 외적(cross product) 피쳐 수 | `--n_cp_feats` |
| `convs_per_update`, `n_recycles` | 1, 1 | 업데이트당 convolution 수, recycle 횟수 | 있음 |
| `rbf_dim`, `rbf_dmax` | 32, 10 | 거리 임베딩 크기와 범위 (Å) | 있음 |
| `message_norm` | sum | 메시지 합치는 방식 | `--message_norm` |
| `self_conditioning` | True | x_t → x'_1 → x_1. loss-net은 x_1을 채점 (FlowMol3) | YAML만 |
| `scprop` | 0.5 | 학습: 한 step이 self-conditioning 경로를 탈 확률은 `1 − scprop` | `--scprop` |
| `stochasticity` | 30 | 생성할 때만: 원자·결합을 다시 바꿀 수 있게 하는 정도 (논문의 η) | YAML만 |
| `high_confidence_threshold` | 0.9 | 생성할 때만: purity sampling 기준 | YAML만 |

`stochasticity`와 `high_confidence_threshold`는 생성에만 영향을 주고 학습에는 영향이 없습니다.

### 학습 — `mol_fm`, `lr_scheduler`, `training`

| 키 | 현재 | 역할 | CLI / 환경변수 |
|----|------|------|----------------|
| `lr_scheduler.base_lr` | 1e-4 | task-net 학습률 (Adam) | `--lr` / `SET=lr_scheduler.base_lr=...` |
| `lr_scheduler.warmup_length` | 0 | warmup 길이 (epoch) | `--warmup_length` |
| `lr_scheduler.restart_interval`, `restart_type` | 0, linear | 학습률 restart (0이면 끔) | YAML만 |
| `lr_scheduler.weight_decay` | 1e-12 | Adam weight decay (loss-net도 같은 값 사용) | YAML만 |
| `training.batch_size` | 128 | batch당 분자 수 (`max_num_edges`가 비어 있을 때) | `--batch_size` |
| `training.max_num_edges` | 비어 있음 | batch당 엣지 수 상한(적응형 batch). 비우면 고정 batch | `--max_edges` |
| `training.trainer_args.max_epochs` | 20 | epoch 수 (논문: 20) | YAML만 |
| `training.trainer_args.limit_val_batches` | 0.25 | 검증 때 쓰는 val 데이터 비율 | YAML만 |
| `mol_fm.total_loss_weights` | x 3, a 0.4, c 1, e 2 | modality별 flow matching loss 가중치 | `--x_loss_weight` 등 |
| `mol_fm.distort_p`, `distort_t` | 0.2, 0.5 | 후반부 구조 왜곡: 원자 비율, 시점 기준 | 있음 |
| `mol_fm.fake_atom_p`, `fake_atom_std` | 0.3, 1.0 | fake atom: 추가할 최대 비율, 위치 노이즈 | 있음 |
| `mol_fm.time_scaled_loss` | True | 좌표 loss의 시점 가중치 | `--time_scaled_loss` |

### Megalodon — `configs/tasknet/{mega_large,mega_quick}.yaml` (`mol_fm.tasknet: megalodon`)

`tasknet/flowmol/models/megalodon_tasknet.py`가 연결합니다. 데이터, loss-net 입력, SEAL 학습 루프, 평가는 그대로이고 생성 모델만 바뀝니다. `seal3ds_mol` 환경이 필요합니다.

| 키 | 현재 | 역할 |
|----|------|------|
| `megalodon.objective` | `fm` | `fm`(flow matching) 또는 `diffusion`. `megalodon.objectives.<objective>`를 고름 (`OBJECTIVE` 환경변수) |
| `megalodon.objectives.<objective>.loss` | Megalodon QM9 config 값 | 변수별 loss 배율과 loss clamp(`loss_clamp_epoch_threshold` 이후) |
| `megalodon.objectives.<objective>.interpolant` | fm: 100 step, beta 시점 샘플링 / diffusion: 500 step | Megalodon interpolant. `timesteps`는 생성 step 수 기본값이기도 함 |
| `megalodon.dynamics.model_name` | `mega_large` / `megav3` | Megalodon / Megalodon-quick |
| `megalodon.dynamics.model_args` | 10층, 256차원 (quick: 엣지 64차원) | 네트워크 크기. `atom_classes`, `edge_classes`는 데이터에서 정함 |
| `megalodon.use_self_conditioning` | True | x_t → x'_1 → x_1. loss-net은 x_1을 채점 |
| `megalodon.self_conditioning_prob` | 0.5 | 학습: 한 step이 self-conditioning 경로를 탈 확률 |
| `megalodon.self_conditioning` | | self-conditioning 모듈 구성 |
| `megalodon.optimizer` | AdamW 1e-4, amsgrad, wd 1e-12 | task-net 옵티마이저 |
| `megalodon.lr_scheduler` | 1000 step 동안 1e-5 → 1e-4 선형 warmup | step 단위 학습률 스케줄 |
| `megalodon.gradient_clip_value` | 1.0 | task-net 옵티마이저에만 grad-norm clip |
| `megalodon.ema` | True | 생성과 eval 예측에 EMA 가중치(0.999) 사용 |
| `training.batch_size`, `max_epochs` | 100, 300 | Megalodon 고유 설정 |

클래스 수는 Megalodon의 어휘(원자 17종, 방향족 결합 포함)가 아니라 데이터(원자 5종, 전하 6종, kekulize 결합 4종)에서 정합니다. 그래서 공개된 Megalodon 가중치는 불러올 수 없습니다. diffusion의 custom prior는 `<processed_data_dir>/train_data_marginal_dists.pt`(`configs/data/qm9.yaml`)의 학습 데이터 분포를 씁니다. `fake_atom_p`, `distort_p`는 FlowMol 전용이라 Megalodon에서는 값과 상관없이 0으로 고정됩니다.

## Loss-net — `mol_fm.seal_config`

### 실행 모드

| 키 | 값 (현재) | 역할 | CLI / 환경변수 |
|----|-----------|------|----------------|
| `type` | `baseline` / **`dynamic`** / `static` | 끔 / task-net과 번갈아 학습 / 고정 | `--seal_type` |
| `energy_weight` | 1e-3 | task-net loss에 더하는 loss-net 에너지의 가중치 | `--seal_energy_weight` / `EW` |
| `anneal` | false | `energy_weight`를 epoch에 따라 선형으로 키움 | `--seal_anneal` |
| `lr_loss` | 1e-4 | loss-net 학습률 (Adam, 고정, 스케줄 없음) | `--seal_lr_loss` / `LL` |

### 구조

| 키 | 값 (현재) | 역할 | CLI / 환경변수 |
|----|-----------|------|----------------|
| `architecture` | `linear` / `graphormer` / **`gvpgnn`** / `megalodon` | loss-net 인코더. `megalodon`은 예약된 키로, 연결 전까지는 오류를 냅니다 | `--seal_architecture` |
| `loss_head_mode` | **`scalar`** / `multihead` | 에너지 하나, 또는 기하 항마다 에너지 하나 | `--seal_loss_head_mode` |
| `trunk_mode` | **`shared`** / `independent` / `branched` | multihead + `gvpgnn`일 때만. 인코더 공유 / head마다 인코더 전체 / 앞쪽 층만 공유하고 뒤쪽은 head별 | `--seal_trunk_mode` / `MH_TRUNK` |
| `multihead_head_order` | `[rmse, bond, dihedral]` | 만들 head 목록 (`angle`, `clash`도 가능) | YAML만 |
| `input_mode` | **`coords_plus_gt_ace`** / `coords_only` | 노드·엣지 입력: 좌표 + 정답 원자 종류·전하·결합, 또는 좌표만 | `--seal_input_mode` |
| `topology` | **`complete`** / `bonds_only` | 모든 원자 쌍, 또는 결합한 쌍끼리만 메시지 전달 | `--seal_topology` |

예전 키 `graph`, `denoiser`도 그대로 받습니다(각각 `graphormer`, `gvpgnn`으로 읽음). 예전 체크포인트를 불러올 수 있게 하려는 것입니다.

크기 관련 키 (YAML만):

| 구조 | 키 (기본값) |
|------|-------------|
| `gvpgnn` | `n_layers` 4, `n_hidden_scalars` 128, `n_hidden_edge_feats` 64, `n_vec_channels` 16, `n_message_gvps` 3, `n_update_gvps` 3, `n_cp_feats` 0, `rbf_dim` 16, `rbf_dmax` 10, `message_norm` sum, `dropout` 0 |
| `branched` trunk | `branch_depth` 2 (head별 GVP 층 수), `branch_scalar_size` 64 (`--seal_branch_depth`, `--seal_branch_scalar_size`) |
| `graphormer` | `d_model` 128, `n_layers` 4, `n_heads` 4, `mlp_ratio` 2.0, `dropout` 0 |
| `linear` | `d_model` 128, `n_layers` 3, `dropout` 0 |

### 학습 target과 loss

loss-net은 task-net 예측 `x̂`(gradient 끊음)와 정답 구조 `x_gt`로 학습합니다.

| 키 | 값 (현재) | 역할 | CLI / 환경변수 |
|----|-----------|------|----------------|
| `train_mode` | **`regression`** / `margin` | regression: `E(x_gt)² + (E(x̂) − Δ)²`. margin: `E(x̂) − E(x_gt)`가 `margin_ratio·Δ`보다 작으면 벌점(hinge) | `--seal_train_mode` / `TRAIN_MODE` |
| `margin_delta_mode` | **`rmse`** / `ff` / `rmse_ff` | scalar의 Δ: 좌표 RMSD, MMFF 에너지 초과분, 둘 다 | `--seal_margin_delta_mode` |
| `margin_alpha` | 1.0 | Δ의 RMSD 부분 배율 | `--seal_margin_alpha` |
| `ff_beta`, `ff_warmup_epochs`, `ff_fail_rate_disable` | 0, 1, 0.5 | Δ의 MMFF 부분: 가중치, warmup, MMFF 실패가 잦으면 자동으로 끔 | 있음 |
| `margin_ratio`, `margin_base_mode`, `margin_cali_beta` | 1, hinge, 1 | margin 모드 전용: target 배율, hinge 또는 calibrated hinge | 있음 |
| `delta_combine` | **`off`** / `linear` / `norm` / `logsumexp` / `gate` / `attn` | scalar 전용: 여러 기하 항을 Δ 하나로 합침. `norm`은 각 항을 running mean으로 나눔. `logsumexp`는 나눈 값을 `τ·log(mean exp(t/τ))`로 합침 (`delta_logsumexp_tau`, 기본 1, 정답 구조에서 0) | `DELTA_COMBINE` |
| `delta_terms` | `[rmse, bond, dihedral]` | 합칠 항 (`angle`, `clash`도 가능) | `DELTA_TERMS` |
| `delta_weights` | 모두 1 | 항별 가중치 | YAML만 |
| `multihead_scale_mode` | **`running_mean`** / `fixed` | multihead: head별 target을 나누는 값 | `--seal_multihead_scale_mode` |
| `multihead_margin_scales` | 모두 1 | `fixed`일 때 나누는 값 | YAML만 |
| `multihead_head_loss_weights` | 모두 1 (`mh_const`, `multi_lossnet`은 1/3) | loss-net loss에서 head별 기본 가중치 | YAML만 |
| `multihead_pose_head_weights` | 모두 1 (`mh_const`, `multi_lossnet`은 1/3) | task-net 에너지 항에서 head별 기본 가중치. 합 1이면 에너지 하나짜리나 Hedge와 크기가 같음 | YAML만 |
| `multihead_gt_anchor_weight` | 0 | 정답 구조 에너지를 낮게 붙잡는 추가 항 | YAML만 |
| `dihedral_sin_threshold` | 0.1 | 거의 일직선인 이면각은 제외 | YAML만 |

기하 항은 모두 정답 구조와 비교해서 잽니다: `rmse` 좌표 RMSD (Å), `bond` 결합 길이 차이 RMS (Å), `angle` 결합각 차이 RMS (rad), `dihedral` 이면각 차이 RMS (rad), `clash` 결합하지 않은 원자 쌍의 겹침 (Å).

### Head confidence (multihead 전용)

학습에 쓰지 않은 분자에서 head마다 구조 순위를 얼마나 잘 맞히는지를 재서 head 가중치를 바꿉니다.

| 키 | 값 (현재) | 역할 | CLI / 환경변수 |
|----|-----------|------|----------------|
| `conf_mode` | **`off`** / `pose` / `loss` / `both` | confidence가 바꾸는 가중치: task-net 에너지 항, loss-net loss, 둘 다 | `CONF_MODE` |
| `conf_weighting` | `ema` / `hedge` | confidence의 EMA, 또는 Hedge(누적, 가중치 = softmax) | `--seal_conf_weighting` / `CONF_WEIGHTING` |
| `conf_hedge_eta` | 0.1 (`mh_conf`는 5) | Hedge 갱신 크기: probe마다 `s_k ← γ·s_k − η·(1 − 정확도_k)` | `--seal_conf_hedge_eta` / `HEDGE_ETA` |
| `conf_hedge_gamma` | 1 (`mh_conf`는 0.5) | 과거 Hedge 점수 할인. 1이면 원래 Hedge. 민감도는 `η/(1−γ)` | `HEDGE_GAMMA` |
| `conf_probe_interval` | 0.5 | probe 간격 (epoch) | `--seal_conf_probe_interval` |
| `conf_warmup_epochs` | 0.5 | 이 시점 전에는 probe 안 함 | `--seal_conf_warmup_epochs` |
| `conf_probe_max_batches` | 64 | probe 한 번에 쓰는 val batch 수 | `--seal_conf_probe_max_batches` |
| `conf_ema_momentum`, `conf_gamma`, `conf_eps`, `conf_clip_min`, `conf_clip_max` | 0.7, 1, 0.05, 0.2, 2 | EMA 방식 전용 | YAML만 |

### Negative 구조

코드 기본값은 꺼짐(`margin_negative_modes: ""`)이고, `lossnet/seal_base.yaml`이 모든 SEAL run에 `interpolation:4,noise:4`를 켭니다. `interpolation`, `noise`, `topk`, `langevin` 모드는 loss-net loss와 Hedge probe의 순위 후보에 구조를 더 추가합니다. `margin_negative_k`, `margin_noise_std`, `margin_topk_*`, `margin_langevin_*`는 `lossnet/negative/sampling.py`를 참고하세요.
