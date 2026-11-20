# QM9 실험

## 1. 데이터 준비 (한 번만)

```bash
sbatch slurm/data/download.sh      # 원본: /data/bioai/data_kdh/molecule/{qm9_raw,geom_raw}/
sbatch slurm/data/prepare_qm9.sh   # 다운로드가 끝난 뒤
```

- `download.sh`: 공식 FlowMol과 같은 출처에서 QM9(gdb9)와 GEOM-Drugs(MiDi pickle)를 받습니다.
- `prepare_qm9.sh`: `utils/process_qm9.py`(공식 FlowMol 방식: `random_state=42`로 섞어 100k / 나머지 / 10% 분할, 계산 실패·sanitize 실패 분자 제거)로 `/data/bioai/data_kdh/molecule/qm9_flowmol/`을 만듭니다. 경로는 `configs/data/qm9.yaml`의 `dataset`에 있습니다.
- 이어서 `evaluation/build_energy_dist.py`로 학습 데이터 전체의 MMFF 에너지 분포 `energy_dist.npz`를 만듭니다. 최종 평가의 `energy_js_div`에 필요합니다. 이미 있는 결과는 건너뜁니다.
- GEOM은 `sbatch slurm/data/prepare_geom.sh`로 `geom_flowmol/`과 `energy_dist.npz`를 만들고, `sbatch slurm/geom/train.sh flowmol/<실험>`으로 학습합니다(GPU 4장 DDP, 공식 FlowMol3 설정, 10 epoch; 48시간을 넘으면 `RESUME=<jobid>`로 이어서 학습). SEAL 비교 9개(`baseline`, `seal_multi`, `seal_logsumexp`, multihead shared / branched, multi-lossnet × Const / Hedge, regression, 각각 top-3 체크포인트; constraint는 rmse를 빼고 `[bond, angle, dihedral, clash]`, head 가중치 1/4)는 `bash slurm/geom/submit_seal_grid.sh`로 한 번에 하나씩 이어서 제출합니다.

## 2. 학습

```bash
bash slurm/qm9/submit_all.sh flowmol                          # FlowMol 6개 전부
bash slurm/qm9/submit_all.sh mega_large mh_const mh_conf      # Megalodon 일부만
DRY_RUN=1 bash slurm/qm9/submit_all.sh mega_quick             # sbatch 명령만 출력
HEDGE_ETA=30 bash slurm/qm9/submit_all.sh flowmol mh_conf     # 설정 바꿔서 제출
sbatch slurm/qm9/train.sh flowmol/mh_conf --set training.trainer_args.max_epochs=50   # run 하나
bash slurm/qm9/submit_flowmol_grid.sh                        # FlowMol + gvpgnn 조합 전부 (17개, 각각 top-3 체크포인트)
TOPK=3 bash slurm/qm9/submit_all.sh flowmol mh_const         # best 3개 체크포인트를 남기고 각각 평가
```

실험 파일 `configs/experiments/qm9/<tasknet>/<실험>.yaml` 하나당 Slurm job이 하나씩 생깁니다. task-net은 `flowmol`(FlowMol3 고유 설정: 20 epoch, batch 128), `mega_large`, `mega_quick`(Megalodon 고유 설정: 300 epoch, batch 100, `seal3ds_mol` 환경)입니다. SEAL 실험은 task-net과 상관없이 같은 loss-net 설정(`configs/lossnet/seal_base.yaml`)을 씁니다: `type=dynamic`, `architecture=gvpgnn`, `input_mode=coords_plus_gt_ace`, `topology=complete`, `train_mode=regression`, `energy_weight=1e-3`, `lr_loss=1e-4`, `margin_negative_modes=interpolation:4,noise:4`.

| 실험 | loss-net | 학습 target |
|------|----------|-------------|
| `baseline` | 없음 | flow matching만 |
| `seal_single` | 에너지 1개 | Δ = RMSD |
| `seal_multi` | 에너지 1개 | Δ = rmse, bond, dihedral을 각각 running mean으로 나눠 더한 값 (`delta_combine=norm`) |
| `seal_logsumexp` | 에너지 1개 | `seal_multi`와 같은 항을 `τ·log(mean exp(t/τ))`로 합침 (`delta_combine=logsumexp`, τ=1) |
| `mh_const` | head 3개, 인코더 공유 | head마다 target 하나, head 가중치 1/3로 고정 |
| `mh_conf` | head 3개, 인코더 공유 | `mh_const`와 같고, head 가중치를 Hedge confidence로 조정 (`conf_mode=both`) |
| `multi_lossnet` | head 3개, head마다 인코더 (`trunk_mode=independent`) | `mh_const`와 같음 |

`train.sh`가 읽는 덮어쓰기 값(지정하지 않으면 config 값 유지): `SEED`, `EPOCHS`, `BATCH_SIZE`, `EW`, `LL`, `TRAIN_MODE`, `DELTA_COMBINE`, `DELTA_TERMS`, `MH_TRUNK`, `CONF_MODE`, `CONF_WEIGHTING`, `HEDGE_ETA`, `OBJECTIVE`, `SET="key=value ..."`, 그리고 config 뒤에 붙이는 `train.py` 인자. 자세한 내용은 [config.md](config.md#실행-설정이-정해지는-방식)를 참고하세요. Megalodon은 300 epoch이라 48시간 job 제한을 넘을 수 있습니다. 그때는 `python train.py --resume outputs/<jobid>`로 이어서 학습합니다.

### 학습 step 하나 (SEAL `dynamic`)

1. task-net forward 한 번: task-net 자체 loss(`{x, a, c, e}`)와 예측 구조 `x̂`
2. loss-net 업데이트: `x̂`(gradient 끊음)와 정답 구조 `x_gt` 사용
3. task-net 업데이트: task-net 자체 loss + `energy_weight × E(x̂)`. 이때 loss-net은 고정

### epoch 하나

학습 → 분자 100개 생성·채점 → val 데이터 25%로 검증 loss 계산. `val_total_loss`가 가장 낮은 체크포인트를 best로 남깁니다.

## 3. 평가

`train.sh` 끝에서 자동으로 돕니다. 끝난 job의 평가만 다시 돌리려면:

```bash
sbatch slurm/qm9/evaluate.sh <학습 jobid>
```

val-best 체크포인트 → task-net 고유의 생성 step 수(FlowMol 250, Megalodon `interpolant.timesteps`, `N_TIMESTEPS=`로 변경 가능)로 분자 5000개 → 1000개씩 5개 부분집합으로 나눔. 지표마다 부분집합 평균과 95% 구간(`1.96 × 표준편차 / √5`)을 냅니다. FlowMol3 논문과 같은 방식입니다. 이 구간에는 학습 seed에 따른 편차가 포함되지 않습니다.

## 4. 결과 파일

폴더 구성은 [structure.md](structure.md#결과와-로그)를 참고하세요.

### `val_metrics.csv` (validation마다 한 줄: QM9는 epoch마다, GEOM은 0.5 epoch마다)

| 칼럼 | 의미 |
|------|------|
| `epoch`, `step` | 해당 validation의 epoch 번호와 global step |
| `is_best` | 그 validation에서 best를 갱신했으면 True (그때 `best.ckpt`가 저장됨, `checkpointing.monitor` / `mode` 기준). 마지막 True가 최종 `best.ckpt`. `--resume`하면 같은 파일에 이어서 기록 |
| `val_total_loss` | 검증 flow matching loss (아래 4개의 가중합) |
| `x_val_loss`, `a_val_loss`, `c_val_loss`, `e_val_loss` | 좌표 / 원자 종류 / 전하 / 결합 |
| `val_loss_net`, `val_energy`, `val_e_diff`, `val_mh_*` 등 | loss-net 통계 (SEAL 실험만) |
| 생성 지표 칼럼 | `test_metrics.csv`와 같은 이름, 분자 100개 기준 |

### `test_metrics.csv` (한 줄. 모든 지표에 `<이름>_ci95` 칼럼이 함께 있음)

FlowMol3 논문 지표:

| 칼럼 | 좋은 방향 | 의미 |
|------|-----------|------|
| `frac_valid_mols` | 높을수록 | RDKit에서 읽히고 한 조각인 분자 비율 (% Valid) |
| `pb_valid` | 높을수록 | PoseBusters 검사를 모두 통과한 비율 (% PB-Valid) |
| `reos_cum_dev` | 낮을수록 | 학습 데이터 대비 작용기 분포 차이 (FG Dev.). 기준이 GEOM이라 QM9에는 아직 의미 없음 |
| `ood_rate` | 낮을수록 | ChEMBL에 없는 고리 구조 비율 (OOD Rings) |
| `med_energy_gain` | 낮을수록 | GFN2-xTB 구조 최적화 후 에너지 감소량 중앙값 (kcal/mol, 논문 ΔE_relax) |
| `med_rmsd` | 낮을수록 | 생성 구조와 xTB 최적화 구조 사이 RMSD 중앙값 (Å, 논문 Relax RMSD) |

xTB 칼럼 2개는 `evaluate.sh`가 마지막에 master로 제출하는 CPU 잡에서 나옵니다(`slurm/posthoc/submit_xtb_relax.sh` → `xtb_relax.sh`, FlowMol3의 `fm3_evals/geometry/xtb_optimization.py`와 `rmsd_energy.py`). merge 잡이 끝나면(몇 시간 뒤) `test_metrics.csv`에 추가됩니다. xtb는 별도 env에 있고, 한 번만 `conda create -p /data9/dohoonkim/.conda/envs/xtb -c conda-forge xtb`로 만듭니다.

기하 구조 검사 (PoseBusters 통과율, 모두 높을수록 좋음):

| 칼럼 | 검사 |
|------|------|
| `pb_bond_lengths` | 결합 길이가 RDKit 거리 기하 범위 안 (범위 25% 확장) |
| `pb_bond_angles` | 1-3 원자 쌍 거리가 범위 안 (범위 25% 확장) |
| `pb_internal_steric_clash` | 결합하지 않은 원자 쌍이 최소 거리(30% 축소)보다 가깝지 않음 |
| `pb_double_bond_flatness` | C=C와 치환 원자 4개가 한 평면에서 0.25Å 이내 |
| `pb_aromatic_ring_flatness`, `pb_non-aromatic_ring_non-flatness` | 고리 평면성 검사 |
| `pb_internal_energy` | UFF 에너지가 RDKit 구조 50개 평균의 100배 이하 |
| `frac_mols_stable_valence` | 모든 원자의 원자가가 정상 |

Megalodon QM9 벤치마크(Megalodon 논문 표 7). Megalodon 원본 코드로 계산합니다(`tasknet/flowmol/analysis/megalodon_metrics.py`).

| 칼럼 | 좋은 방향 | 의미 |
|------|-----------|------|
| `atom_stable_std` | 높을수록 | 허용된 원자가를 가진 원자 비율, 표준 EDM/MiDi 표 기준 (`frac_atoms_stable`은 더 느슨한 학습 데이터 표 기준) |
| `mol_stable_std` | 높을수록 | 모든 원자가 안정한 분자 비율, 같은 표 기준 |
| `valid_connected` | 높을수록 | 한 조각이고 RDKit sanitize를 통과 (`frac_valid_mols`는 가장 큰 조각만 통과하면 됨) |
| `bond_length_w1` | 낮을수록 | 결합 길이 분포의 학습 데이터 대비 Wasserstein 거리 (결합 종류별 가중) |
| `bond_angle_w1` | 낮을수록 | 결합각 분포의 같은 거리 (중심 원자 종류별 가중) |
| `dihedral_w1` | 낮을수록 | 이면각 분포의 같은 거리 (중심 결합 종류별 가중, 유효 분자만) |

`*_w1` 칼럼의 기준 분포는 **test split**이고(Megalodon 논문은 train split), `dataset.processed_data_dir`의 `test_geometry_stats.pkl`이 필요합니다(`slurm/data/prepare_{qm9,geom}.sh`가 `evaluation/build_geometry_stats.py --split test`로 만듦). 이 파일이 없으면 2D 칼럼 3개만 기록됩니다. 학습 중 검증(분자 100개)에서는 2D 칼럼 3개만 wandb와 `val_metrics.csv`에 기록되고, `*_w1` 칼럼은 최종 평가에서만 계산합니다(그러지 않으면 DDP rank마다 기준 파일을 메모리에 올립니다).

그 밖의 칼럼: `energy_js_div`(학습 데이터 대비 MMFF 에너지 분포의 JS divergence), `frac_connected`, `frac_atoms_stable`, `avg_frag_frac`, `avg_num_components`, `flag_rate`, `avg_energy_gain`, `avg_rmsd`, `med_mmff_drop` / `avg_mmff_drop`(같은 분자의 MMFF 에너지 감소량, `rmsd_energy.py`).

알려진 문제: PoseBusters 검사를 계산하지 못하면 값이 NaN이 되는데, `pb_valid`에서는 이를 통과로 셉니다. 주로 `pb_internal_energy`에서 생기며, RDKit이 강하게 휜 QM9 고리 구조의 3D 구조를 만들지 못할 때입니다.

## 5. wandb

run은 프로젝트 `flowmol`, entity `SEAL-multi_head`에 기록됩니다(`configs/data/qm9.yaml`에서 설정). 학습·검증 loss와 epoch별 생성 지표가 올라가고, `test_metrics.csv`는 올라가지 않습니다. master 노드에서 `wandb login`을 해 두어야 하고, 계산 노드도 같은 `~/.netrc`를 읽습니다.
