# Evaluation_conditional

체크포인트를 받아 conditional conformer를 만들고, 저장된 결과만으로 metric, RMSD bin, GBI를 계산합니다. 생성과 분석은 따로 돌립니다. 어떤 분석을 돌릴지는 `config.yaml`의 `analyses`입니다.

대상 graph는 MiDi val 97개와 test 91개입니다. 목록은 `evaluation/conditional_conformer/conditional_generation.csv`이고, `group_index`가 비어 있는 10개는 빠집니다. Gold 좌표는 이 graph에 대응하는 Torsional Diffusion GT conformer 19,629개입니다. 생성 개수는 conformer마다 그 2배입니다.

Sampling에는 graph와 공유 noise만 들어갑니다. Gold 좌표는 metric 단계에서만 읽습니다.

## Gold 좌표

Torsional Diffusion의 `test_mols.pkl`은 SMILES에서 RDKit conformer로 가는 dict입니다. 이 저장소에는 그 좌표가 들어 있지 않습니다. 파일은 [Torsional Diffusion data archive](https://drive.google.com/drive/folders/1BBRpaAvvS2hTrH81mAE4WvyLIKMyhwN7)의 GEOM-Drugs `test_mols.pkl`입니다.

```bash
bash evaluation/Evaluation_conditional/run.sh gold /path/to/test_mols.pkl
```

이 명령은 각 conformer의 원자 순서를 처리된 graph의 원자 순서에 맞춘 뒤 `gold/molecules.pt`와 `gold/index.csv`를 씁니다. `index.csv`의 한 행이 graph 하나이고, `n_gold`가 그 graph의 GT conformer 수입니다. 좌표 텐서의 첫 축이 그 conformer들입니다. 개수가 CSV의 `torsion_n_conformers`와 다르거나, 합이 val 97 / test 91 / conformer 19,629가 아니면 파일을 쓰지 않습니다.

## 생성

같은 config의 seed, graph 목록, conformer 수를 쓰면 체크포인트가 달라도 noise가 같습니다. RMSD bin은 이 같은 sample만 비교합니다.

```bash
bash evaluation/Evaluation_conditional/run.sh generate baseline
bash evaluation/Evaluation_conditional/run.sh generate seal
```

체크포인트 경로는 `config.yaml`의 `runs`에 있습니다. 한 번만 바꾸려면 `--checkpoint`를 붙입니다. 결과는 `results/<run>/generated/molecules.pt`입니다.

## 분석

```bash
bash evaluation/Evaluation_conditional/run.sh analyze
```

`analyses.metrics`, `analyses.rmsd_bins`, `analyses.gbi` 중 켜진 항목만 계산합니다.

Metric은 기존 coverage / AMR입니다. Recall은 gold ensemble, precision은 generated ensemble입니다. 보고 값은 분자 단위 score의 평균입니다.

- Recall Coverage, Precision Coverage: RMSD가 `metrics.rmsd_threshold` 이하인 비율
- Recall AMR, Precision AMR: 상대 ensemble까지 최소 RMSD의 평균

RMSD bin은 두 run의 같은 `(molecule_id, conformer_id)`만 사용합니다. 폭 0.3, 0.5, 1.0 Å으로 bin을 나누고, 두 RMSD가 같은 bin에 있을 때만 남깁니다. 다른 bin이거나 `rmsd_bins.max_rmsd` 밖이면 버립니다. 그림의 값은 bond length MAE, bond angle MAE, torsion error, steric clash rate입니다.

GBI는 저장된 conformer 전부에 좌표 step을 적용합니다. Step 0은 생성 좌표입니다. 각 step에서 gold 19,629개와 다시 비교해 Recall AMR과 Precision AMR을 구합니다. Bond length, bond angle, torsion, clash도 같은 방향으로 평균합니다. Recall은 gold마다 RMSD가 가장 가까운 generated conformer, precision은 generated마다 가장 가까운 gold입니다.

`metrics.rmsd_mode`는 기본 `symmetry`입니다. 이 ensemble에서는 symmetry RMSD가 매우 느립니다. 그 경우 config에서 `kabsch`로 바꿉니다. GBI만 바꾸려면 `gbi.rmsd_mode`를 줍니다.

Smoke는 processed MiDi 좌표 2개 graph만 사용하므로 19,629 GT 평가가 아닙니다.

```bash
bash evaluation/Evaluation_conditional/run.sh generate baseline --smoke --overwrite
bash evaluation/Evaluation_conditional/run.sh analyze --smoke
```

## 테스트

```bash
MPLCONFIGDIR=/tmp/mpl /data7/yeonsungkim/.conda/envs/flowmol_bw/bin/python \
  evaluation/Evaluation_conditional/tests/test_conditional_eval.py
```
