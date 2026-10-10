# AID validation frequency groups

Source: `D:\data\AID_dataset\val`

- Q1: lowest 25% Sobel complexity (225 paired images).
- Q2: middle 50% (450 paired images).
- Q3: highest 25% Sobel complexity (225 paired images).
- Complexity is computed from HR only; LQ is copied by filename pairing.
- RGB is converted to BasicSR/BT.601 Y, normalized Sobel magnitude is computed,
  and the gradient map is cropped by 4 pixels before averaging.
- High-gradient pixels are those above the global 75th-percentile threshold `0.034127483351`.

## Observed group boundaries

- Q1 max / Q2 min: `0.018303785655` / `0.018333383328`
- Q2 max / Q3 min: `0.035845089963` / `0.036002879084`

## Group summary

| Group | Count | Sobel mean | High-gradient ratio mean | Classes |
|---|---:|---:|---:|---:|
| Q1 | 225 | 0.01289230 | 0.07900055 | 22 |
| Q2 | 450 | 0.02642293 | 0.24409476 | 29 |
| Q3 | 225 | 0.04619365 | 0.43296599 | 21 |

## Q1 lowest 20

- desert_104.png: 0.002960061343
- desert_103.png: 0.003264239320
- desert_108.png: 0.003778124100
- desert_106.png: 0.003796562258
- desert_102.png: 0.004311955644
- desert_120.png: 0.004421173143
- desert_121.png: 0.004593440735
- desert_128.png: 0.004747872768
- desert_125.png: 0.005279335460
- meadow_104.png: 0.005400214902
- meadow_119.png: 0.005685241570
- beach_117.png: 0.005697791641
- desert_126.png: 0.006167604529
- meadow_101.png: 0.006178642467
- meadow_103.png: 0.006365254622
- meadow_105.png: 0.006522062965
- desert_127.png: 0.006633937789
- beach_125.png: 0.006634574053
- meadow_106.png: 0.006635151602
- bridge_119.png: 0.006671829165

## Q3 highest 20

- commercial_102.png: 0.069526485701
- commercial_121.png: 0.069373151473
- denseresidential_108.png: 0.067338802863
- resort_129.png: 0.066248706840
- park_114.png: 0.065763157372
- square_110.png: 0.064999267365
- storagetanks_124.png: 0.064531628408
- commercial_125.png: 0.062642478981
- commercial_127.png: 0.061740547702
- denseresidential_107.png: 0.060983661804
- industrial_117.png: 0.060598601590
- railwaystation_130.png: 0.060329520844
- commercial_119.png: 0.060179654087
- square_108.png: 0.059841961605
- viaduct_130.png: 0.059539660098
- park_105.png: 0.059400204509
- church_124.png: 0.058662510900
- parking_103.png: 0.058274427100
- parking_130.png: 0.057993660525
- denseresidential_104.png: 0.057964326433
