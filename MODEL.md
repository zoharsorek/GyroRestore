# Model and asset provenance

| Component | Source |
|---|---|
| Compact initializer and 48 correction coefficients | Project artifact `hybrid-selected.pt`, SHA-256 `1acfbbaa197b5671b54c7941642913d67d88c649ae6253ceef20529f37f0dc4c`. Loaded with strict state-dict matching. |
| Initializer architecture | GyroDeblurNet revision `ff8beec5d0af6e8e132bbff1db19ce46247ce869`. The verbatim architecture files and the GyroVD motion-field generator and their hashes are under `src/gyrorestore/_vendor/gyrodeblurnet/`. |
| Linear RGB correction | The 7 × 3 physics readout in `src/gyrorestore/assets/readout.npy`, exported from `results/hybrid-readout/frozen.npz`. |
| Synthetic residual | Three frozen 96-tree LightGBM ensembles fitted to raw RGB targets. `assets/forest.npz` stores split nodes, thresholds, leaves and roots for native Metal inference. |
| Real finish | Two gyro-directed display-luma steps, sharpening strength 1.0, displacement 1.5 pixels, total change capped at six display codes. Selected on 10 real calibration captures and confirmed with the pooled 30 development captures. |

The compact checkpoint is a separate project artifact derived from the pretrained network. The local research SSD contains the verified copy. From the release checkout:

```bash
mkdir -p weights
cp "/Volumes/PortableSSD/Zohar Research/benchmarks/gyrorestore-selected-v1/hybrid-selected.pt" weights/
shasum -a 256 weights/hybrid-selected.pt
```

An independent checkout needs access to this project checkpoint. The authors' official synthetic checkpoint has a different architecture state and checksum. Its SHA-256 is `2583f2069cd0c0b0e66268b0b7200180c14a32f930a41094160a7c01e8440283`.

The project retains its original rights statement; upstream terms are recorded in the [third-party notice](THIRD_PARTY_NOTICES/GyroDeblurNet.txt). Dataset access and author attribution are documented by the respective projects. [GyroDeblurNet](https://github.com/hmyang0727/GyroDeblurNet) · [GyroVD](https://github.com/rimchang/GyroDVD) · [GimbalBlur](https://huggingface.co/datasets/akiomu/GimbalBlur).

For the packed tree export, the SHA-256 digests of the three LightGBM source models, ordered R, G, B, are `25e77eb148c485390595b5e9db4e9f1257a7c210a17378faa00de84f6b0491a5`, `bf5b848dae634fdfa3b010df4b20c9f5e94932f77c359355e2d2e7cace5bd9d9` and `6ea198f9defbe8f897cf3e485cc1dfc1f87bf6442b487e3b27c2dde187278874`. Thresholds are stored at float32 precision, rounded downward when necessary to preserve LightGBM's split decision on float32 inputs.
