# G12 read-out pilot with Phi-JEPA on Kaggle

Dev scope only. Phi-JEPA is under a non-commercial licence: keep the weights in a **private** Kaggle
dataset, and never add its code or weights to this repository.

Settings: GPU on, internet on. Attach a private dataset holding `phijepa-vitb16-encoder.pth`
(local copy: `~/rhan_models/phijepa/weights/`), and change the dataset path below to match.

```
!git clone --depth 1 -b rhan-exp https://github.com/FerrariKazu/Adversarial-Cognitive-Model /kaggle/working/acm
!git clone https://github.com/oist/PhiJEPA /root/rhan_models/phijepa/code
!git -C /root/rhan_models/phijepa/code checkout 78ba3d0288d338a786c97a7ccbe9611ae655ed33
```

```
%cd /kaggle/working/acm/RHAN_COMPLETE_V1_inspection/RHAN_COMPLETE_V2.1
W = "/kaggle/input/phijepa-vitb16/phijepa-vitb16-encoder.pth"
H = "54fdb74b375e02a8b73d32e22e7c0d963586c7f33e66d57a6ac4190c38ded192"
for seed in (7, 8, 9, 10):
    !python scripts/g12_readout_pilot.py --backbone phijepa --weights-file {W} --weights-sha256 {H} \
        --device cuda --rungs 80 --seed {seed} --out /kaggle/working/phijepa_seed{seed}.json
```

Reading the result:

- Phi-JEPA gives 196 patch tokens at 224 px and DINOv2 gives 256, so the comparison is not
  token-for-token.
- Compare against the DINOv2 run only if both used the same seeds, rungs and settings.
- The script exits with code 1 when a health check fails. The JSON is still written.
