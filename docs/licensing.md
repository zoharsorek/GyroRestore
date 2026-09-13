# Asset provenance and reuse

Checked 2026-09-12; baseline license evidence refreshed 2026-09-13. The original foundation was written independently. Protocol 003 now adds attributed adaptations of DPIR's DRUNet architecture and noise schedule. Their MIT notice ships in source and wheel distributions under `THIRD_PARTY_NOTICES/DPIR.txt`. No external pretrained weights, images, or gyro recordings are bundled. NumPy and PyTorch retain their own licenses and notices.

DPIR source is pinned to `15bca3fcc1f3cc51a1f99ccf027691e278c19354`. `drunet.py` specializes upstream `UNetRes` and residual blocks to the released architecture; `pnp.py` adapts the default logarithmic schedule. Its spatial data solve and inference padding differ from the original and are labeled accordingly. Cite Zhang et al., *Plug-and-Play Image Restoration with Deep Denoiser Prior*.

The grayscale checkpoint was obtained from the author's [KAIR v1.0 release](https://github.com/cszn/KAIR/releases/tag/v1.0), asset `drunet_gray.pth`, SHA256 `e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4`. The working reuse basis is the author's MIT-licensed KAIR/DPIR release with no separately stated asset restriction located in the inspected release material. This is an explicit interpretation of the release context, not a separately issued checkpoint license. Weights stay local; the loader requires the declared hash and uses weights-only loading. No benchmark eligibility is inferred from this permission record.

| External asset | Inspected status | Use here |
| --- | --- | --- |
| [GyroDeblurNet](https://github.com/hmyang0727/GyroDeblurNet) code | No explicit repository license found, including for the motion-field generator. | Literature reference only. |
| GyroDeblurNet data and weights | Public download links; explicit terms unresolved in inspected public materials. Archives not audited internally. | Not downloaded or used. |
| [GyroDVD dataset](https://github.com/rimchang/GyroDVD#license) | Explicit CC BY 4.0 statement. | Candidate later dataset; not used by the procedural demonstration. |
| GyroDVD code and weights | Dataset license does not establish code/weight permissions. | Not imported or used. |
| [NAFNet code](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/LICENSE) | MIT notice and BasicSR Apache 2.0 terms in the license file. Preserve applicable component notices; inspect weights separately. | Planned image-only baseline; not imported. |
| [AdaRevD code](https://github.com/INVOKERer/AdaRevD/blob/6ddc37fcce84467dd4d00d601f4b147397f3ec8e/LICENSE.md) | Academic Public License permits noncommercial research and requires the same license when redistributing covered code. Weights and dependencies need separate checks. | Optional isolated baseline; not incorporated into the rights-reserved package. |
| [EVSSM code](https://github.com/kkkls/EVSSM/blob/5098a5276640694a39a941119f9e8bcc3ece9fb0/license) | MIT notice present. Dependencies and weights still need asset-level review. | Optional isolated baseline; not imported. |
| [RealBlur dataset](https://github.com/rimchang/RealBlur#license), [RSBlur dataset](https://github.com/rimchang/RSBlur#license) | Both repositories explicitly state CC BY 4.0 for their datasets; this is not a blanket license for accompanying code or weights. | Candidate image-only/realism data; not downloaded. |

The gyro repositories were inspected at `hmyang0727/GyroDeblurNet@ff8beec5d0af6e8e132bbff1db19ce46247ce869` and `rimchang/GyroDVD@67f0e95fe733f2c6ca03c3c87e8a34633aee4440`. No repository-level code grant was found in the inspected material. Archive-internal data/weight terms remain unverified. Record the actual asset grant before running or adapting a baseline.

The published mathematics informs the research design with citation; permission to copy a particular code implementation is a separate issue. The historical `version_0` directory has unresolved source provenance and stays outside version control. A file's local presence does not establish reuse rights.

Before adding an external asset, record its exact revision, license text, permitted scope, and attribution in this document. Do not infer a code license from a paper's citation request or a dataset's license. No author has been contacted by this work.

Original code remains rights-reserved until the owner chooses a distribution license. This is not an open-source release merely because it has a repository.
