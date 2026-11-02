# Asset provenance and reuse

Checked 2026-09-12; baseline license evidence refreshed 2026-09-13. The original foundation was written independently. Protocol 003 now adds attributed adaptations of DPIR's DRUNet architecture and noise schedule. Their MIT notice ships in source and wheel distributions under `THIRD_PARTY_NOTICES/DPIR.txt`. No external pretrained weights, images, or gyro recordings are bundled. NumPy and PyTorch retain their own licenses and notices.

DPIR source is pinned to `15bca3fcc1f3cc51a1f99ccf027691e278c19354`. `drunet.py` specializes upstream `UNetRes` and residual blocks to the released architecture; `pnp.py` adapts the default logarithmic schedule. Its spatial data solve and inference padding differ from the original and are labeled accordingly. Cite Zhang et al., *Plug-and-Play Image Restoration with Deep Denoiser Prior*.

The grayscale checkpoint was obtained from the author's [KAIR v1.0 release](https://github.com/cszn/KAIR/releases/tag/v1.0), asset `drunet_gray.pth`, SHA256 `e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4`. The working reuse basis is the author's MIT-licensed KAIR/DPIR release with no separately stated asset restriction located in the inspected release material. This is an explicit interpretation of the release context, not a separately issued checkpoint license. Weights stay local; the loader requires the declared hash and uses weights-only loading. No benchmark eligibility is inferred from this permission record.

| External asset | Inspected status | Use here |
| --- | --- | --- |
| [GyroDeblurNet](https://github.com/hmyang0727/GyroDeblurNet) code | No explicit repository license found, including for the motion-field generator. | Verbatim source integration with preserved notices; no grant invented. |
| GyroDeblurNet data and weights | Public download links; explicit terms unresolved in inspected public materials. Archives not audited internally. | Published checkpoint and one official test sample used locally; not bundled. |
| [GyroDVD dataset](https://github.com/rimchang/GyroDVD#license) | Explicit CC BY 4.0 statement. | Candidate later dataset; not used by the procedural demonstration. |
| GyroDVD code and weights | Dataset license does not establish code/weight permissions. | Not imported or used. |
| [NAFNet code](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/LICENSE) | MIT notice and BasicSR Apache 2.0 terms in the license file. Preserve applicable component notices; inspect weights separately. | Planned image-only baseline; not imported. |
| [Restormer code and Gaussian colour denoising weights](https://github.com/swz30/Restormer/blob/68dc6ac472db26f16361150cb7a96a1bc87da93f/LICENSE.md) | MIT licence text in LICENSE.md at the pinned commit (checked 13 Oct 2026). Weights from the authors' v1.0 GitHub release. Same research-use basis as DRUNet's weights (trained on public denoising sets incl. DIV2K). | `_vendor/restormer/`: architecture adapted (einops replaced by reshape), recorded with hashes in ORIGIN.json, MIT text alongside. Frozen prior for the denoiser-swap test only. Cite Zamir et al., CVPR 2022. |
| [AdaRevD code](https://github.com/INVOKERer/AdaRevD/blob/6ddc37fcce84467dd4d00d601f4b147397f3ec8e/LICENSE.md) | Academic Public License permits noncommercial research and requires the same license when redistributing covered code. Weights and dependencies need separate checks. | Optional isolated baseline; not incorporated into the rights-reserved package. |
| [EVSSM code](https://github.com/kkkls/EVSSM/blob/5098a5276640694a39a941119f9e8bcc3ece9fb0/license) | MIT notice present. Dependencies and weights still need asset-level review. | Optional isolated baseline; not imported. |
| [RealBlur dataset](https://github.com/rimchang/RealBlur#license), [RSBlur dataset](https://github.com/rimchang/RSBlur#license) | Both repositories explicitly state CC BY 4.0 for their datasets; this is not a blanket license for accompanying code or weights. | Candidate image-only/realism data; not downloaded. |

The gyro repositories were inspected at `hmyang0727/GyroDeblurNet@ff8beec5d0af6e8e132bbff1db19ce46247ce869` and `rimchang/GyroDVD@67f0e95fe733f2c6ca03c3c87e8a34633aee4440`. No repository-level code grant was found in the inspected material. Archive-internal data/weight terms remain unverified. The user explicitly authorized this academic integration. Record absent terms accurately rather than treating public availability as a license grant.

The published mathematics informs the research design with citation; permission to copy a particular code implementation is a separate issue. The historical `version_0` directory has unresolved source provenance and stays outside version control. A file's local presence does not establish reuse rights.

For each external asset, record its exact revision, any available terms, intended use and attribution in this document. Do not infer a code license from a paper's citation request or a dataset's license. No author has been contacted by this work.

Original code remains rights-reserved until the owner chooses a distribution license. This is not an open-source release merely because it has a repository.

Protocol 005 adds verbatim GyroDeblurNet source with `THIRD_PARTY_NOTICES/GyroDeblurNet.txt` and an `ORIGIN.json` per-file hash manifest. The official checkpoint hash is `2583f2069cd0c0b0e66268b0b7200180c14a32f930a41094160a7c01e8440283`. The one-image acquisition is recorded in `reports/gyrodeblurnet-official-smoke.json`; the public dataset folder was readable, and no separate terms were obtained from the three downloaded PNG/NPY files. Full archive terms remain unverified. This records the actual reuse without asserting a default academic license.

Protocol 007 adds the original IRCNN architecture, helpers and reference restoration script
from the same pinned DPIR revision, byte for byte. `src/gyrorestore/_vendor/ircnn/ORIGIN.json`
records every file hash, and the complete original MIT license ships alongside them.
Cite Zhang et al., *Learning Deep CNN Denoiser Prior for Image Restoration*, CVPR 2017.
The [author release](https://github.com/cszn/KAIR/releases/download/v1.0/ircnn_gray.pth)
provides the grayscale bank, SHA256
`a5fb2ea80cf97d84cd539a6c576033c8daaaaee4a9dbf3e6aa9b6c4fcaf68dcf`.
Its reuse basis is the same release-context interpretation recorded for DRUNet; the bank
stays external. Our differentiable spatial solver and eight learned scalar penalties are
separate first-party adaptations; neither is presented as unchanged upstream code.

On 10 October 2026 the user decided to build a new research method that starts from the
official GyroDeblurNet checkpoint's output (002 Amendment 2, B3). This extends the academic
integration authorization above to derived research use of the weights; their explicit terms
remain unverified, and the weights are not redistributed.

Downloads of 10 October 2026, correcting the wording of commit `449db0b`, which recorded them
as complete while they were still running:

- `GyroVD_Real.tar.gz` from `huggingface.co/datasets/rimchang/GyroDVD` at revision
  `874aec86a97efea6bfc4346af80ff799b1f23dbf`, CC BY 4.0. Complete at 10:33; SHA-256
  `f9c60b4f2d535ad068bbec2bb416f6f0eb72d98b2a3e828dd489491cb5280dee`, equal to the
  published LFS hash.
- `GyroVD_Syn_val.tar.gz`, same revision. Download complete at 11:33, size 32,997,262,446
  bytes (equal to the published size). SHA-256
  `1dc73ec677047646de5bb6bf9bdde386b33b6e0139cd3bcd2ba0316b99ab0465`, verified at 12:25,
  equal to the published LFS hash.
- GyroBlur-Real, from the authors' public Google Drive folder. Automated download stopped at
  11 of 99 scenes; on 11 October 2026 the user downloaded the full folder in a browser
  (2 zips; all 99 scenes, 405 files, every file equal to its zip CRC).
  Its terms remain unverified, as for GyroBlur-Synth.

On 10 October 2026 the colour DRUNet checkpoint was obtained from the same
[KAIR v1.0 release](https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth),
asset `drunet_color.pth`, SHA-256
`479abe3c5327dfd10ff54a80ec7d4098ca80752a5c9492cdff31cee430bec4b4`. Its reuse basis is the
release-context interpretation recorded above for `drunet_gray.pth`. It stays external and is
loaded weights-only through the hash-checked `load_drunet` (`COLOR_CHECKPOINT_SHA256`).

M0 (`unrolled.py`, 002 Amendment 2 part 4) is a first-party implementation of DPIR's
half-quadratic splitting made trainable. No DMBSR or deepinv code is used; DMBSR's code has
no license and is cited, not copied.

`src/gyrorestore/_vendor/psistar/` holds the Set Transformer blocks (MAB, SAB, ISAB, PMA) and the seeded Gaussian Fourier features from the private `maverick-ai-inc/psistar` research tree, revision `ee08320f09ae4cec9b26fb1b2174c0a946dca53c`. The user holds the rights to reuse this code (user, 2 Nov 2026). It is not under an open-source licence, so check before redistributing the repository publicly. The files are verbatim except for import paths, with hashes in `ORIGIN.json`. Method citation: Lee et al., ICML 2019.
