# Asset provenance and reuse

Checked 2026-09-12. The production implementation and test fixtures were written independently for this project. No restoration repository was copied or translated; no external pretrained weights, images, or gyro recordings are bundled. NumPy and PyTorch are installed dependencies and retain their own licenses and notices.

| External asset | Inspected status | Use here |
| --- | --- | --- |
| [GyroDeblurNet](https://github.com/hmyang0727/GyroDeblurNet) code | No explicit repository license found, including for the motion-field generator. | Literature reference only. |
| GyroDeblurNet data and weights | Public download links; explicit terms unresolved in inspected public materials. Archives not audited internally. | Not downloaded or used. |
| [GyroDVD dataset](https://github.com/rimchang/GyroDVD#license) | Explicit CC BY 4.0 statement. | Candidate later dataset; not used by the procedural demonstration. |
| GyroDVD code and weights | Dataset license does not establish code/weight permissions. | Not imported or used. |

The published mathematics informs the research design with citation; permission to copy a particular code implementation is a separate issue. The historical `version_0` directory has unresolved source provenance and stays outside version control. A file's local presence does not establish reuse rights.

Before adding an external asset, record its exact revision, license text, permitted scope, and attribution in this document. Do not infer a code license from a paper's citation request or a dataset's license. No author has been contacted by this work.

Original code remains rights-reserved until the owner chooses a distribution license. This is not an open-source release merely because it has a repository.
