"""019 §16 local smoke (engineering, bug-fix-only): 20% of train, 20 epochs, monitor every 5."""

from ml_collections import ConfigDict

from gyrorestore.training.configs.refiner_phase1 import get_config as phase1

SSD = "/Volumes/PortableSSD/Zohar Research/benchmarks/s16-smoke"


def get_config() -> ConfigDict:
    cfg = phase1()
    cfg.require_prefix = "/Volumes/PortableSSD"  # auditor: all smoke caches on the SSD
    cfg.training.epochs = 20  # max_steps = 20 x steps per epoch; the cosine spans it
    cfg.training.workers = 0
    cfg.data = ConfigDict({"cache": f"{SSD}/cache", "persist": f"{SSD}/ckpt"})
    cfg.export.out = f"{SSD}/out"
    cfg.monitor = ConfigDict(
        {
            "every_n_epochs": 5,
            "s_cache": f"{SSD}/monitor_s50.pt",
            "r_cache": f"{SSD}/monitor_r20.pt",
        }
    )
    return cfg
