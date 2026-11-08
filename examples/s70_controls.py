"""Monitor-only real-development scope and one-stage extraction invariant."""

from gyrorestore.pnp import schedule


def monitor_ids(splits):
    ids = splits["monitor"]
    if len(ids) != 20 or len(set(ids)) != 20:
        raise ValueError("expected20 unique monitor scenes")
    if set(ids) & (set(splits["sealed"]) | set(splits["calibration"])):
        raise ValueError("monitor overlaps protected/calibration split")
    return list(ids)


def stage_one_matches(sigma):
    rho1, sigma1 = schedule(sigma, 1, 49 / 255)
    rho8, sigma8 = schedule(sigma, 8, 49 / 255)
    return bool(rho1[0] == rho8[0] and sigma1[0] == sigma8[0])
