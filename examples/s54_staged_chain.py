#!/usr/bin/env python3
"""Fixed component schedules, complete draw coverage and paired post-only control (§54)."""

import argparse
import json
import random
import signal
import time
from pathlib import Path

import torch
from s36_mps_feasibility import GDN, ROOT, digest, native_prediction
from s37_recipe_isolation import save_json, sidecar
from s41_component_ablation import load_samples
from s47_joint_native import expand_training, verified
from s52_unified_train import build, image_l1, norm, real_eval
from s53_component_audit import measure, zero_output

from gyrorestore.unified import ACTIVE, native_field


def complete_order(size, epochs, seed):
    """Each pass visits every draw exactly once, rather than sampling one per content."""
    rng, result = random.Random(seed), []
    for _ in range(epochs):
        ids = list(range(size))
        rng.shuffle(ids)
        result.extend(ids)
    return result


def configure(model, stage, spec):
    """Explicitly disjoint parameter groups; frozen uncertainty never enters an optimizer."""
    model.requires_grad_(False)
    groups = []
    names = {"recipe": ("recipe",), "pma": ("pma",), "motion": ("recipe", "pma")}
    for name in names.get(stage, ()):
        module = getattr(model, name)
        module.requires_grad_(True)
        if name == "recipe":
            module.scale.requires_grad_(False)
        lr = spec[stage][f"{name}_lr"] if stage == "motion" else spec[stage]["lr"]
        groups.append(
            dict(name=name, params=[p for p in module.parameters() if p.requires_grad], lr=lr)
        )
    if stage == "post":
        model.post.refiner.requires_grad_(True)
        model.post.trust.requires_grad_(True)
        groups += [
            dict(
                name="refiner",
                params=list(model.post.refiner.parameters()),
                lr=spec[stage]["refiner_lr"],
            ),
            dict(name="trust", params=[model.post.trust], lr=spec[stage]["trust_lr"]),
        ]
    assert groups and len({id(p) for g in groups for p in g["params"]}) == sum(
        len(g["params"]) for g in groups
    )
    model.train()
    model.restorer.eval()
    return torch.optim.Adam(groups)


def label_loss(pred, item):
    return (pred[..., list(ACTIVE)] - item["recipe"].to(pred.device)[list(ACTIVE)]).square().mean()


def recipe_prediction(model, item):
    pred, _ = model.recipe.with_scale(
        *(item[k][None].to("mps") for k in ("inputs_h", "sigma_n", "gyro"))
    )
    return native_prediction(pred)[0]


def restored(model, item, field):
    field = field.cpu()
    return model.restorer(item["y"][None], field, field, 100)


@torch.no_grad()
def motion_probe(model, probes, stage, step, rows):
    model.eval()
    for split, items in probes.items():
        for item in items:
            field, pred, delta = model.motion(item)
            x = restored(model, item, field)
            rows.append(
                dict(
                    stage=stage,
                    step=step,
                    split=split,
                    case=int(item["case"]),
                    **measure(x, item),
                    cal=float(label_loss(pred, item)),
                    field_mae=float(
                        (field.cpu() - native_field(item, native_prediction(item["recipe"])))
                        .abs()
                        .mean()
                    ),
                    delta_max=float(delta.abs().max()),
                )
            )
    selected = [r for r in rows if r["stage"] == stage and r["step"] == step]
    print(
        "PROBE",
        stage,
        step,
        {s: sum(r["psnr"] for r in selected if r["split"] == s) / len(probes[s]) for s in probes},
        flush=True,
    )
    model.train()
    model.restorer.eval()


def checkpoint(model, opt, spec, path, stage, step, stream):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        dict(
            state_dict=state,
            protocol=spec,
            stage=stage,
            step=step,
            order=stream,
            optimizer=opt.state_dict() if opt else None,
            torch_rng=torch.get_rng_state(),
        ),
        path,
    )
    sidecar(path)


@torch.no_grad()
def cache_post(model, items, path):
    path.mkdir()
    model.eval()
    for i, item in enumerate(items):
        result = model(item)
        dest = path / f"{i}.pt"
        torch.save({k: result[k].cpu() for k in ("restored", "denoised")}, dest)
        sidecar(dest)
        if i % 100 == 0:
            print("CACHE", path.name, i, flush=True)


def post_forward(model, item, path):
    cached = verified(path)
    x, d = (cached[k].to("mps") for k in ("restored", "denoised"))
    z = x + model.post.trust.clamp(0, 1) * (d - x)
    return dict(restored=x, blended=z, final=model.post.refiner(z))


@torch.no_grad()
def post_probe(model, probes, cache, arm, step, rows):
    model.eval()
    for split, entries in probes.items():
        for index, item in entries:
            result = post_forward(model, item, cache[split] / f"{index}.pt")
            for stage, x in result.items():
                rows.append(
                    dict(
                        arm=arm,
                        step=step,
                        split=split,
                        stage=stage,
                        case=int(item["case"]),
                        **measure(x, item),
                    )
                )
    print("POST_PROBE", arm, step, "trust", float(model.post.trust), flush=True)
    model.train()
    model.restorer.eval()


def update(loss, opt, clip):
    assert torch.isfinite(loss)
    loss.backward()
    norms = {g["name"]: norm(g["params"]) for g in opt.param_groups}
    for group in opt.param_groups:
        assert torch.isfinite(torch.nn.utils.clip_grad_norm_(group["params"], clip))
    opt.step()
    return norms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("§54 cap")))
    signal.alarm(5400)
    start = time.perf_counter()
    spec = json.loads(Path("reports/s54-preregistration.json").read_text())
    save_json(args.out / "protocol.json", spec)
    for source_file in (Path(__file__), Path("src/gyrorestore/unified.py")):
        target = args.out / source_file.name
        target.write_bytes(source_file.read_bytes())
        sidecar(target)
    source = ROOT / "benchmarks/s45-broader-pilot-canonical"
    selection = json.loads((source / "selection.json").read_text())
    train = load_samples(ROOT / "benchmarks/s40-multi-corruption")["multi"]
    for c in selection["added"]:
        train.extend(verified(source / f"case-{c}.pt"))
    if args.smoke:
        train = train[:2]
    else:
        save_json(args.out / "additional_training.json", expand_training(train, selection))
        assert len(train) == 421 and len({int(it["case"]) for it in train}) == 229
    dev = [verified(source / f"case-{c}.pt")[0] for c in spec["development"]]
    if args.smoke:
        dev = dev[:1]
    assert not {int(it["case"]) for it in train} & set(spec["development"])
    indices = list(range(0, len(train), max(1, len(train) // 8)))[:8]
    fit = [train[i] for i in indices]
    save_json(
        args.out / "fit_probe.json", [dict(index=i, case=int(train[i]["case"])) for i in indices]
    )
    model = build()
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    motion_rows, post_rows, steps = [], [], []
    probes = dict(fit=fit, development=dev)
    model.eval()
    with torch.no_grad():
        identity = model(dev[0])
        assert torch.equal(identity["final"].cpu(), identity["restored"].cpu())
        assert torch.equal(identity["field"], native_field(dev[0], torch.zeros(10)))
    motion_probe(model, probes, "published", 0, motion_rows)
    for stage in ("recipe", "pma", "motion"):
        opt = configure(model, stage, spec["training"])
        stream = complete_order(
            len(train), 1 if args.smoke else spec["training"][stage]["epochs"], spec["seed"]
        )
        save_json(args.out / f"{stage}_order.json", stream)
        motion_probe(model, probes, stage, 0, motion_rows)
        with (args.out / f"{stage}_steps.jsonl").open("w") as log:
            for step, index in enumerate(stream, 1):
                item = train[index]
                opt.zero_grad(set_to_none=True)
                if stage == "recipe":
                    loss = label_loss(recipe_prediction(model, item), item)
                    parts = dict(cal=float(loss.detach()))
                else:
                    field, pred, _ = model.motion(item)
                    field_loss = (
                        (field.cpu() - native_field(item, native_prediction(item["recipe"])))
                        .abs()
                        .mean()
                        .to("mps")
                    )
                    loss = field_loss
                    parts = dict(field=float(field_loss.detach()))
                    if stage == "motion":
                        img = image_l1(restored(model, item, field), item).to("mps")
                        if step == 2:
                            gate = {}
                            for group in opt.param_groups:
                                grads = torch.autograd.grad(
                                    img, group["params"], retain_graph=True, allow_unused=True
                                )
                                gate[group["name"]] = float(
                                    sum(
                                        g.square().sum().cpu() for g in grads if g is not None
                                    ).sqrt()
                                )
                                assert gate[group["name"]] > 0
                            save_json(args.out / "image_gradient_gate.json", gate)
                        cal = label_loss(pred, item)
                        loss = (
                            img
                            + spec["training"][stage]["field_weight"] * field_loss
                            + spec["training"][stage]["cal_weight"] * cal
                        )
                        parts |= dict(image=float(img.detach()), cal=float(cal.detach()))
                norms = update(loss, opt, spec["training"]["clip"])
                row = dict(
                    stage=stage,
                    step=step,
                    index=index,
                    case=int(item["case"]),
                    loss=float(loss.detach()),
                    norms=norms,
                    **parts,
                )
                log.write(json.dumps(row) + "\n")
                log.flush()
                if step % 50 == 0 or step == len(stream):
                    print("TRAIN", row, flush=True)
                if step % len(train) == 0 or (stage == "motion" and step == 210):
                    motion_probe(model, probes, stage, step, motion_rows)
                    save_json(args.out / "motion_probes.json", motion_rows)
                    checkpoint(
                        model, opt, spec, args.out / f"{stage}_{step}.pt", stage, step, stream
                    )
        sidecar(args.out / f"{stage}_steps.jsonl")
        steps.append(dict(stage=stage, steps=len(stream)))
    learned = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert all(
        torch.equal(v, learned[k])
        for k, v in initial.items()
        if k.startswith(("restorer.", "post.", "recipe.scale."))
    )
    probe_entries = dict(fit=[(i, train[i]) for i in indices], development=list(enumerate(dev)))
    endpoint_states = {}
    for arm in spec["arms"]:
        # Identical fresh post initialization, published frozen backbone, independently fit post.
        model.load_state_dict(learned if arm == "full" else initial)
        model.requires_grad_(False)
        cache = dict(fit=args.out / f"{arm}_train_cache", development=args.out / f"{arm}_dev_cache")
        cache_post(model, train, cache["fit"])
        cache_post(model, dev, cache["development"])
        opt = configure(model, "post", spec["training"])
        stream = complete_order(
            len(train), 1 if args.smoke else spec["training"]["post"]["epochs"], spec["seed"] + 1
        )
        save_json(args.out / f"{arm}_order.json", stream)
        post_probe(model, probe_entries, cache, arm, 0, post_rows)
        with (args.out / f"{arm}_steps.jsonl").open("w") as log:
            for step, index in enumerate(stream, 1):
                opt.zero_grad(set_to_none=True)
                result = post_forward(model, train[index], cache["fit"] / f"{index}.pt")
                loss = image_l1(result["final"], train[index])
                norms = update(loss, opt, spec["training"]["clip"])
                with torch.no_grad():
                    model.post.trust.clamp_(0, 1)
                row = dict(
                    step=step,
                    index=index,
                    loss=float(loss.detach()),
                    trust=float(model.post.trust.detach()),
                    norms=norms,
                )
                log.write(json.dumps(row) + "\n")
                log.flush()
                if step % 100 == 0 or step == len(stream):
                    print("POST", arm, row, flush=True)
                if step % len(train) == 0:
                    post_probe(model, probe_entries, cache, arm, step, post_rows)
                    save_json(args.out / "post_probes.json", post_rows)
                    checkpoint(model, opt, spec, args.out / f"{arm}_{step}.pt", arm, step, stream)
        sidecar(args.out / f"{arm}_steps.jsonl")
        path = args.out / f"{arm}_{len(stream)}.pt"
        model.load_state_dict(verified(path)["state_dict"])
        current = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        reference = learned if arm == "full" else initial
        assert all(
            torch.equal(v, current[k])
            for k, v in reference.items()
            if not k.startswith("post.refiner.") and k != "post.trust"
        )
        # Cached training path must reproduce actual complete-chain inference after reload.
        model.eval()
        with torch.no_grad():
            actual = model(dev[0])["final"]
            cached = post_forward(model, dev[0], cache["development"] / "0.pt")["final"]
            assert torch.equal(actual, cached)
        endpoint_states[arm] = dict(
            path=str(path),
            sha256=digest(path),
            trust=float(model.post.trust.detach()),
            reload_exact=True,
        )
        if not args.smoke:
            save_json(args.out / f"{arm}_real.json", real_eval(model, spec, arm, args.out))
        if arm == "full":
            ablations = []
            with torch.no_grad():
                for name, layer in (
                    ("recipe_off", model.recipe.out),
                    ("pma_off", model.pma.residual[-1]),
                ):
                    with zero_output(layer):
                        for item in dev:
                            ablations.append(
                                dict(
                                    arm=name,
                                    case=int(item["case"]),
                                    **measure(model(item)["final"], item),
                                )
                            )
            save_json(args.out / "ablations.json", ablations)
    save_json(
        args.out / "status.json",
        dict(
            complete=True,
            smoke=args.smoke,
            seconds=time.perf_counter() - start,
            frozen_gdn_sha256=digest(GDN),
            frozen_tensors_unchanged=True,
            endpoints=endpoint_states,
            stages=steps,
        ),
    )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
