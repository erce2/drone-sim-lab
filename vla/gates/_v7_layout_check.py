"""v7 layout sanity check -- no Isaac, torch only.

Pulls the two layout methods straight out of the env source (so it tests the
real code, not a copy), binds them to a stub object, and hammers the sampler.

Checks, over N scenes:
  1. coplanar      : all three gates share one x
  2. disjoint      : every pair of openings is separated by >= margin in y or z
                    (=> a point flying through the plane can be inside at most one)
  3. in-FOV        : every gate is inside the camera frustum at t=0
  4. ranges        : y, z stay inside the configured envelope
  5. acceptance    : how often a uniform draw already satisfies 2+3
  6. fallback      : how often the deterministic 2+1 fallback was needed

ASCII only.
"""
from __future__ import annotations

import argparse
import ast
import math
import types

import torch

SRC = "drone_gate_vla_env.py"


def load_methods(path: str):
    tree = ast.parse(open(path, encoding="utf-8").read())
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "DroneGateVLAEnv")
    fns = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    keep = [fns["_layout_valid"], fns["_sample_gate_layout"]]
    mod = ast.Module(body=keep, type_ignores=[])
    ns: dict = {"math": math, "torch": torch}
    exec(compile(mod, path, "exec"), ns)
    return ns["_layout_valid"], ns["_sample_gate_layout"]


class Cfg:
    num_gates = 3
    gate_half_width = 0.35
    gate_half_height = 0.275
    gate_layout_margin = 0.10
    gate_no_overlap = True
    gate_require_in_fov = True
    cam_fov_half_deg = 41.1
    gate_layout_tries = 64
    gate_x_min = 2.2
    gate_x_max = 4.2
    gate_y_range = 1.1
    gate_z_min = 0.4
    gate_z_max = 1.8
    start_xy_jitter = 0.3
    start_z_jitter = 0.2
    start_yaw_max = 0.21


class Stub:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--hw", type=float, default=None)
    ap.add_argument("--hh", type=float, default=None)
    args = ap.parse_args()

    cfg = Cfg()
    if args.hw:
        cfg.gate_half_width = args.hw
    if args.hh:
        cfg.gate_half_height = args.hh
    dev = torch.device("cpu")
    valid_fn, sample_fn = load_methods(args.src)
    stub = Stub(cfg, dev)
    stub._layout_valid = types.MethodType(valid_fn, stub)
    stub._sample_gate_layout = types.MethodType(sample_fn, stub)

    g = torch.Generator().manual_seed(7)
    n = args.n
    start = torch.stack([
        0.2 + (torch.rand(n, generator=g) * 2 - 1) * cfg.start_xy_jitter,
        (torch.rand(n, generator=g) * 2 - 1) * cfg.start_xy_jitter,
        0.58 + (torch.rand(n, generator=g) * 2 - 1) * cfg.start_z_jitter,
    ], dim=1)
    yaw = (torch.rand(n, generator=g) * 2 - 1) * cfg.start_yaw_max

    G = cfg.num_gates
    hw, hh, m = cfg.gate_half_width, cfg.gate_half_height, cfg.gate_layout_margin

    # ---- independent uniform draws: raw acceptance rate -------------------
    yu = (torch.rand(n, G, generator=g) * 2 - 1) * cfg.gate_y_range
    zu = cfg.gate_z_min + torch.rand(n, G, generator=g) * (cfg.gate_z_max - cfg.gate_z_min)
    xu = (cfg.gate_x_min + torch.rand(n, 1, generator=g)
          * (cfg.gate_x_max - cfg.gate_x_min)).expand(n, G)
    raw = stub._layout_valid(xu, yu, zu, start, yaw)
    print(f"[V] raw acceptance (uniform draw already valid) = {raw.float().mean()*100:5.2f}%")

    # ---- the sampler ------------------------------------------------------
    x, y, z = stub._sample_gate_layout(start, yaw)

    # 1 coplanar
    cop = bool((x[:, 0] == x[:, 1]).all() and (x[:, 2] == x[:, 1]).all())
    print(f"[V] 1 coplanar      : {'OK' if cop else 'FAIL'}  "
          f"x in [{x.min():.2f},{x.max():.2f}]")

    # 2 disjoint
    gap = []
    disj = torch.ones(n, dtype=torch.bool)
    for i in range(G):
        for j in range(i + 1, G):
            gy = (y[:, i] - y[:, j]).abs() - 2 * hw
            gz = (z[:, i] - z[:, j]).abs() - 2 * hh
            pair_ok = (gy >= m - 1e-6) | (gz >= m - 1e-6)
            disj &= pair_ok
            gap.append(torch.maximum(gy, gz))
    gap = torch.cat([t.view(1, -1) for t in gap], dim=0).min(dim=0).values
    print(f"[V] 2 disjoint      : {'OK' if bool(disj.all()) else 'FAIL'}  "
          f"min gap={gap.min():.3f} m (margin {m:.2f})  p1={torch.quantile(gap,0.01):.3f}")

    # 3 in FOV (recomputed independently)
    lim = math.tan(math.radians(cfg.cam_fov_half_deg))
    rx = x - start[:, 0:1]
    ry = y - start[:, 1:2]
    rz = z - start[:, 2:3]
    cy, sy = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    bx = cy * rx + sy * ry
    by = -sy * rx + cy * ry
    infov = ((bx > 0) & (by.abs() <= lim * bx) & (rz.abs() <= lim * bx))
    worst = torch.maximum((by.abs() / bx).max(dim=1).values,
                          (rz.abs() / bx).max(dim=1).values)
    wdeg = torch.atan(worst) * 180.0 / math.pi
    print(f"[V] 3 in-FOV        : {'OK' if bool(infov.all()) else 'FAIL'}  "
          f"worst bearing={wdeg.max():.1f} deg  p99={torch.quantile(wdeg,0.99):.1f} deg "
          f"(limit {cfg.cam_fov_half_deg})")

    # 4 ranges
    yok = bool((y.abs() <= cfg.gate_y_range + 1e-6).all())
    zok = bool((z >= cfg.gate_z_min - 1e-6).all() and (z <= cfg.gate_z_max + 1e-6).all())
    print(f"[V] 4 ranges        : {'OK' if (yok and zok) else 'FAIL'}  "
          f"y[{y.min():.2f},{y.max():.2f}]  z[{z.min():.2f},{z.max():.2f}]")

    # 5 fallback usage (the 2+1 layout has these exact coordinates)
    zlo = cfg.gate_z_min + hh
    zhi = zlo + 2 * hh + m
    yl, yr = -(hw + m / 2.0), +(hw + m / 2.0)
    slots = {(round(yl, 3), round(zlo, 3)), (round(yr, 3), round(zlo, 3)),
             (round(0.0, 3), round(zhi, 3))}
    hit = torch.zeros(n, dtype=torch.bool)
    for i in range(G):
        for (sy_, sz_) in slots:
            hit |= (y[:, i].round(decimals=3) == sy_) & (z[:, i].round(decimals=3) == sz_)
    print(f"[V] 6 fallback      : {int(hit.sum())} rows touched the fallback layout "
          f"({hit.float().mean()*100:.3f}%)")

    # 6 how random is it really: marginal spread of the target-independent slots
    print(f"[V] marginals       : y sd={y.std():.3f} (uniform would be "
          f"{cfg.gate_y_range/math.sqrt(3):.3f})  z sd={z.std():.3f} "
          f"(uniform {(cfg.gate_z_max-cfg.gate_z_min)/math.sqrt(12):.3f})")
    print("[V] DONE")


if __name__ == "__main__":
    main()