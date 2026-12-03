"""
STEP 6b: hand-object contact refinement (simplified EasyHOI-style optimization).

Optimizes one relative 3D offset d per frame between hand and object (finger pose, hand
shape and object rotation stay fixed). Neither depth source is known to be the right one,
so the correction is shared: the hand moves by +w*d and the object by -(1-w)*d
(--hand-share w, default 0.5), and |d| is bounded by --max-offset with a tanh. Minimizes
  * penetration : the deepest hand vertex should not be more than --pen-tol mm inside
                  the object (a band on the soft-min signed distance; with a fixed finger
                  pose, a wrapping grasp cannot be made penetration-free by translation,
                  so only the excess is penalized and the hand is not pushed away),
  * contact     : in frames where the SAM3 hand and object masks touch, the closest
                  hand vertex should be within 1 mm of the surface,
  * 2D drift    : pixel motion of the wrist and of the object centroid projections
                  (keeps the image alignment; offsets go mostly along the depth),
  * smoothness  : offset change between consecutive frames.
The object signed distance field is precomputed on a 2 mm grid in the object frame.

Reads and rewrites results/<video>.json (MANO transl/vertices/joints recomputed with the
course MANO), summary in outputs/export/<video>_contact.json.
Run with .venv-fpose (torch + open3d + smplx):
  .venv-fpose/bin/python main/refine_contact.py --video easy_02
"""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np

if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec
for _n, _v in {"bool": bool, "int": int, "float": float, "complex": complex,
               "object": object, "unicode": str, "str": str}.items():
    if _n not in np.__dict__:
        setattr(np, _n, _v)

import open3d as o3d  # noqa: E402
import smplx  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fnn  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEV = "cuda"


def rot6d_to_R(x):
    a1, a2 = x[:, :3], x[:, 3:]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], 1)


def sdf_grid(mesh, voxel=0.002, margin=0.03):
    lo = mesh.bounds[0] - margin
    hi = mesh.bounds[1] + margin
    axes = [np.arange(lo[i], hi[i] + voxel, voxel) for i in range(3)]
    Z, Y, X = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")  # (D,H,W) for grid_sample
    pts = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))))
    sd = scene.compute_signed_distance(o3d.core.Tensor(pts)).numpy().reshape(Z.shape)
    lo_t = torch.tensor([axes[0][0], axes[1][0], axes[2][0]], device=DEV, dtype=torch.float32)
    hi_t = torch.tensor([axes[0][-1], axes[1][-1], axes[2][-1]], device=DEV, dtype=torch.float32)
    return torch.tensor(sd, device=DEV)[None, None], lo_t, hi_t


def query_sdf(grid, lo, hi, P):
    """P (F,N,3) object frame -> signed distance (F,N), trilinear; outside grid: clamped."""
    g = (P - lo) / (hi - lo) * 2 - 1
    out = Fnn.grid_sample(grid.expand(len(P), -1, -1, -1, -1), g[:, :, None, None, :],
                          mode="bilinear", padding_mode="border", align_corners=True)
    return out[:, 0, :, 0, 0]


def contact_frames(video, F, px=5):
    c = np.zeros(F, bool)
    for t in range(F):
        om = np.array(Image.open(ROOT / "outputs" / "sam3_tracking" / video / f"mask_{t:06d}.png")) > 0
        hm = np.array(Image.open(ROOT / "outputs" / "sam3_hand" / video / f"mask_{t:06d}.png")) > 0
        c[t] = om.any() and hm.any() and (ndimage.binary_dilation(hm, iterations=px) & om).any()
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="easy_02")
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--w-pen", type=float, default=1.0)
    p.add_argument("--w-contact", type=float, default=1.0)
    p.add_argument("--w-2d", type=float, default=2.0)
    p.add_argument("--w-smooth", type=float, default=5.0)
    p.add_argument("--w-reg", type=float, default=0.1)
    p.add_argument("--pen-tol", type=float, default=2.0, help="mm")
    p.add_argument("--hand-share", type=float, default=0.5)
    p.add_argument("--max-offset", type=float, default=0.03, help="m")
    a = p.parse_args()
    vid = a.video

    res_json = ROOT / "results" / f"{vid}.json"
    d = json.load(open(res_json))
    mesh = trimesh.load(ROOT / "results" / d["object"]["mesh"], force="mesh")
    F = d["num_frames"]
    K = torch.tensor(d["intrinsics"], device=DEV, dtype=torch.float32)
    V0 = torch.tensor(d["mano"]["vertices"], device=DEV, dtype=torch.float32)  # (F,778,3) m
    W0 = torch.tensor(d["mano"]["joints"], device=DEV, dtype=torch.float32)[:, 0]  # wrist
    R = torch.tensor(rot6d_to_R(np.array(d["object"]["rot6d"])), device=DEV, dtype=torch.float32)
    T = torch.tensor(d["object"]["transl"], device=DEV, dtype=torch.float32)

    grid, lo, hi = sdf_grid(mesh)
    contact = torch.tensor(contact_frames(vid, F), device=DEV)

    def sdf_mm(delta_m):
        Xo = torch.einsum("fij,fnj->fni", R.transpose(1, 2), V0 + delta_m[:, None] - T[:, None])
        return query_sdf(grid, lo, hi, Xo) * 1000

    def proj(X):
        return X[:, :2] / X[:, 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]

    with torch.no_grad():
        sd_before = sdf_mm(torch.zeros(F, 3, device=DEV))

    u = torch.zeros(F, 3, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([u], lr=2e-2)
    uv0, uvo0 = proj(W0), proj(T)
    w = a.hand_share
    tau = 1.0  # mm, soft-min temperature

    def offset(u):
        n = u.norm(dim=1, keepdim=True).clamp_min(1e-9)
        return a.max_offset * torch.tanh(n) * u / n  # meters, |d| < max_offset

    for it in range(a.iters):
        delta = offset(u)
        sd = sdf_mm(delta)
        softmin = -tau * torch.logsumexp(-sd / tau, dim=1)                   # ~ min sd, mm
        l_pen = Fnn.relu(-softmin - a.pen_tol) ** 2
        l_con = torch.where(contact, Fnn.relu(softmin - 1.0) ** 2, torch.zeros_like(softmin))
        l_2d = (w * ((proj(W0 + w * delta) - uv0) ** 2).sum(1)
                + (1 - w) * ((proj(T - (1 - w) * delta) - uvo0) ** 2).sum(1))   # px^2
        dmm = delta * 1000
        l_smooth = ((dmm[1:] - dmm[:-1]) ** 2).sum(1)
        l_reg = (dmm ** 2).sum(1)
        loss = (a.w_pen * l_pen.mean() + a.w_contact * l_con.mean() + a.w_2d * l_2d.mean()
                + a.w_smooth * l_smooth.mean() + a.w_reg * l_reg.mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 0 or it == a.iters - 1:
            print(f"it {it:4d} loss {loss.item():.2f} pen {l_pen.mean().item():.2f} con {l_con.mean().item():.2f} "
                  f"2d {l_2d.mean().item():.2f}px2 |delta| {dmm.norm(dim=1).mean().item():.1f}mm", flush=True)

    with torch.no_grad():
        delta = offset(u)
        sd_after = sdf_mm(delta)

    # rewrite hand (course MANO forward pass, README §5.1.1) and object translation
    dn = delta.cpu().numpy()
    transl = np.array(d["mano"]["transl"]) + w * dn
    d["object"]["transl"] = np.round(np.array(d["object"]["transl"]) - (1 - w) * dn, 5).tolist()
    mano = smplx.MANO(str(ROOT / "mano_models"), is_rhand=True, use_pca=False, flat_hand_mean=True)
    pose = torch.tensor(d["mano"]["pose"], dtype=torch.float32)
    out = mano(global_orient=pose[:, :3], hand_pose=pose[:, 3:],
               betas=torch.tensor(d["mano"]["betas"], dtype=torch.float32)[None].expand(F, -1),
               transl=torch.tensor(transl, dtype=torch.float32))
    r = lambda x: np.round(np.asarray(x, dtype=np.float64), 5).tolist()  # noqa: E731
    d["mano"]["transl"] = r(transl)
    d["mano"]["vertices"] = r(out.vertices.detach().numpy())
    d["mano"]["joints"] = r(out.joints.detach().numpy())
    with open(res_json, "w") as f:
        json.dump(d, f, separators=(",", ":"), allow_nan=False)

    def stats(sd):
        mn = sd.min(1).values.cpu().numpy()
        c = contact.cpu().numpy()
        return {"pen_gt5mm": float(np.mean(mn < -5)), "pen_median_mm": float(np.median(np.maximum(-mn, 0))),
                "contact_frames_within_5mm": float(np.mean(np.abs(mn[c]) < 5)) if c.any() else None,
                "noncontact_frames_touching": float(np.mean(mn[~c] < 5)) if (~c).any() else None}

    dm = delta.cpu().numpy() * 1000
    summary = {"before": stats(sd_before), "after": stats(sd_after),
               "contact_frame_ratio": float(contact.float().mean()),
               "delta_mm_mean": float(np.linalg.norm(dm, axis=1).mean()),
               "delta_mm_max": float(np.linalg.norm(dm, axis=1).max()),
               "delta_mm_per_frame": np.round(dm, 2).tolist()}
    (ROOT / "outputs" / "export").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "export" / f"{vid}_contact.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "delta_mm_per_frame"}, indent=2))


if __name__ == "__main__":
    main()
