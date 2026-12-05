"""
Post-optimization of the feed-forward hand (HaPTIC) and object (FoundationPose) trajectories.

Three stages, one set of weights/iterations for every video (see DEFAULTS):

  Stage 1  object   variables: per-frame rotation offset (axis-angle) + translation offset
                    losses   : silhouette soft-IoU vs SAM3 object mask (hand pixels ignored),
                               translation/rotation acceleration, prior to FoundationPose
  Stage 2  hand     variables: per-frame translation, global orientation, finger pose offsets
                    losses   : silhouette soft-IoU vs SAM3 hand mask (object pixels ignored),
                               joint acceleration, prior to HaPTIC (finger pose, orientation)
  Stage 3  joint    variables: hand translation + finger pose, object depth along its camera ray
                    losses   : penetration band + multi-point contact (mean distance of the
                               --contact-k closest hand vertices; object SDF), depth ordering
                               (where the SAM3 hand mask overlaps the rendered object the hand
                               must be in front of it, and vice versa), all stage 1/2 terms

Silhouettes are rendered differentiably with nvdiffrast in the fixed OpenCV camera (K from
MoGe-2). Contact frames: SAM3 hand and object masks touch (5 px). Object SDF: 2 mm grid.

Input : outputs/haptic/<v>/hand.npz, outputs/fpose/<v>/poses.npy, metric mesh, masks, K
Output: results/<v>.json + results/<v>.glb (README §5), outputs/optim/<v>/report.json
Run with .venv-fpose:
  .venv-fpose/bin/python main/optimize_hoi.py --video easy_02 --mesh-frame 170
"""

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np

if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec
for _n, _v in {"bool": bool, "int": int, "float": float, "complex": complex,
               "object": object, "unicode": str, "str": str}.items():
    if _n not in np.__dict__:
        setattr(np, _n, _v)

import nvdiffrast.torch as dr  # noqa: E402
import open3d as o3d  # noqa: E402
import smplx  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fnn  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEV = "cuda"
TIPS = [745, 317, 444, 556, 673]  # MANO fingertip vertices: thumb, index, middle, ring, pinky

DEFAULTS = dict(
    iters=300, batch=32, lr=5e-3, seed=0,
    # stage 1 (object)
    o_sil=1.0, o_acc_t=1.0, o_acc_r=10.0, o_prior_t=0.02, o_prior_r=0.3,
    # stage 2 (hand)
    h_sil=1.0, h_acc=1.0, h_prior_pose=1.0, h_prior_glob=2.0, h_prior_t=0.02,
    # stage 3 (joint)
    pen=0.003, contact=0.003, pen_tol_mm=2.0, contact_tol_mm=1.0, contact_k=30,
    order=1.0, order_margin_cm=0.5,
    # motion-adaptive smoothing: acceleration terms are weighted by 1 / (1 + v / motion_px),
    # v = speed of the SAM3 mask centre (px/frame); fast real motion is not smoothed away
    motion_px=2.0,
    # object acceleration uses a Charbonnier penalty sqrt(x^2 + eps^2): quadratic for small
    # jitter, linear for large real accelerations (shaking) -> not smoothed away
    rob_eps_t_cm=0.2, rob_eps_r=0.02,
    # grasp: frames where the object is lifted (bottom >= lift_cm above its resting height over
    # the MoGe table plane) and touched must be held with opposing contact: thumb tip and the
    # closest other fingertip on the surface; finger-pose prior relaxed there (x lifted_prior)
    grasp=0.003, grasp_tol_mm=2.0, lift_cm=1.5, lifted_prior=0.3,
    # stage 3 offsets live on control points every s3_stride frames (linear interpolation):
    # contact/ordering corrections cannot add frame-to-frame jitter (s3_stride=1: per frame)
    s3_stride=4, full_batch=1,
)


# ----------------------------------------------------------------------------- geometry
def axis_angle_to_R(v):
    th = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = v / th
    K = torch.zeros(*v.shape[:-1], 3, 3, device=v.device, dtype=v.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = k[..., 2], -k[..., 1], k[..., 0]
    th = th[..., None]
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand_as(K)
    return eye + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def acc(x):
    """Second temporal difference along dim 0."""
    return x[2:] - 2 * x[1:-1] + x[:-2]


# ----------------------------------------------------------------------------- data
def load_masks(video, kind, F):
    sub = {"obj": "sam3_tracking", "hand": "sam3_hand"}[kind]
    return torch.stack([torch.from_numpy(np.array(Image.open(
        ROOT / "outputs" / sub / video / f"mask_{t:06d}.png")) > 0) for t in range(F)]).to(DEV)


def sdf_grid(mesh, voxel=0.002, margin=0.03):
    lo, hi = mesh.bounds[0] - margin, mesh.bounds[1] + margin
    axes = [np.arange(lo[i], hi[i] + voxel, voxel) for i in range(3)]
    Z, Y, X = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    pts = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))))
    sd = scene.compute_signed_distance(o3d.core.Tensor(pts)).numpy().reshape(Z.shape)
    lo_t = torch.tensor([a[0] for a in axes], device=DEV, dtype=torch.float32)
    hi_t = torch.tensor([a[-1] for a in axes], device=DEV, dtype=torch.float32)
    return torch.tensor(sd, device=DEV)[None, None], lo_t, hi_t


def query_sdf(grid, lo, hi, P):
    g = (P - lo) / (hi - lo) * 2 - 1
    out = Fnn.grid_sample(grid.expand(len(P), -1, -1, -1, -1), g[:, :, None, None, :],
                          mode="bilinear", padding_mode="border", align_corners=True)
    return out[:, 0, :, 0, 0]


def table_plane(video, M_hand, M_obj, iters=500, thr=0.01, seed=0):
    """Support plane from the MoGe-2/3 depth: RANSAC on static pixels (no hand/object) of the
    lower 60 % of the per-pixel median depth. Oriented so that the camera has positive height."""
    files = sorted((ROOT / "outputs" / "moge" / video / "depth").glob("*.png"))
    step = max(1, len(files) // 40)
    D = np.median(np.stack([np.array(Image.open(f)) for f in files[::step]]), 0) / 1000.0
    K = np.array(json.loads((ROOT / "outputs" / "moge" / video / "intrinsics.json").read_text())["K"])
    H, W = D.shape
    dyn = (M_hand.any(0) | M_obj.any(0)).cpu().numpy()
    m = (D > 0) & ~ndimage.binary_dilation(dyn, iterations=10)
    m[: int(0.4 * H)] = False
    v, u = np.nonzero(m)
    z = D[v, u]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = -n @ a
        cnt = int((np.abs(P @ n + d) < thr).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    n, d = best
    inl = np.abs(P @ n + d) < thr                                        # least-squares refit
    c0 = P[inl].mean(0)
    n = np.linalg.svd(P[inl] - c0, full_matrices=False)[2][2]
    d = -n @ c0
    if d < 0:                                                            # camera (origin) above
        n, d = -n, -d
    return torch.tensor(n, device=DEV, dtype=torch.float32), float(d)


# ----------------------------------------------------------------------------- rendering
class Silhouette:
    def __init__(self, K, H, W):
        self.ctx = dr.RasterizeCudaContext()
        self.K, self.H, self.W = K, H, W

    def __call__(self, X, faces, with_depth=False):
        """X (B,N,3) camera frame (OpenCV) -> soft silhouette (B,H,W) [, camera depth (B,H,W)]."""
        z = X[..., 2:].clamp_min(1e-3)
        u = self.K[0, 0] * X[..., :1] / z + self.K[0, 2]
        v = self.K[1, 1] * X[..., 1:2] / z + self.K[1, 2]
        x_ndc, y_ndc = u / self.W * 2 - 1, v / self.H * 2 - 1  # row 0 <-> y=-1 in nvdiffrast
        z_ndc = (z - 0.05) / 5.0 * 2 - 1
        clip = torch.cat([x_ndc * z, y_ndc * z, z_ndc * z, z], -1).contiguous()
        rast, _ = dr.rasterize(self.ctx, clip, faces, (self.H, self.W))
        m = (rast[..., 3:] > 0).float()
        sil = dr.antialias(m, rast, clip, faces)[..., 0]
        if not with_depth:
            return sil
        depth, _ = dr.interpolate(z.contiguous(), rast, faces)
        return sil, depth[..., 0], rast[..., 3] > 0


def soft_iou(p, g, valid):
    inter = (p * g * valid).sum((1, 2))
    union = ((p + g - p * g) * valid).sum((1, 2))
    return 1 - inter / (union + 1.0)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="easy_02")
    ap.add_argument("--mesh-frame", type=int, required=True)
    ap.add_argument("--freeze-joint-object-depth", action="store_true",
                    help="keep the object depth from the object-only stage during joint refinement")
    ap.add_argument("--freeze-joint-hand-translation", action="store_true",
                    help="keep hand translation from the hand-only stage during joint refinement")
    ap.add_argument("--joint-hand-depth-limit-mm", type=float, default=0.0,
                    help="limit joint hand motion to this depth change along the wrist camera ray")
    ap.add_argument("--object-depth-weight", type=float, default=0.0,
                    help="weight metric surface-depth matching in the object-only stage")
    ap.add_argument("--refine-object-scale", action="store_true",
                    help="fit a single video-wide scale together with metric depth")
    ap.add_argument("--output-dir", type=Path,
                    help="write results and diagnostics under a separate directory")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = ap.parse_args()
    if (not np.isfinite(a.object_depth_weight) or a.object_depth_weight < 0
            or (a.refine_object_scale and not a.object_depth_weight)):
        ap.error("object depth weight must be nonnegative and scale refinement requires a positive depth weight")
    if (not np.isfinite(a.joint_hand_depth_limit_mm) or a.joint_hand_depth_limit_mm < 0
            or (a.freeze_joint_hand_translation and a.joint_hand_depth_limit_mm)):
        ap.error("supply a nonnegative depth limit and choose either depth-only or frozen translation")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    vid = a.video
    t0 = time.time()

    # ---- inputs
    hand = np.load(ROOT / "outputs" / "haptic" / vid / "hand.npz")
    K_np = np.array(json.loads((ROOT / "outputs" / "moge" / vid / "intrinsics.json").read_text())["K"])
    if not np.allclose(hand["K"], K_np, atol=1e-2):
        raise RuntimeError("HaPTIC was run with different intrinsics")
    poses = np.load(ROOT / "outputs" / "fpose" / vid / "poses.npy")
    mesh = trimesh.load(ROOT / "outputs" / "sam3d" / vid / f"mesh_{a.mesh_frame:06d}_refined_metric.glb",
                        force="mesh")
    c = mesh.centroid.copy()
    mesh.vertices -= c
    poses[:, :3, 3] += np.einsum("fij,j->fi", poses[:, :3, :3], c)
    F = len(poses)
    H, W = np.array(Image.open(ROOT / "data" / vid / "frames" / "000000.jpg")).shape[:2]
    K = torch.tensor(K_np, device=DEV, dtype=torch.float32)
    sil = Silhouette(K, H, W)

    M_obj, M_hand = load_masks(vid, "obj", F), load_masks(vid, "hand", F)
    dil = lambda m, k: Fnn.max_pool2d(m[:, None].float(), 2 * k + 1, 1, k)[:, 0] > 0  # noqa: E731
    hand_dil, obj_dil = dil(M_hand, 3), dil(M_obj, 3)
    valid_obj = (~hand_dil | M_obj).float()            # ignore pixels where the hand occludes
    valid_hand = (~obj_dil | M_hand).float()           # ignore pixels where the object occludes
    if a.object_depth_weight:
        depth_paths = [ROOT / f"outputs/moge/{vid}/depth/{i:06d}.png" for i in range(F)]
        observed_depth = np.stack([np.asarray(Image.open(p), dtype=np.uint16) for p in depth_paths])
        interior = ~dil(~M_obj, 2) & ~hand_dil
    has_obj = M_obj.flatten(1).sum(1) >= 300
    has_hand = M_hand.flatten(1).sum(1) >= 100
    def mask_speed(M):
        ys = torch.arange(H, device=DEV, dtype=torch.float32)[None, :, None]
        xs = torch.arange(W, device=DEV, dtype=torch.float32)[None, None, :]
        n = M.float().sum((1, 2)).clamp_min(1)
        c = torch.stack([(M * ys).sum((1, 2)) / n, (M * xs).sum((1, 2)) / n], -1)
        v = (c[2:] - c[:-2]).norm(dim=-1) / 2                         # central difference, px/frame
        v = torch.where((n[2:] > 1) & (n[:-2] > 1), v, torch.zeros_like(v))
        v = Fnn.max_pool1d(v[None, None], 5, 1, 2)[0, 0]               # widen a little around fast frames
        return 1.0 / (1.0 + v / a.motion_px)                            # weights for acc() entries (F-2)

    w_obj_acc, w_hand_acc = mask_speed(M_obj), mask_speed(M_hand)
    # per-frame weight for the hand-object coupling terms: trust them less in fast motion,
    # where the object pose is least reliable
    w_couple = torch.cat([w_obj_acc[:1], w_obj_acc, w_obj_acc[-1:]])
    contact = torch.tensor([bool((dil(M_hand[t:t + 1], 5) & M_obj[t:t + 1]).any()) for t in range(F)],
                           device=DEV)

    w_pose_prior = torch.ones(F, device=DEV)
    lifted = torch.zeros(F, dtype=torch.bool, device=DEV)
    plane = table_plane(vid, M_hand, M_obj)                              # (n, d), n . X + d = height

    ov = torch.tensor(mesh.vertices, device=DEV, dtype=torch.float32)
    of = torch.tensor(mesh.faces, device=DEV, dtype=torch.int32)
    R0 = torch.tensor(poses[:, :3, :3], device=DEV, dtype=torch.float32)
    T0 = torch.tensor(poses[:, :3, 3], device=DEV, dtype=torch.float32)
    grid, glo, ghi = sdf_grid(mesh)

    mano = smplx.MANO(str(ROOT / "mano_models"), is_rhand=True, use_pca=False, flat_hand_mean=True).to(DEV)
    hf = torch.tensor(mano.faces.astype(np.int32), device=DEV)
    P0 = torch.tensor(hand["pose"], device=DEV, dtype=torch.float32)
    B0 = torch.tensor(hand["betas"], device=DEV, dtype=torch.float32)[None].expand(F, -1)
    TH0 = torch.tensor(hand["transl"], device=DEV, dtype=torch.float32)

    # ---- variables
    o_r = torch.zeros(F, 3, device=DEV, requires_grad=True)
    o_t = torch.zeros(F, 3, device=DEV, requires_grad=True)
    scale_delta = torch.zeros((), device=DEV, requires_grad=a.refine_object_scale)
    h_t = torch.zeros(F, 3, device=DEV, requires_grad=True)
    h_g = torch.zeros(F, 3, device=DEV, requires_grad=True)
    h_p = torch.zeros(F, 45, device=DEV, requires_grad=True)

    Kc = (F - 1) // a.s3_stride + 2 if a.s3_stride > 1 else F
    c_ht = torch.zeros(Kc, 3, device=DEV, requires_grad=True)
    c_hp = torch.zeros(Kc, 45, device=DEV, requires_grad=True)
    c_oz = torch.zeros(Kc, 1, device=DEV, requires_grad=True)  # stage 3: object depth only
    c_hz = torch.zeros(Kc, 1, device=DEV, requires_grad=True)
    wrist_ray = None

    def up(c):
        if Kc == F:
            return c
        return Fnn.interpolate(c.T[None], size=F, mode="linear", align_corners=True)[0].T

    def tot_ht():
        if wrist_ray is not None:
            depth_limit = a.joint_hand_depth_limit_mm / 1000
            dz = depth_limit * torch.tanh(up(c_hz) / depth_limit)
            return h_t + wrist_ray * dz
        return h_t + up(c_ht)

    def tot_hp():
        return h_p + up(c_hp)

    def tot_ot():
        """Object translation offset. Stage 3 may only slide the object along the camera ray
        through its centre (scale the translation): its image position, which the SAM3 mask
        determines well, is kept; only the ambiguous depth is changed."""
        T1 = T0 + o_t
        return T1 * (1 + up(c_oz)) - T0

    def obj_pose():
        return axis_angle_to_R(o_r) @ R0, T0 + tot_ot()

    def object_scale():
        return 1 + 0.15 * torch.tanh(scale_delta)

    def object_vertices():
        return ov * object_scale() if a.refine_object_scale else ov

    def object_sdf(points):
        scale = object_scale()
        return query_sdf(grid, glo, ghi, points / scale) * scale if a.refine_object_scale else query_sdf(grid, glo, ghi, points)

    def hand_fwd():
        go = (axis_angle_to_R(h_g) @ axis_angle_to_R(P0[:, :3]))
        # back to axis-angle for MANO (log map; HaPTIC orientations are far from 0 and pi)
        cos = ((go.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)
        th = torch.acos(cos)[:, None]
        w = torch.stack([go[:, 2, 1] - go[:, 1, 2], go[:, 0, 2] - go[:, 2, 0], go[:, 1, 0] - go[:, 0, 1]], -1)
        go_aa = w / (2 * torch.sin(th)) * th
        out = mano(global_orient=go_aa, hand_pose=P0[:, 3:] + tot_hp(), betas=B0, transl=TH0 + tot_ht())
        return out.vertices, out.joints, go_aa

    def obj_terms(idx, match_depth=False):
        R, T = obj_pose()
        X = torch.einsum("bij,nj->bni", R[idx], object_vertices()) + T[idx][:, None]
        depth_loss = 0.0
        if match_depth:
            silhouette, rendered, coverage = sil(X, of, with_depth=True)
            measured = torch.tensor(observed_depth[idx.cpu().numpy()].astype(np.float32),
                                    device=DEV) / 1000
            valid = interior[idx] & coverage & (measured > 0)
            error = Fnn.smooth_l1_loss(rendered / 0.02, measured / 0.02, reduction="none")
            pixels = valid.sum((1, 2))
            usable = pixels >= 100
            per_frame = (error * valid).sum((1, 2)) / pixels.clamp_min(1)
            depth_loss = a.object_depth_weight * (per_frame * usable).sum() / usable.sum().clamp_min(1)
        else:
            silhouette = sil(X, of)
        l_sil = (soft_iou(silhouette, M_obj[idx].float(), valid_obj[idx]) * has_obj[idx]).sum() / has_obj[idx].sum().clamp_min(1)
        at = (acc(T) * 100).pow(2).sum(-1)                                 # (cm/frame^2)^2
        ar = acc(R.reshape(F, 9)).pow(2).sum(-1)
        l_acc_t = ((torch.sqrt(at + a.rob_eps_t_cm ** 2) - a.rob_eps_t_cm) * a.rob_eps_t_cm * w_obj_acc).mean()
        l_acc_r = ((torch.sqrt(ar + a.rob_eps_r ** 2) - a.rob_eps_r) * a.rob_eps_r * w_obj_acc).mean()
        l_prior = a.o_prior_t * (tot_ot() * 100).pow(2).sum(-1).mean() + a.o_prior_r * o_r.pow(2).sum(-1).mean()
        return a.o_sil * l_sil + a.o_acc_t * l_acc_t + a.o_acc_r * l_acc_r + l_prior + depth_loss, l_sil

    def hand_terms(idx):
        V, J, _ = hand_fwd()
        l_sil = (soft_iou(sil(V[idx], hf), M_hand[idx].float(), valid_hand[idx]) * has_hand[idx]).sum() / has_hand[idx].sum().clamp_min(1)
        l_acc = ((acc(J) * 100).pow(2).sum(-1).mean(-1) * w_hand_acc).mean()
        l_prior = (a.h_prior_pose * (tot_hp().pow(2).sum(-1) * w_pose_prior).mean() + a.h_prior_glob * h_g.pow(2).sum(-1).mean()
                   + a.h_prior_t * (tot_ht() * 100).pow(2).sum(-1).mean())
        return a.h_sil * l_sil + a.h_acc * l_acc + l_prior, l_sil, V

    def contact_terms(V):
        R, T = obj_pose()
        Xo = torch.einsum("fji,fnj->fni", R, V - T[:, None])           # camera -> object frame
        sd = object_sdf(Xo) * 1000                                       # mm
        smin = -torch.logsumexp(-sd, dim=1)                               # soft min, tau = 1 mm
        l_pen = (Fnn.relu(-smin - a.pen_tol_mm).pow(2) * w_couple).mean()
        near = -torch.topk(-sd.clamp_min(0), a.contact_k, dim=1).values.mean(1)  # k closest, outside part
        l_con = (Fnn.relu(near - a.contact_tol_mm).pow(2) * contact * w_couple).sum() / contact.sum().clamp_min(1)
        return l_pen, l_con, sd

    def order_terms(idx, V):
        """Depth ordering from the masks: hand-mask pixels -> hand in front of the object,
        object-mask pixels -> object in front of the hand (where both meshes are rendered)."""
        R, T = obj_pose()
        X = torch.einsum("bij,nj->bni", R[idx], object_vertices()) + T[idx][:, None]
        _, Do, ro = sil(X, of, with_depth=True)
        _, Dh, rh = sil(V[idx], hf, with_depth=True)
        both = ro & rh
        hm = both & M_hand[idx] & ~M_obj[idx]
        om = both & M_obj[idx] & ~M_hand[idx]
        m = a.order_margin_cm / 100
        wpx = w_couple[idx][:, None, None].expand_as(Dh)
        v_h = (Fnn.relu(Dh - Do + m) * 100).pow(2)[hm] * wpx[hm]
        v_o = (Fnn.relu(Do - Dh + m) * 100).pow(2)[om] * wpx[om]
        viol = torch.cat([v_h, v_o])                                      # cm^2, motion-weighted
        n = hm.sum() + om.sum()
        frac = float(((Dh >= Do)[hm].sum() + (Do >= Dh)[om].sum()) / n.clamp_min(1))
        return (viol.sum() / n.clamp_min(1)), frac, int(n)

    def run_stage(name, params, fn, full=False):
        opt = torch.optim.Adam(params, lr=a.lr)
        chunks = [torch.arange(s0, min(s0 + a.batch, F), device=DEV) for s0 in range(0, F, a.batch)]
        for it in range(a.iters):
            opt.zero_grad()
            if full:  # every frame contributes every iteration (gradients accumulated over chunks)
                for idx in chunks:
                    loss, info = fn(idx)
                    (loss / len(chunks)).backward()
            else:
                idx = torch.randint(0, F, (a.batch,), device=DEV)
                loss, info = fn(idx)
                loss.backward()
            opt.step()
            if it % 100 == 0 or it == a.iters - 1:
                print(f"[{name}] it {it:3d} loss {loss.item():.4f} " + " ".join(f"{k} {v:.4f}" for k, v in info.items()),
                      flush=True)

    def _grasp_ratio(R, T, V, tol=10.0):
        Xo = torch.einsum("fji,fnj->fni", R, V[:, TIPS] - T[:, None])
        sd = (object_sdf(Xo) * 1000).abs()
        g = (sd[:, 0] < tol) & (sd[:, 1:].min(1).values < tol)
        return float(g[lifted].float().mean()) if lifted.any() else float("nan")

    @torch.no_grad()
    def evaluate():
        R, T = obj_pose()
        V, J, go = hand_fwd()
        so, sh_ = [], []
        for s in range(0, F, 64):
            idx = torch.arange(s, min(s + 64, F), device=DEV)
            X = torch.einsum("bij,nj->bni", R[idx], object_vertices()) + T[idx][:, None]
            po, ph = (sil(X, of) > 0.5).float(), (sil(V[idx], hf) > 0.5).float()
            so.append(1 - soft_iou(po, M_obj[idx].float(), valid_obj[idx]))
            sh_.append(1 - soft_iou(ph, M_hand[idx].float(), valid_hand[idx]))
        so, sh_ = torch.cat(so), torch.cat(sh_)
        _, _, sd = contact_terms(V)
        mn = sd.min(1).values
        near = torch.sort(sd.clamp_min(0), dim=1).values[:, :a.contact_k].mean(1)
        fr, nn_ = [], []
        for s0 in range(0, F, 64):
            idx = torch.arange(s0, min(s0 + 64, F), device=DEV)
            _, f_, n_ = order_terms(idx, V)
            fr.append(f_ * n_)
            nn_.append(n_)
        return {
            "obj_iou": float(so[has_obj].mean()), "hand_iou": float(sh_[has_hand].mean()),
            "hand_acc_mm": float((acc(J) * 1000).norm(dim=-1).mean()),
            "obj_acc_mm": float((acc(T) * 1000).norm(dim=-1).mean()),
            "pen_gt5mm": float((mn < -5).float().mean()), "pen_median_mm": float((-mn).clamp_min(0).median()),
            "contact_within_5mm": float(((mn.abs() < 5) & contact).float().sum() / contact.sum().clamp_min(1)),
            "contact_k_mean_mm": float(near[contact].mean()),
            "order_violation": float(sum(fr) / max(sum(nn_), 1)),
            "grasp_in_lifted": _grasp_ratio(R, T, V),
        }

    report = {"before": evaluate()}
    print("before", report["before"], flush=True)

    object_params = [o_r, o_t, scale_delta] if a.refine_object_scale else [o_r, o_t]
    run_stage("object", object_params, lambda idx: (lambda l, s: (l, {"sil": s.item()}))(
        *obj_terms(idx, match_depth=bool(a.object_depth_weight))))
    scale_delta.requires_grad_(False)
    report["after_object"] = evaluate()
    print("after object", report["after_object"], flush=True)

    def stage2(idx):
        l, s, _ = hand_terms(idx)
        return l, {"sil": s.item()}
    run_stage("hand", [h_t, h_g, h_p], stage2)
    report["after_hand"] = evaluate()
    print("after hand", report["after_hand"], flush=True)

    # ---- lifted frames (object raised above its resting height while touched)
    with torch.no_grad():
        if a.joint_hand_depth_limit_mm:
            _, joints, _ = hand_fwd()
            wrist = joints[:, 0]
            wrist_ray = wrist / wrist[:, 2:].clamp_min(1e-3)
        R_, T_ = obj_pose()
        Xw = torch.einsum("fij,nj->fni", R_, object_vertices()) + T_[:, None]
        bottom = (Xw @ plane[0] + plane[1]).min(1).values                 # m above the table plane
        rest = bottom[~contact] if (~contact).any() else bottom
        h_rest = rest.median()
        lifted.copy_(contact & (bottom - h_rest > a.lift_cm / 100))
        w_pose_prior.copy_(torch.where(lifted, torch.full_like(w_pose_prior, a.lifted_prior),
                                       torch.ones_like(w_pose_prior)))
    report["lifted_ratio"] = float(lifted.float().mean())
    report["lift_height_cm_p90"] = float(((bottom - h_rest) * 100).quantile(0.9))
    print(f"lifted frames {int(lifted.sum())}/{F}, rest height {float(h_rest) * 100:.1f} cm", flush=True)

    def grasp_terms(V):
        R, T = obj_pose()
        Xo = torch.einsum("fji,fnj->fni", R, V[:, TIPS] - T[:, None])
        sd = object_sdf(Xo) * 1000                                       # (F, 5) mm
        thumb = sd[:, 0].clamp_min(0)
        other = -torch.logsumexp(-sd[:, 1:].clamp_min(0), dim=1)          # closest other fingertip
        l = (Fnn.relu(thumb - a.grasp_tol_mm).pow(2) + Fnn.relu(other - a.grasp_tol_mm).pow(2))
        return (l * lifted * w_couple).sum() / lifted.sum().clamp_min(1), sd

    def stage3(idx):
        lo, so_ = obj_terms(idx)
        lh, sh_, V = hand_terms(idx)
        lp, lc, _ = contact_terms(V)
        lord, _, _ = order_terms(idx, V)
        lg, _ = grasp_terms(V)
        return (lo + lh + a.pen * lp + a.contact * lc + a.order * lord + a.grasp * lg,
                {"pen": lp.item(), "con": lc.item(), "ord": lord.item(), "grasp": lg.item(),
                 "osil": so_.item(), "hsil": sh_.item()})
    joint_translation, joint_fingers = (c_ht, c_hp) if Kc < F else (h_t, h_p)
    if wrist_ray is not None:
        joint_translation = c_hz
    joint_params = [joint_fingers]
    if not a.freeze_joint_hand_translation:
        joint_params.insert(0, joint_translation)
    if not a.freeze_joint_object_depth:
        joint_params.append(c_oz)
    run_stage("joint", joint_params, stage3, full=bool(a.full_batch))
    report["after_joint"] = evaluate()
    print("after joint", report["after_joint"], flush=True)

    # ---- write results (README §5)
    with torch.no_grad():
        R, T = obj_pose()
        _, _, go = hand_fwd()
    pose = torch.cat([go, P0[:, 3:] + tot_hp()], 1).detach().cpu().numpy().astype(np.float64)
    transl = (TH0 + tot_ht()).detach().cpu().numpy().astype(np.float64)
    betas = hand["betas"].astype(np.float64)
    mano_cpu = smplx.MANO(str(ROOT / "mano_models"), is_rhand=True, use_pca=False, flat_hand_mean=True)
    pt = torch.tensor(pose, dtype=torch.float32)
    out = mano_cpu(global_orient=pt[:, :3], hand_pose=pt[:, 3:],
                   betas=torch.tensor(betas, dtype=torch.float32)[None].expand(F, -1),
                   transl=torch.tensor(transl, dtype=torch.float32))
    Rn = R.cpu().numpy().astype(np.float64)
    U, _, Vt = np.linalg.svd(Rn)
    Rn = U @ Vt  # exact rotations
    res = (a.output_dir or ROOT) / "results"
    res.mkdir(parents=True, exist_ok=True)
    if a.refine_object_scale:
        mesh.apply_scale(float(object_scale()))
    mesh.export(res / f"{vid}.glb")
    r = lambda x: np.round(np.asarray(x, dtype=np.float64), 5).tolist()  # noqa: E731
    sub = {"format_version": "1.0", "video_id": vid, "num_frames": F, "intrinsics": r(K_np),
           "mano": {"pose": r(pose), "transl": r(transl), "betas": r(betas),
                    "vertices": r(out.vertices.detach().numpy()), "joints": r(out.joints.detach().numpy())},
           "object": {"mesh": f"{vid}.glb", "rot6d": r(Rn[:, :2, :].reshape(F, 6)), "transl": r(T.cpu().numpy())}}
    with open(res / f"{vid}.json", "w") as f:
        json.dump(sub, f, separators=(",", ":"), allow_nan=False)

    od = (a.output_dir / "optim" if a.output_dir else ROOT / "outputs" / "optim") / vid
    od.mkdir(parents=True, exist_ok=True)
    report.update(config={k: getattr(a, k) for k in DEFAULTS}, seconds=round(time.time() - t0, 1),
                  object_depth_weight=a.object_depth_weight, object_scale_multiplier=float(object_scale()),
                  freeze_joint_hand_translation=a.freeze_joint_hand_translation,
                  joint_hand_depth_limit_mm=a.joint_hand_depth_limit_mm,
                  freeze_joint_object_depth=a.freeze_joint_object_depth,
                  contact_frame_ratio=float(contact.float().mean()))
    (od / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved {res / f'{vid}.json'} and {res / f'{vid}.glb'} ({report['seconds']} s)")


if __name__ == "__main__":
    main()
