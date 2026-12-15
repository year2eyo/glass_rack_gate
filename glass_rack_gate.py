"""
Glass-rack depth repair with a VLM gate (single file).

    geometry candidate (rack plane from the metal pillars)  AND  VLM P(true) >= TAU  ->  fill the glass pixels' depth

Three parts, usable separately:
  vlm_p_true(rgb_path)                      -> P(true) that a glass cabinet/rack is in the image (moondream via ollama)
  rack_candidate(depth_m, fx, fy, cx, cy)   -> rack plane and the 3D points to fill, or None
  gate_and_fill(rgb_path, depth_path, K)    -> both of the above, and the filled depth image

Needs: numpy, opencv-python, and an ollama server with the moondream model
(`ollama pull moondream`; URL from OLLAMA_URL, default http://127.0.0.1:11434).

The prompt, decoding options and TAU are the frozen values the paper reports; do not re-tune them on test data.
The geometry thresholds are hand-set for 640x480 depth in metres with the rack roughly in the image centre at 0.5-2.8 m.

CLI:
  python glass_rack_gate.py --rgb frame.png                                   # VLM only
  python glass_rack_gate.py --rgb frame.png --depth depth.png --K fx fy cx cy --out filled.png
"""
import argparse
import base64
import json
import math
import os
import re
import urllib.request

import cv2
import numpy as np

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = "moondream"
OPTIONS = {"temperature": 0, "seed": 0, "num_predict": 96}
PROMPT = "Is there a cabinet or rack with transparent glass panels in this image? Answer in JSON."
KEY = "glass_cabinet_visible"
FORMAT = {"type": "object", "properties": {KEY: {"type": "boolean"}}, "required": [KEY]}
TAU = 0.7335225228722442  # frozen on the development split (F1-max threshold)


# ----------------------------------------------------------------------------- VLM gate

def p_true_at_key(logprobs, key=KEY):
    """P(true) for the boolean value that follows "key": in the generated JSON, from the top-5 logprobs."""
    text = ""
    pat = re.compile(r'"' + re.escape(key) + r'"\s*:\s*$')
    for tok in logprobs or []:
        t = tok.get("token", "")
        if pat.search(text) and t.strip() in ("true", "false"):
            alts = tok.get("top_logprobs") or [{"token": t, "logprob": tok.get("logprob", 0.0)}]
            pt = sum(math.exp(a["logprob"]) for a in alts if a.get("token", "").strip() == "true")
            pf = sum(math.exp(a["logprob"]) for a in alts if a.get("token", "").strip() == "false")
            if pt + pf == 0:
                return 1.0 if t.strip() == "true" else 0.0
            return pt / (pt + pf)
        text += t
    return None


def vlm_p_true(rgb_path, url=None, timeout=600):
    """Ask moondream the frozen question about one RGB image. Returns P(true) in [0, 1], or None if unreadable."""
    body = {"model": MODEL, "prompt": PROMPT, "stream": False, "options": dict(OPTIONS),
            "images": [base64.b64encode(open(rgb_path, "rb").read()).decode()],
            "format": FORMAT, "logprobs": True, "top_logprobs": 5}
    req = urllib.request.Request((url or OLLAMA_URL) + "/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    return p_true_at_key(out.get("logprobs"))


def is_glass_rack(rgb_path, url=None):
    """(passed, score): passed = P(true) >= TAU; a missing score counts as 0."""
    score = vlm_p_true(rgb_path, url)
    return (score or 0.0) >= TAU, score


# ----------------------------------------------------------------------------- geometry candidate

def rack_candidate(raw_d, fx, fy, cx, cy):
    """
    Rack plane from the opaque metal pillars, and the 3D points (camera frame, metres) of the glass pixels inside.
    raw_d: HxW float depth in metres (0 = missing). Returns (normal, d_plane, pts_glass_cam, pts_raw_cam) or None.
    """
    h, w = raw_d.shape
    sub = raw_d[10:340, 100:540]
    valid_c = sub[(sub > 0.5) & (sub < 2.8)]
    if len(valid_c) < 800:
        return None
    z_front = np.percentile(valid_c, 12)

    fg_mask = ((raw_d >= (z_front - 0.05)) & (raw_d <= (z_front + 0.35))).astype(np.uint8) * 255
    fg_mask[340:, :] = 0
    fg_mask[:, :100] = 0
    fg_mask[:, 540:] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 23))
    closed_rack = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed_rack)
    if num_labels <= 1:
        return None

    best_idx, best_score = -1, -1.0
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        cx_comp = centroids[i][0]
        if bh < 160 or bw < 45 or bw > 420 or abs(cx_comp - 320.0) > 120:
            continue
        score = area - abs(cx_comp - 320.0) * 25.0
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx == -1:
        return None

    rack_mask = (labels == best_idx)
    rv, ru = np.where(rack_mask & (fg_mask > 0))
    if len(ru) < 300:
        return None

    u_min, u_max = int(np.percentile(ru, 2)), int(np.percentile(ru, 98))
    v_min, v_max = int(np.percentile(rv, 1)), int(np.percentile(rv, 86))

    u_span = u_max - u_min
    rz = raw_d[rv, ru]
    left_sel = ru <= (u_min + u_span * 0.25)
    right_sel = ru >= (u_max - u_span * 0.25)
    if np.sum(left_sel) < 20 or np.sum(right_sel) < 20:
        return None

    l_keep = left_sel & (rz <= np.percentile(rz[left_sel], 25) + 0.02)
    r_keep = right_sel & (rz <= np.percentile(rz[right_sel], 25) + 0.02)
    pillar_keep = l_keep | r_keep
    if np.sum(pillar_keep) < 30:
        return None

    pu_p, pv_p, pz_p = ru[pillar_keep], rv[pillar_keep], rz[pillar_keep]
    pts_pillar = np.column_stack([(pu_p - cx) * pz_p / fx, (pv_p - cy) * pz_p / fy, pz_p])
    centroid = np.mean(pts_pillar, axis=0)
    centered = pts_pillar - centroid
    _, eigvecs = np.linalg.eigh(centered.T @ centered)
    normal = eigvecs[:, 0]
    if normal[2] < 0:
        normal = -normal
    d_plane = -np.dot(normal, centroid)

    # glass pixels inside the rack (eroded box minus the rack's own foreground)
    box_mask = np.zeros((h, w), dtype=np.uint8)
    box_mask[v_min:v_max, u_min:u_max] = 255
    erode_k = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
    interior_glass = (cv2.erode(box_mask, erode_k, iterations=1) > 0) & (fg_mask == 0)
    gv, gu = np.where(interior_glass)
    if len(gu) < 400:
        return None

    rx_g = (gu - cx) / fx
    ry_g = (gv - cy) / fy
    den_g = normal[0] * rx_g + normal[1] * ry_g + normal[2]
    z_pred = np.clip(-d_plane / np.where(np.abs(den_g) < 1e-4, 1e-4, den_g), 0.4, 3.2)

    pts_glass_cam = np.column_stack([rx_g * z_pred, ry_g * z_pred, z_pred])
    z_raw_g = raw_d[gv, gu]
    valid_raw = (z_raw_g > 0.1) & (z_raw_g < 5.0)
    pts_raw_cam = np.column_stack([rx_g[valid_raw] * z_raw_g[valid_raw], ry_g[valid_raw] * z_raw_g[valid_raw], z_raw_g[valid_raw]])

    return normal, d_plane, pts_glass_cam, pts_raw_cam


# ----------------------------------------------------------------------------- pipeline

def fill_depth(d16, pts, fx, fy, cx, cy, scale=1000.0):
    """Write the plane depth of the glass points into a copy of the uint16 depth image."""
    uu = np.rint(pts[:, 0] / pts[:, 2] * fx + cx).astype(int)
    vv = np.rint(pts[:, 1] / pts[:, 2] * fy + cy).astype(int)
    k = (uu >= 0) & (uu < d16.shape[1]) & (vv >= 0) & (vv < d16.shape[0]) & (pts[:, 2] > 0)
    out = d16.copy()
    out[vv[k], uu[k]] = np.clip(np.rint(pts[k, 2] * scale), 1, 65535).astype(np.uint16)
    return out


def gate_and_fill(rgb_path, depth_path, fx, fy, cx, cy, scale=1000.0, url=None):
    """
    Geometry on the depth image; the VLM is asked only when geometry finds a rack candidate.
    Returns dict(fired, score, passed, depth) where depth is the filled uint16 image (unchanged unless passed).
    """
    d16 = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    out = rack_candidate(d16.astype(np.float32) / scale, fx, fy, cx, cy)
    res = {"fired": out is not None, "score": None, "passed": False, "depth": d16}
    if out is None:
        return res
    res["passed"], res["score"] = is_glass_rack(rgb_path, url)
    if res["passed"]:
        res["depth"] = fill_depth(d16, out[2], fx, fy, cx, cy, scale)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--depth", help="uint16 depth PNG aligned to the RGB image")
    ap.add_argument("--K", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY"))
    ap.add_argument("--scale", type=float, default=1000.0, help="depth units per metre (default 1000 = mm)")
    ap.add_argument("--out", help="where to write the filled depth PNG")
    a = ap.parse_args()
    if a.depth is None:
        passed, score = is_glass_rack(a.rgb)
        print(json.dumps({"score": score, "passed": passed, "tau": TAU}))
        return
    if a.K is None:
        ap.error("--depth needs --K FX FY CX CY")
    r = gate_and_fill(a.rgb, a.depth, *a.K, scale=a.scale)
    if a.out:
        cv2.imwrite(a.out, r["depth"])
    changed = int((r["depth"] != cv2.imread(a.depth, cv2.IMREAD_UNCHANGED)).sum())
    print(json.dumps({"fired": r["fired"], "score": r["score"], "passed": r["passed"], "tau": TAU,
                      "changed_pixels": changed}))


if __name__ == "__main__":
    main()
