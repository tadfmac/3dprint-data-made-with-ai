#!/usr/bin/env python3
"""EC12 エンコーダー (6mm Dシャフト) 用ロープロファイル ノブの STL 生成スクリプト。

依存: numpy のみ。  使い方: python3 make_knob.py
寸法は下の PARAMS を書き換えて再実行すれば変更できます (単位 mm)。
"""
import struct
import numpy as np

PARAMS = dict(
    height=10.0,          # 全高 (スカート含む)
    skirt_d=11.0,         # スカート外径 (= 最大外径)
    body_d=10.0,          # 胴体外径 (ローレット山の頂点)
    skirt_h=1.0,          # スカートの垂直部分の高さ
    top_chamfer=0.6,      # 天面のC面
    bottom_chamfer=0.2,   # 底面のC面 (エレファントフット対策)
    knurl_count=18,       # ローレット溝の本数
    knurl_depth=0.3,      # ローレット溝の深さ
    shaft_d=6.0,          # シャフト径
    shaft_flat=4.5,       # Dカット部の厚み (平面〜反対側の円弧)
    clearance=0.10,       # 穴径に足すクリアランス (直径)。きつい→増やす / ゆるい→減らす
    top_thickness=1.5,    # 天面の肉厚 (穴の深さ = height - top_thickness)
    cbore_d=7.6,          # 底の逃げ穴径 (軸受けボス Φ7 を避ける)
    cbore_h=1.5,          # 底の逃げ穴の深さ
)

N = 360  # 円周分割数


def build(p):
    H = p["height"]
    Rs, Rb = p["skirt_d"] / 2, p["body_d"] / 2
    Rh = (p["shaft_d"] + p["clearance"]) / 2
    flat = p["shaft_flat"] - p["shaft_d"] / 2 + p["clearance"] / 2  # 中心→平面の距離
    Rc = p["cbore_d"] / 2
    z_hole = H - p["top_thickness"]
    flare = Rs - Rb                       # 45° で広がるスカート
    z_skirt = p["skirt_h"] + flare

    # 角度サンプル。Dカットの角 (±corner) に頂点をスナップしてエッジをシャープに保つ
    th = np.linspace(-np.pi, np.pi, N, endpoint=False)
    corner = np.arccos(flat / Rh)
    for c in (-corner, corner):
        th[np.argmin(np.abs(th - c))] = c
    cos = np.cos(th)

    ones = np.ones(N)
    r_knurl = Rb - p["knurl_depth"] * (0.5 - 0.5 * np.cos(p["knurl_count"] * th))
    r_d = np.where(cos > flat / Rh, flat / np.maximum(cos, 1e-9), Rh)  # D穴の輪郭

    # (半径, 高さ) のリングを天面中心→外周→底面→穴→穴天井 の順に並べる
    rings = [
        ((Rb - p["top_chamfer"]) * ones, H * ones),
        (r_knurl, (H - p["top_chamfer"]) * ones),
        (r_knurl, z_skirt * ones),
        (Rs * ones, p["skirt_h"] * ones),
        (Rs * ones, p["bottom_chamfer"] * ones),
        ((Rs - p["bottom_chamfer"]) * ones, 0 * ones),
        (Rc * ones, 0 * ones),
        (Rc * ones, p["cbore_h"] * ones),
        (r_d, p["cbore_h"] + (Rc - r_d)),      # 45° のテーパーで D穴へ (サポート不要)
        (r_d, z_hole * ones),
    ]

    verts = [np.array([[0.0, 0.0, H]])]
    for r, z in rings:
        verts.append(np.column_stack([r * np.cos(th), r * np.sin(th), z]))
    verts.append(np.array([[0.0, 0.0, z_hole]]))
    V = np.vstack(verts)

    i = np.arange(N)
    j = (i + 1) % N
    tris = [np.column_stack([np.zeros(N, int), 1 + i, 1 + j])]            # 天面
    for k in range(len(rings) - 1):
        a, b = 1 + k * N, 1 + (k + 1) * N
        tris.append(np.column_stack([a + i, b + i, b + j]))
        tris.append(np.column_stack([a + i, b + j, a + j]))
    last = 1 + (len(rings) - 1) * N
    tris.append(np.column_stack([last + i, np.full(N, len(V) - 1), last + j]))  # 穴天井
    F = np.vstack(tris)

    if signed_volume(V, F) < 0:
        F = F[:, ::-1]
    return V, F


def signed_volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def check(V, F):
    """各エッジが逆向きにちょうど1回ずつ使われている = 閉じた多様体"""
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fwd = set(map(tuple, e))
    assert len(fwd) == len(e), "重複エッジあり"
    assert all((b, a) in fwd for a, b in fwd), "開いたエッジあり"
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    assert area.min() > 1e-9, "縮退三角形あり"


def write_stl(path, V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    rec = np.zeros(len(F), dtype=[("d", "<f4", (12,)), ("attr", "<u2")])
    rec["d"] = np.hstack([n, a, b, c])
    with open(path, "wb") as f:
        f.write(b"EC12 D-shaft knob".ljust(80, b"\0"))
        f.write(struct.pack("<I", len(F)))
        f.write(rec.tobytes())


if __name__ == "__main__":
    variants = {"": PARAMS["clearance"], "_tight": 0.0, "_loose": 0.2}
    for suffix, cl in variants.items():
        p = dict(PARAMS, clearance=cl)
        V, F = build(p)
        check(V, F)
        name = f"ec12_knob_d{p['skirt_d']:g}_h{p['height']:g}{suffix}.stl"
        write_stl(name, V, F)
        size = V.max(0) - V.min(0)
        print(f"{name}: {len(F)} tris, bbox {size.round(3)}, "
              f"volume {signed_volume(V, F):.1f} mm^3, "
              f"hole Φ{p['shaft_d'] + cl:.2f} / flat {p['shaft_flat'] + cl:.2f}")
