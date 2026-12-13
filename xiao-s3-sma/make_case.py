#!/usr/bin/env python3
#
#  make_case.py  Vented case for a bare XIAO ESP32S3 with an SMA bulkhead jack and a tripod mount
#
#  ©2026 by D.F.Mac.@TripArts Music
#  Programmed by Claude Code
#
#  ver. history
#
#  - 2026/11/30 : Start Writing
#  - 2026/11/30 : Add the tripod mount and its pin holes on the USB end
#  - 2026/11/30 : Move the tripod thread off centre and add a cable slot to the mount
#
# Requires: pip install manifold3d
# Usage:    python make_case.py [output_dir]
#
# Axes: X runs from the USB end (x = 0) to the SMA end (x = L).
#       Y is the board width, centred on 0.  Z is up, bottom shell on z = 0.
# The shell is split at the board's top surface, so the board drops into
# the bottom shell and the USB / SMA openings become open notches in both
# halves (no bridging when each half is printed with its outer face down).
# The tripod mount is a separate U-shaped part that plugs into the USB end
# and is printed with its thread axis vertical.

import math
import struct
import sys
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold, set_circular_segments

set_circular_segments(64)

# ---- Board -----------------------------------------------------------------
BOARD_L = 21.0          # XIAO PCB length
BOARD_W = 17.8          # XIAO PCB width
BOARD_T = 1.2           # XIAO PCB thickness
BOARD_FIT = 0.15        # clearance per side around the PCB
USB_W = 8.94            # USB-C receptacle shell width
USB_H = 3.26            # USB-C receptacle shell height above the PCB

# ---- Shell -----------------------------------------------------------------
WALL_SIDE = 2.0
WALL_USB = 2.0
WALL_SMA = 2.5
FLOOR = 1.6             # thickness of the back face (bottom shell)
ROOF = 1.6              # thickness of the front face (top shell)
GAP_BACK = 10.4         # free air between the PCB back and the shell
GAP_FRONT = 10.4        # free air between the PCB front and the shell
SMA_ZONE = 16.0         # room behind the SMA jack for its body and the pigtail
CORNER_R = 3.0

# ---- Board holders (touch the pin-header strips only) -----------------------
GRIP = 0.75             # how far the ledges reach in from the PCB edge
HOLD_GAP = 0.2          # play between the PCB top and the top-shell ribs
HOLD_RIBS_X = [(7.0, 10.0), (15.0, 18.0)]   # rib spans, measured from the USB edge of the PCB
STOP_W = 2.5            # width of the two posts behind the PCB
STOP_T = 1.5

# ---- Openings --------------------------------------------------------------
USB_FIT = 0.35          # clearance around the receptacle shell
PLUG_W = 12.6           # recess for the cable plug overmould
PLUG_H = 7.0
PLUG_DEPTH = 0.8
SMA_D = 6.6             # hole for a 1/4"-36UNS SMA bulkhead thread
VENT_W = 2.0            # slot width of every vent
FACE_VENT_Y = [-5.4, -1.8, 1.8, 5.4]
FACE_VENT_X = (5.0, 21.0)
BUTTON_HOLES = False    # poke holes above BOOT / RESET (positions are estimates)
BUTTON_XY = [(2.3, 6.6), (2.3, -6.6)]   # from the USB edge of the PCB
BUTTON_D = 2.2

# ---- Alignment pins --------------------------------------------------------
PIN_D = 3.0
PIN_HOLE_D = 3.2
PIN_LEN = 5.5
PIN_HOLE_DEPTH = 6.0
PIN_ON_TOP = True       # True: pins on the top shell, holes in the bottom shell
POST_R = 3.0
POST_INNER_WALL = 1.0   # material between a pin hole and the cavity
POST_X_INSET = 5.0      # post centre distance from each end

# ---- Tripod mount (plugs into the USB end, which faces down in use) ---------
MOUNT_PIN_Z = 3.4       # mount pin distance from each large face
MOUNT_PIN_LEN = 5.5
MOUNT_HOLE_DEPTH = 6.0
MOUNT_DROP = 40.0       # free height under the USB end for the plug and cable bend
MOUNT_WALL = 5.0        # thickness of the two legs
MOUNT_R = 2.0
THREAD_D = 6.65         # 1/4"-20 UNC major diameter, opened up for printing
THREAD_PITCH = 1.27
THREAD_TURNS = 8
THREAD_LEAD_IN = 0.4
THREAD_OFFSET = -5.1    # thread axis shift from the base centre, towards the back face
CABLE_SLOT_W = 6.0      # slot for the USB cable, open to the front edge of the base
CABLE_SLOT_DEPTH = 11.2 # from the front edge to the round end of the slot

# ---- Derived ---------------------------------------------------------------
CAV_W = BOARD_W + 2 * BOARD_FIT
CAV_X0 = WALL_USB
BOARD_X0 = CAV_X0 + BOARD_FIT
BOARD_X1 = BOARD_X0 + BOARD_L
STOP_X0 = BOARD_X1 + BOARD_FIT
CAV_X1 = STOP_X0 + SMA_ZONE
L = CAV_X1 + WALL_SMA
W = CAV_W + 2 * WALL_SIDE
Z_BOARD_BOT = FLOOR + GAP_BACK
Z_SPLIT = Z_BOARD_BOT + BOARD_T
Z_CEIL = Z_SPLIT + GAP_FRONT
H = Z_CEIL + ROOF
POST_Y = CAV_W / 2 + POST_INNER_WALL + PIN_HOLE_D / 2
POSTS = [(x, s * POST_Y) for x in (POST_X_INSET, L - POST_X_INSET) for s in (1, -1)]
Z_USB = Z_SPLIT + USB_H / 2
MOUNT_BASE = THREAD_TURNS * THREAD_PITCH
MOUNT_PINS = [(s * POST_Y, z) for s in (1, -1) for z in (MOUNT_PIN_Z, H - MOUNT_PIN_Z)]
EPS = 0.01


def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def mirror_y(m):
    return m + m.mirror((0, 1, 0))


def zcyl(x, y, z0, z1, r):
    return Manifold.cylinder(z1 - z0, r).translate((x, y, z0))


def xcyl(x0, x1, y, z, r):
    return Manifold.cylinder(x1 - x0, r).rotate((0, 90, 0)).translate((x0, y, z))


def face_slot(x0, x1, y, z0, z1):
    r = VENT_W / 2
    ends = [CrossSection.circle(r).translate((x, y)) for x in (x0 + r, x1 - r)]
    return Manifold.extrude(CrossSection.batch_hull(ends), z1 - z0).translate((0, 0, z0))


def build():
    outline = CrossSection.square((L - 2 * CORNER_R, W - 2 * CORNER_R)) \
        .translate((CORNER_R, -W / 2 + CORNER_R)).offset(CORNER_R)
    for x, y in POSTS:
        outline += CrossSection.circle(POST_R).translate((x, y))
    # The USB-end posts run out to the end face so the mount pins have
    # solid material to enter.
    for x, y in POSTS[:2]:
        outline += CrossSection.batch_hull([
            CrossSection.circle(POST_R).translate((x, y)),
            CrossSection.square((1.0, 2 * POST_R)).translate((0, y - POST_R))])
    shell = Manifold.extrude(outline, H)
    shell -= box(CAV_X0, CAV_X1, -CAV_W / 2, CAV_W / 2, FLOOR, Z_CEIL)

    # Ledges under the two pin-header strips, and two posts behind the PCB
    # that take the push of plugging the USB cable in.
    y_in = BOARD_W / 2 - GRIP
    shell += mirror_y(box(CAV_X0, STOP_X0, y_in, CAV_W / 2 + EPS, FLOOR - EPS, Z_BOARD_BOT))
    shell += mirror_y(box(STOP_X0, STOP_X0 + STOP_T, CAV_W / 2 - STOP_W, CAV_W / 2 + EPS,
                          FLOOR - EPS, Z_SPLIT))
    # Ribs from the top shell that keep the PCB down on the ledges.
    for a, b in HOLD_RIBS_X:
        shell += mirror_y(box(BOARD_X0 + a, BOARD_X0 + b, y_in, CAV_W / 2 + EPS,
                              Z_SPLIT + HOLD_GAP, Z_CEIL + EPS))

    # USB-C notch and the recess for the plug overmould.
    uw = USB_W / 2 + USB_FIT
    shell -= box(-1, CAV_X0 + EPS, -uw, uw, Z_SPLIT - 0.2, Z_SPLIT + USB_H + USB_FIT)
    shell -= box(-1, PLUG_DEPTH, -PLUG_W / 2, PLUG_W / 2, Z_USB - PLUG_H / 2, Z_USB + PLUG_H / 2)

    # SMA hole on the split line, with air slots around it.
    shell -= xcyl(CAV_X1 - EPS, L + 1, 0, Z_SPLIT, SMA_D / 2)
    hw = VENT_W / 2
    for y in (-3.5, 0.0, 3.5):
        shell -= box(CAV_X1 - EPS, L + 1, y - hw, y + hw, FLOOR + 1.4, Z_SPLIT - 6.4)
        shell -= box(CAV_X1 - EPS, L + 1, y - hw, y + hw, Z_SPLIT + 6.4, Z_CEIL - 1.4)
    for y in (-7.4, 7.4):
        shell -= box(CAV_X1 - EPS, L + 1, y - hw, y + hw, FLOOR + 2.4, Z_CEIL - 2.4)

    # Air slots in both large faces, over the board.
    for y in FACE_VENT_Y:
        shell -= face_slot(FACE_VENT_X[0], FACE_VENT_X[1], y, -1, FLOOR + EPS)
        shell -= face_slot(FACE_VENT_X[0], FACE_VENT_X[1], y, Z_CEIL - EPS, H + 1)

    if BUTTON_HOLES:
        for x, y in BUTTON_XY:
            shell -= zcyl(BOARD_X0 + x, y, Z_CEIL - EPS, H + 1, BUTTON_D / 2)

    for y, z in MOUNT_PINS:
        shell -= xcyl(-1, MOUNT_HOLE_DEPTH, y, z, PIN_HOLE_D / 2)

    top, bottom = shell.split_by_plane((0, 0, 1), Z_SPLIT)

    # Pins point away from the shell that carries them.
    d = -1 if PIN_ON_TOP else 1
    pins = Manifold()
    holes = Manifold()
    for x, y in POSTS:
        tip = 0.5
        pin = Manifold.cylinder(PIN_LEN - tip + EPS, PIN_D / 2).translate((0, 0, -EPS)) \
            + Manifold.cylinder(tip, PIN_D / 2, PIN_D / 2 - tip).translate((0, 0, PIN_LEN - tip))
        hole = Manifold.cylinder(PIN_HOLE_DEPTH + EPS, PIN_HOLE_D / 2).translate((0, 0, -EPS))
        if d < 0:
            pin, hole = pin.mirror((0, 0, 1)), hole.mirror((0, 0, 1))
        pins += pin.translate((x, y, Z_SPLIT))
        holes += hole.translate((x, y, Z_SPLIT))
    if PIN_ON_TOP:
        top, bottom = top + pins, bottom - holes
    else:
        top, bottom = top - holes, bottom + pins
    return top, bottom


def chamfered_pin(length):
    tip = 0.5
    return Manifold.cylinder(length - tip + EPS, PIN_D / 2).translate((0, 0, -EPS)) \
        + Manifold.cylinder(tip, PIN_D / 2, PIN_D / 2 - tip).translate((0, 0, length - tip))


def thread_cutter(length):
    """Right-hand 60-degree thread as a solid to subtract, axis on Z from z = 0."""
    depth = 0.5413 * THREAD_PITCH
    crest, flank = 1 / 8, 5 / 16

    def radius(t):
        if t < crest:
            k = 1.0
        elif t < crest + flank:
            k = 1.0 - (t - crest) / flank
        elif t < 1 - flank:
            k = 0.0
        else:
            k = (t - (1 - flank)) / flank
        return THREAD_D / 2 - depth * (1 - k)

    n = 96
    pts = [(radius(i / n) * math.cos(2 * math.pi * i / n),
            radius(i / n) * math.sin(2 * math.pi * i / n)) for i in range(n)]
    turns = length / THREAD_PITCH
    return Manifold.extrude(CrossSection([pts]), length,
                            n_divisions=int(turns * 48), twist_degrees=360 * turns)


def build_mount():
    """Tripod mount in print orientation: base on the bed, pins up.

    Local axes: x = case Y, y = case Z, z = distance below the mount's
    underside, so the case end face sits on z = MOUNT_BASE + MOUNT_DROP.
    """
    half = POST_Y + POST_R
    outline = CrossSection.square((2 * half - 2 * MOUNT_R, H - 2 * MOUNT_R)) \
        .translate((-half + MOUNT_R, MOUNT_R)).offset(MOUNT_R)
    top_z = MOUNT_BASE + MOUNT_DROP
    legs = outline - CrossSection.square((2 * (half - MOUNT_WALL), H + 2)) \
        .translate((-(half - MOUNT_WALL), -1))
    mount = Manifold.extrude(outline, MOUNT_BASE) + Manifold.extrude(legs, top_z)
    for y, z in MOUNT_PINS:
        mount += chamfered_pin(MOUNT_PIN_LEN).translate((y, z, top_z))
    ty = H / 2 + THREAD_OFFSET
    mount -= thread_cutter(MOUNT_BASE + 2).translate((0, ty, -1))
    r = THREAD_D / 2 + THREAD_LEAD_IN
    for z0, z1, ra, rb in ((-EPS, r, r, 0), (MOUNT_BASE - r, MOUNT_BASE + EPS, 0, r)):
        mount -= Manifold.cylinder(z1 - z0, ra + EPS, rb + EPS).translate((0, ty, z0))
    # Cable slot with a round inner end, cut in from the front edge.
    sr = CABLE_SLOT_W / 2
    slot = CrossSection.batch_hull([
        CrossSection.circle(sr).translate((0, H - CABLE_SLOT_DEPTH + sr)),
        CrossSection.square((CABLE_SLOT_W, 1.0)).translate((-sr, H))])
    mount -= Manifold.extrude(slot, MOUNT_BASE + 2).translate((0, 0, -1))
    return mount


def mount_in_place(mount):
    """Move the print-orientation mount to where it sits under the case."""
    return mount.transform([[0, 0, 1, -(MOUNT_BASE + MOUNT_DROP)],
                            [1, 0, 0, 0],
                            [0, 1, 0, 0]])


def board_dummy():
    """PCB plus USB-C shell, for interference checks."""
    pcb = box(BOARD_X0, BOARD_X1, -BOARD_W / 2, BOARD_W / 2, Z_BOARD_BOT, Z_SPLIT)
    usb = box(BOARD_X0 - 1.4, BOARD_X0 + 5.9, -USB_W / 2, USB_W / 2, Z_SPLIT, Z_SPLIT + USB_H)
    return pcb, usb


def write_stl(m, path):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    tri = v[np.asarray(mesh.tri_verts)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, "wb") as f:
        f.write(b"xiao-s3-sma case".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        for nn, t in zip(n, tri):
            f.write(struct.pack("<12fH", *nn, *t.reshape(-1), 0))


def print_ready(top, bottom):
    """Both halves with their outer face on the bed."""
    return top.rotate((180, 0, 0)).translate((0, 0, H)), bottom


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    top, bottom = build()
    top_p, bottom_p = print_ready(top, bottom)
    write_stl(top_p, out / "xiao-s3-sma-case-top.stl")
    write_stl(bottom_p, out / "xiao-s3-sma-case-bottom.stl")
    write_stl(build_mount(), out / "xiao-s3-sma-case-tripod-mount.stl")
    print(f"outer size: {L:.1f} x {W:.1f} (posts {2 * (POST_Y + POST_R):.1f}) x {H:.1f} mm, "
          f"split at z = {Z_SPLIT:.1f}")
