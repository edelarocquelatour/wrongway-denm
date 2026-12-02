"""M5 stage 1: a wrong-way driver filmed by a roadside camera in CARLA, with ground truth.

usage (CARLA 0.10 server running on localhost:2000; Python 3.12 venv with the CARLA wheel, see README):
    .venv-carla\\Scripts\\python scripts\\carla_wrongway.py --out <dir> [--seconds 16] [--seed 7]

Writes <dir>/frames/%06d.png (960x540, 25 fps), <dir>/truth.csv and <dir>/scenario.txt. scenario.txt holds the
--wrongway argument for track_demo, computed by projecting the lane geometry into the camera (no hand-tuning),
and the frame at which the wrong-way car first becomes visible, so detection latency is measured against truth.

Scene: a straight two-way stretch of Town10HD. A camera on a 7 m pole at the kerb looks down the road. Normal
traffic runs on autopilot in both directions. After a warm-up, one car drives the inner lane of the camera's
direction *against* that direction. The Traffic Manager cannot drive a car the wrong way, so that car follows the
lane's own centreline in reverse, kinematically (physics off), at a constant speed.
"""
import argparse
import math
import queue
import random
from pathlib import Path

import carla
import numpy as np

W, H, FOV, FPS = 960, 540, 90.0, 25


# ---- geometry --------------------------------------------------------------------------------------------------
def intrinsics():
    f = W / (2.0 * math.tan(math.radians(FOV) / 2.0))
    return np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]])


def project(cam_tf, loc):
    """World point -> pixel (u, v), or None if behind the camera. UE axes: x forward, y right, z up."""
    p = np.array(cam_tf.get_inverse_matrix()) @ np.array([loc.x, loc.y, loc.z, 1.0])
    if p[0] <= 0.1:
        return None
    uvw = intrinsics() @ np.array([p[1], -p[2], p[0]])
    return uvw[:2] / uvw[2]


def offset(loc, vec, d):
    return carla.Location(loc.x + vec.x * d, loc.y + vec.y * d, loc.z + vec.z * d)


def same_dir(a, b):
    return (a.lane_id > 0) == (b.lane_id > 0)


def straight_ahead(wp, length, step=2.0, tol_deg=3.0):
    """Waypoints every `step` m for `length` m ahead, or None if the road bends or ends."""
    pts, cur = [wp], wp
    for _ in range(int(length / step)):
        nxt = cur.next(step)
        if not nxt:
            return None
        cur = nxt[0]
        if abs((cur.transform.rotation.yaw - wp.transform.rotation.yaw + 180) % 360 - 180) > tol_deg:
            return None
        pts.append(cur)
    return pts


def layout(wp):
    """(inner, across) if wp is the rightmost of >= 2 lanes with opposite traffic beyond the inner one, else None."""
    if wp.lane_type != carla.LaneType.Driving or wp.is_junction:
        return None
    right = wp.get_right_lane()
    if right and right.lane_type == carla.LaneType.Driving and same_dir(right, wp):
        return None  # not the rightmost lane
    inner = wp.get_left_lane()
    if not inner or inner.lane_type != carla.LaneType.Driving or not same_dir(inner, wp):
        return None  # want >= 2 lanes in the camera's direction
    across = inner.get_left_lane()
    if not across or across.lane_type != carla.LaneType.Driving or same_dir(across, inner):
        return None  # want opposite traffic beyond the inner lane
    return inner, across


def pick_road(world_map, length=90.0):
    """Rightmost lane of a straight two-way stretch whose lane layout holds over its whole length."""
    for wp in world_map.generate_waypoints(4.0):
        if not layout(wp):
            continue
        stretch = straight_ahead(wp, length)
        if stretch and all(layout(w) for w in stretch):
            inner, across = layout(wp)
            return wp, inner, across
    raise RuntimeError("no straight two-way road with 2 lanes in one direction found on this map")


def projected_height(cam_tf, actor):
    """Pixel height of the actor's bounding box (top and bottom of its centre), or 0 if not in front."""
    tf, bb = actor.get_transform(), actor.bounding_box
    c = tf.transform(bb.location)
    top = project(cam_tf, carla.Location(c.x, c.y, c.z + bb.extent.z))
    bot = project(cam_tf, carla.Location(c.x, c.y, c.z - bb.extent.z))
    return 0.0 if top is None or bot is None else abs(bot[1] - top[1])


# ---- scenario ----------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=16.0)
    ap.add_argument("--warmup", type=float, default=4.0, help="seconds of normal traffic before the wrong-way car")
    ap.add_argument("--speed", type=float, default=11.0, help="wrong-way car speed, m/s")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    client = carla.Client("localhost", 2000)
    client.set_timeout(120.0)
    world = client.get_world()
    if "Town10HD" not in world.get_map().name:
        world = client.load_world("Town10HD_Opt")
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode, settings.fixed_delta_seconds = True, 1.0 / FPS
    world.apply_settings(settings)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)

    actors = []
    try:
        lane, inner, across = pick_road(world.get_map())
        fwd = lane.transform.get_forward_vector()
        right = lane.transform.get_right_vector()
        up = carla.Vector3D(0, 0, 1)

        # Camera: on an overhead gantry above the rightmost lane, 8 m before the stretch, 8 m up, looking down the
        # road. (A kerb pole puts street furniture - lamp posts, banners - in front of the lens on this map.)
        cam_loc = offset(offset(offset(lane.transform.location, fwd, -8.0), right, 0.0), up, 8.0)
        cam_tf = carla.Transform(cam_loc, carla.Rotation(pitch=-18.0, yaw=lane.transform.rotation.yaw))
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(W))
        bp.set_attribute("image_size_y", str(H))
        bp.set_attribute("fov", str(FOV))
        camera = world.spawn_actor(bp, cam_tf)
        actors.append(camera)
        frames = queue.Queue()
        camera.listen(frames.put)

        # Zones from the lane geometry: the line between the two directions, and each direction's image flow.
        boundary = [offset(w.transform.location, w.transform.get_right_vector(), -w.lane_width / 2)
                    for w in straight_ahead(inner, 80.0)]  # left edge of the inner lane = centre of the road
        a, b = project(cam_tf, boundary[3]), project(cam_tf, boundary[30])  # near point, far point
        own = straight_ahead(lane, 40.0)  # own direction: away from the camera
        opposite = lambda w: w.get_left_lane().get_left_lane()  # rightmost -> inner -> first opposite lane
        flow_own = project(cam_tf, own[12].transform.location) - project(cam_tf, own[10].transform.location)
        # Opposite traffic drives toward the camera: from the far sample (24 m) to the near one (20 m).
        flow_opp = (project(cam_tf, opposite(own[10]).transform.location)
                    - project(cam_tf, opposite(own[12]).transform.location))
        side = lambda p: np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
        own_left = side(project(cam_tf, own[11].transform.location)) < 0
        left_flow, right_flow = (flow_own, flow_opp) if own_left else (flow_opp, flow_own)
        lf, rf = left_flow / np.linalg.norm(left_flow), right_flow / np.linalg.norm(right_flow)
        ww_arg = f"{lf[0]:.3f},{lf[1]:.3f},{rf[0]:.3f},{rf[1]:.3f},{a[0]:.0f},{a[1]:.0f},{b[0]:.0f},{b[1]:.0f}"

        # Normal traffic: autopilot cars spread along both directions, none in the wrong-way car's lane.
        library = world.get_blueprint_library()
        cars = [c for c in library.filter("vehicle.*")
                if c.has_attribute("number_of_wheels") and c.get_attribute("number_of_wheels").as_int() == 4]
        starts = []
        for w in [lane] + (lane.previous(30.0) or []):
            starts += straight_ahead(w, 60.0, step=12.0) or []
        for w in [across] + (across.previous(30.0) or []):
            starts += straight_ahead(w, 60.0, step=14.0) or []
        random.shuffle(starts)
        for wp in starts[:14]:
            tf = wp.transform
            tf.location.z += 0.5
            v = world.try_spawn_actor(random.choice(cars), tf)
            if v:
                v.set_autopilot(True, tm.get_port())
                actors.append(v)

        # Wrong-way car: inner lane, from 80 m down the road toward the camera, heading reversed.
        path = list(reversed(straight_ahead(inner, 80.0, step=0.5)))
        wrong_bp = library.find("vehicle.taxi.ford") if library.filter("vehicle.taxi.ford") else random.choice(cars)
        wrong = world.spawn_actor(wrong_bp, carla.Transform(carla.Location(0, 0, -500)))  # parked out of sight
        wrong.set_simulate_physics(False)
        actors.append(wrong)

        n_frames, start = int(args.seconds * FPS), int(args.warmup * FPS)
        step_per_frame = args.speed / FPS / 0.5  # path points are 0.5 m apart
        first_visible = first_detectable = None
        with open(out / "truth.csv", "w") as truth:
            truth.write("frame,u,v,height_px,visible\n")
            for k in range(n_frames):
                if k >= start:
                    tf = path[min(int((k - start) * step_per_frame), len(path) - 1)].transform
                    wrong.set_transform(carla.Transform(
                        carla.Location(tf.location.x, tf.location.y, tf.location.z + 0.1),
                        carla.Rotation(yaw=tf.rotation.yaw + 180.0)))
                tick = world.tick()
                image = frames.get(timeout=30.0)
                while image.frame < tick:  # drop anything older than this tick
                    image = frames.get(timeout=30.0)
                image.save_to_disk(str(out / "frames" / f"{k:06d}.png"))
                uv = project(cam_tf, wrong.get_transform().location) if k >= start else None
                hpx = projected_height(cam_tf, wrong) if k >= start else 0.0
                vis = uv is not None and 0 <= uv[0] < W and 0 <= uv[1] < H
                if vis and first_visible is None:
                    first_visible = k
                if vis and hpx >= 16 and first_detectable is None:
                    first_detectable = k
                u, v_ = (f"{uv[0]:.1f}", f"{uv[1]:.1f}") if uv is not None else ("", "")
                truth.write(f"{k},{u},{v_},{hpx:.1f},{int(vis)}\n")

        (out / "scenario.txt").write_text(
            f"map: {world.get_map().name}\n"
            f"frames: {n_frames} at {FPS} fps\n"
            f"wrong-way car: {wrong_bp.id}, {args.speed} m/s ({args.speed * 3.6:.0f} km/h), enters at frame {start}\n"
            f"first in view: frame {first_visible}; first >= 16 px tall: frame {first_detectable}\n"
            f"track_demo --wrongway {ww_arg}\n")
        print((out / "scenario.txt").read_text())
    finally:
        for actor in actors:
            if isinstance(actor, carla.Sensor):
                actor.stop()
        client.apply_batch([carla.command.DestroyActor(actor) for actor in actors])
        world.apply_settings(original)
        tm.set_synchronous_mode(False)


if __name__ == "__main__":
    main()
