import numpy as np
from physics import physics_drag
from camera import look_at, world_to_camera, pinhole, visible


def shutter_times(n_frames, fps, exposure):
    """Calculate the times at which the shutter opens and closes for a given number of frames."""
    frames = np.arange(n_frames)
    # The shutter opens at the start of each frame and closes after the exposure time.
    opens = frames / fps
    closes = opens + exposure
    return frames, opens, closes


def ends_3d(initial_position, initial_velocity, n_frames, fps, exposure, drag_constant):
    frames, opens, closes = shutter_times(n_frames, fps, exposure)
    # Computes the positions involving gravity + drag in 2 timed positons(starting & closing)
    starts = physics_drag(initial_position, initial_velocity, opens, drag_constant)
    finishes = physics_drag(initial_position, initial_velocity, closes, drag_constant)
    return frames, starts, finishes


def ends_2d(starts, finishes, camera_position, target, f, width, height):
    # Compute the camera's rotation matrix and the principal point (cx, cy)
    R = look_at(camera_position, target)
    cx, cy = width / 2, height / 2

    # Transform the 3D start and finish points into camera coordinates
    starts_cam = world_to_camera(starts, R, camera_position)
    finishes_cam = world_to_camera(finishes, R, camera_position)

    # Project the camera coordinates into pixel coordinates using the pinhole camera model
    start_px = pinhole(starts_cam, f, cx, cy)
    finish_px = pinhole(finishes_cam, f, cx, cy)

    # Determine which points are visible in the camera's field of view
    detected = visible(starts_cam, start_px, width, height) & visible(finishes_cam, finish_px, width, height)
    return start_px, finish_px, detected


def streak_rows(frames, start_px, finish_px, detected):
    rows = []
    for frame, start, finish, seen in zip(frames, start_px, finish_px, detected):
        if not seen:
            rows.append({"frame": int(frame), "detected": False, "cx": None, "cy": None,
                         "half_length": None, "angle": None, "confidence": None,
                         "start_x": None, "start_y": None, "finish_x": None, "finish_y": None,
                         "order_known": False})
            continue

        dx = finish[0] - start[0]
        dy = finish[1] - start[1]
        rows.append({
            "frame": int(frame),
            "detected": True,
            "cx": (start[0] + finish[0]) / 2,
            "cy": (start[1] + finish[1]) / 2,
            "half_length": np.hypot(dx, dy) / 2,
            "angle": np.degrees(np.arctan2(dy, dx)),
            "confidence": None,
            "start_x": start[0],
            "start_y": start[1],
            "finish_x": finish[0],
            "finish_y": finish[1],
            "order_known": True,
        })
    return rows


if __name__ == "__main__":
    frames, opens, closes = shutter_times(4, 30, 0.004)
    for f, o, c in zip(frames, opens, closes):
        print(f"frame {f}: open {o:.4f} s, close {c:.4f} s")

    frames, starts, finishes = ends_3d((0, 0, 1), (10, 0, 0), 4, 30, 0.004, drag_constant=0)
    for f, s, e in zip(frames, starts, finishes):
        print(f"frame {f}: start {np.round(s, 3)}, finish {np.round(e, 3)}")

    # camera 3 m to the side, 1 m up, looking at the middle of the flight
    start_px, finish_px, detected = ends_2d(starts, finishes, (0.5, -3, 1), (0.5, 0, 1), 1000, 1920, 1080)
    for f, s, e, d in zip(frames, start_px, finish_px, detected):
        print(f"frame {f}: start px {np.round(s, 1)}, finish px {np.round(e, 1)}, detected {d}")

    for row in streak_rows(frames, start_px, finish_px, detected):
        print(f"frame {row['frame']}: centre ({row['cx']:.1f}, {row['cy']:.1f}), "
              f"half_length {row['half_length']:.2f}, angle {row['angle']:.2f}")
