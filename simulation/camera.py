import numpy as np


def pinhole(points_cam, f, cx, cy):
    points_cam = np.asarray(points_cam, dtype=float)
    X = points_cam[:, 0]
    Y = points_cam[:, 1]
    Z = points_cam[:, 2]

    # u & v -> Where the actual 3D coordinates lies in the camera having squanshed in to 2D coordinates
    # u -> How far across the image
    # v -> How far down the image
    u = f * X / Z + cx
    v = f * Y / Z + cy

    # shape (N, 2): one pixel (u, v) per point
    return np.stack([u, v], axis=1)


def look_at(position, target, world_up=(0, 0, 1)):
    position = np.asarray(position, dtype=float)
    target = np.asarray(target, dtype=float)
    world_up = np.asarray(world_up, dtype=float)

    # How far the camera is away from the target in coordinates of X, Y, Z (world coordinates) & points where forward is in the camera's view
    forward = target - position
    # np.linalg.norm(forward) -> Gives the distance as one straight line number constructing X, Y & Z
    forward = forward / np.linalg.norm(forward)

    # How far the object is from the camera's center point in right direction & points where right is in the camera's view
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-9:
        raise ValueError("camera looks straight up or down: right is undefined")
    right = right / np.linalg.norm(right)

    # Points where down is in the specific camera
    down = np.cross(forward, right)

    # rows = the camera's X (right), Y (down), Z (ahead), written in world numbers
    return np.array([right, down, forward])


def world_to_camera(points_world, R, position):
    # Describe each ball position from the camera's view: how far right, down, ahead.
    points_world = np.asarray(points_world, dtype=float)
    position = np.asarray(position, dtype=float)

    # The distance from the camera to the ball in world coordinates (X, Y, Z)
    d = points_world - position

    # Outputs the distance from the camera to the ball in camera coordinates (right, down, ahead) along one camera axis.
    return d @ R.T


def visible(points_cam, pixels, width, height):
    # Can the camera see each point? One True/False per point.
    points_cam = np.asarray(points_cam, dtype=float)
    pixels = np.asarray(pixels, dtype=float)

    # Checks if the ball is infront of the camera
    in_front = points_cam[:, 2] > 0

    # Check if the ball lands inside the image rectangle properly, without bring in partial edges.
    u = pixels[:, 0]
    v = pixels[:, 1]
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)

    return in_front & inside


if __name__ == "__main__":
    cam = (0, -3, 1)                 # camera 3 m behind the table, 1 m up
    R = look_at(cam, (0, 0, 1))      # pointing at the middle of the table
    print(R)
    for x in [0, 0.5, 1.0]:
     p = world_to_camera([[x, 0, 1]], R, cam)
     print(x, p, pinhole(p, 1000, 960, 540))