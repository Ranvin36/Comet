import numpy as np

def streak_ends(cx,cy,half_length,angle):
    # cos(angle) gives the horizontal fraction of half_length.
    # sin(angle) gives the vertical fraction of half_length.
    #
    # Example: frame 396, angle 3.96°, half_length 12.5 px
    # cos(3.96°) = 0.998 -> 12.47 px horizontal
    # sin(3.96°) = 0.069 -> 0.86 px vertical

    A_x = cx - half_length * np.cos(np.radians(angle))
    A_y = cy - half_length * np.sin(np.radians(angle))

    B_x = cx + half_length * np.cos(np.radians(angle))
    B_y = cy + half_length * np.sin(np.radians(angle))

    return np.array([A_x, A_y]), np.array([B_x, B_y])


def motion_direction(results, i):

    prev_ok= i > 0 and results[i-1]["detected"]
    next_ok= i < len(results)-1 and results[i+1]["detected"]

    current_frame = results[i]

    if(current_frame["detected"] == False):
        return None

    if(prev_ok):
        previous_frame = results[i-1]
        c_center = np.array([current_frame["cx"], current_frame["cy"]])
        prev_center = np.array([previous_frame["cx"], previous_frame["cy"]])

        motion_vector = c_center - prev_center
        return motion_vector

    else:
        previous_frame = None


    if(next_ok):
        next_frame = results[i+1]
        current_center_frame = np.array([current_frame["cx"], current_frame["cy"]])
        next_center_frame = np.array([next_frame["cx"], next_frame["cy"]])

        motion_vector = next_center_frame - current_center_frame
        return motion_vector
    else:
        next_frame = None

    return None


def add_ends(results):

    for i in range(len(results)):
        current_frame = results[i]

        if(current_frame["detected"] == False):
            continue

        cx = current_frame["cx"]
        cy = current_frame["cy"]
        half_length = current_frame["half_length"]
        angle = current_frame["angle"]


        A,B  = streak_ends(cx, cy, half_length, angle)
        v = motion_direction(results, i)

        if v is None:
            start, finish = A, B
            order_known = False
        elif(np.dot(v, B-A) > 0):
            start, finish = A, B
            order_known = True
        else:
            start, finish = B, A
            order_known = True

        current_frame["start_x"] = start[0]
        current_frame["start_y"] = start[1]
        current_frame["finish_x"] = finish[0]
        current_frame["finish_y"] = finish[1]
        current_frame["order_known"] = order_known

    return results
