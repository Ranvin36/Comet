import numpy as np
# R -> How much close in pixels counts as same spot
# K -> How many frames to look back/forward
# N -> How many frames must be in the same spot to count as static
def is_static(results, i, R=5, K=5, N=3):
    for j in range(max(0, i - K), min(len(results), i + K + 1)):
        if j == i:
            continue
        if results[j]["detected"]:
            dx = results[j]["cx"] - results[i]["cx"]
            dy = results[j]["cy"] - results[i]["cy"]
            distance = np.hypot(dx, dy)
            if distance <= R:
                N -= 1
                if N <= 0:
                    return True
        else:
            continue
    return False


def remove_static(results, R=5, K=5, N=3):
    static_frames = [] 
    for i in range(len(results)):
        if results[i]["detected"] and is_static(results, i, R, K, N):
            static_frames.append(i)
    for i in range(len(results)):
        if i in static_frames:
            results[i]["detected"] = False
            results[i]["cx"] = None
            results[i]["cy"] = None
            results[i]["half_length"] = None
            results[i]["angle"] = None
            results[i]["confidence"] = None
    return results