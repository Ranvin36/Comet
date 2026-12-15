import numpy as np
    
def physics_gravity(initial_position, initial_velocity, times):
    times = np.asarray(times).reshape(-1, 1)
    # Gravity vector in m/s^2 (downward)
    gravity = np.array([0, 0, -9.81])  

    # initial_velocity * times -> how far the object has traveled at its starting speed
    # 0.5 * gravity * times**2 -> how far the object has fallen due to gravity 
    return initial_position + initial_velocity * times + 0.5 * gravity * times**2
    
def physics_drag(initial_position, initial_velocity, times, drag_constant, dt=1e-4):
    gravity = np.array([0, 0, -9.81])

    # Convert to numpy arrays
    position = np.asarray(initial_position, dtype=float).copy()
    velocity = np.asarray(initial_velocity, dtype=float).copy()
    times = np.asarray(times, dtype=float)

    elapsed = 0.0

    if np.any(times < 0):
        raise ValueError("times must be >= 0 (the flight starts at t = 0)")

    positions = np.empty((len(times), 3))

    for index in np.argsort(times):
        target = times[index]

        while elapsed < target:
            step = min(dt, target - elapsed)

            speed = np.linalg.norm(velocity)
            # The acceleration , on how hard the ball is pushed including gravity and air resistance
            acceleration = gravity - drag_constant * speed * velocity
            # Update the velocity based on the acceleration
            velocity = velocity + acceleration * step
            # Update the position based on the new velocity
            position = position + velocity * step
            elapsed = elapsed + step

        positions[index] = position

    return positions


if __name__ == "__main__":
    throw_position = np.array([0, 0, 1.0])    # 1 m above the table
    throw_velocity = np.array([10, 0, 0.0])   # 10 m/s along the table
    throw_times = [0, 0.2, 1.0]
    exact = physics_gravity(throw_position, throw_velocity, throw_times)
    stepped = physics_drag(throw_position, throw_velocity, throw_times, drag_constant=0.0)
    print(exact)
    print(stepped)
    print(f"k = 0 vs exact formula: largest difference {np.abs(stepped - exact).max() * 1000:.3f} mm")