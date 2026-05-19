import torch


class ReachableCollisionFreePoseGenerator():
    def __init__(self, planner, device='cuda', max_collision_free_attempts=1000):
        self.planner = planner
        self.pos_limits = planner.pos_limits
        self.device = torch.device(device)
        self.max_collision_free_attempts = max_collision_free_attempts

    def generate_random_tensor_within_limits(self, limits):
        """
        Generate a random tensor with values between the specified limits.

        Args:
            limits: A tensor of shape (2, N) where:
                    - limits[0] contains the lower bounds for each column
                    - limits[1] contains the upper bounds for each column

        Returns:
            A tensor of shape (1, N) with random values within the specified limits
        """
        limits = limits.to(self.device)
        lower_bounds = limits[0]
        upper_bounds = limits[1]

        random_uniform = torch.rand(1, limits.shape[1], device=self.device)
        random_tensor = lower_bounds + random_uniform * (upper_bounds - lower_bounds)

        return random_tensor

    def get_collision_free_q(self, ensure_collision_free=False, max_attempts=None):
        max_attempts = self.max_collision_free_attempts if max_attempts is None else max_attempts
        for _ in range(max_attempts if ensure_collision_free else 1):
            target_q = self.generate_random_tensor_within_limits(self.pos_limits)
            if ensure_collision_free:
                if self.planner.config_is_collision_free(target_q):
                    return target_q
            else:
                return target_q
        raise RuntimeError(f"Could not sample a collision-free q in {max_attempts} attempts")

    def get_random_reachable_pose(self):
        q = self.get_collision_free_q()
        return self.planner.fk(q).to(self.device)
