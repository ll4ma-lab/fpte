import torch
import torch.nn as nn

from ll4ma_util.models import PoseMDN

class GraspMDN(nn.Module):
    '''
    Wrapper class that adapts PoseMDN for grasping
    '''
    def __init__(
            self, n_pts: int, grasp_dim: int, n_components: int
    ) -> None:
        super().__init__()
        self.grasp_dim = grasp_dim
        # assuming grasp_dim includes 4 x 4 transform for grasp_pose in SE(3),
        # automatically removing rotations as it is handled differently in PoseMDN
        # Only translation for 4 X 4 transform: 16 - 3 = 13
        self.pose_mdn = PoseMDN(n_pts, grasp_dim - 13, n_components = n_components)

    def forward(self, x):
        alpha, mu, sigma_tril = self.pose_mdn(x)
        return alpha, mu, sigma_tril

    def make_distribution(self, x):
        output = self(x)
        mm = self.pose_mdn.make_distributions(*output)
        return mm

    def make_grasp_generator(self, x):
        mm = self.make_distribution(x)
        generator = lambda n: self.proc_samples(self.sample(mm, n))
        return generator

    def sample(self, mm, n):
        grasp_samples, grasp_type = mm.sample(n)
        return grasp_samples

    def proc_samples(self, samples):
        batch_shape = torch.Size(samples.shape[:-1])
        proc_shape = torch.Size(batch_shape + torch.Size((self.grasp_dim,)))
        proc_samples = torch.zeros(proc_shape, device=samples.device)
        grasp_pose = torch.zeros(batch_shape + torch.Size((4,4)), device=samples.device)
        grasp_pose[..., :3, :3] = samples[..., 35:].reshape(batch_shape+(3,3))
        grasp_pose[..., :3, 3] = samples[..., 32:35]
        proc_samples[..., -16:] = grasp_pose.reshape(batch_shape+(16,))
        proc_samples[..., :32] = samples[..., :32]
        return proc_samples
        

    def loss(self, target, alpha, mu, sigma_tril):
        '''
        assuming targets are of the form:
        B x preshape(16), grasp(16), pose(16) 
        '''
        B, target_dim = target.size()
        proc_target = torch.zeros(B, self.grasp_dim - 13 + 9).to(target.device)
        proc_target[:, :16] = target[:, :16]
        proc_target[:, 16:32] = target[:, 16:32]

        # get pose
        T = target[:, 32:].reshape(B, 4, 4)

        proc_target[:, 32:35] = T[:, :3, 3]
        proc_target[:, 35:] = T[:, :3, :3].reshape(B, 9)

        mm = self.pose_mdn.make_distributions(alpha, mu, sigma_tril)

        return -mm.log_pdf(proc_target.unsqueeze(0)).mean()
    

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "-" * 80)
    print("Testing Pose MDN...")
    print("-" * 80)
    # (e.g. 16 for pose, 16 for preshape, 16 for grasp)
    ONE_POINT_DIM = 16 + 16 + 16
    mdn = GraspMDN(
        n_pts=4096, grasp_dim=ONE_POINT_DIM
    ).to(device)

    batch_size = 20
    # encoding of the object 
    f_O = torch.rand(batch_size, 4096, device=device)
    # grasp encoding
    g_t = torch.rand(batch_size, ONE_POINT_DIM, device=device)

    sampler=mdn.make_grasp_generator(f_O)

    out_grasps = sampler(5)
    # from N,B,grasp_dim to B, N, grasp_dim
    out_grasps = out_grasps.permute(1,0,2)
    print(f"Output shape: {out_grasps.shape}")


if __name__ == "__main__":
    main()
