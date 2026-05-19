import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from grasp_pose_predictor.rot_utils import compute_rotation_matrix_from_ortho6d

ONE_POINT_DIM = 16 + 16 + 16 # 16 for T, 16 for preshape config, and 16 for grasp

class FFHGenerator(nn.Module):
    def __init__(self,
                 n_neurons=512,
                 in_bps=4096,
                 latentD=5,
                 in_pose=ONE_POINT_DIM):

        super(FFHGenerator, self).__init__()
        print("Initializing FFHGenerator with latent dim set to ", latentD)

        self.latentD = latentD

        self.enc_bn1 = nn.BatchNorm1d(in_bps + in_pose)
        self.enc_rb1 = ResBlock(in_bps + in_pose, n_neurons)
        self.enc_rb2 = ResBlock(n_neurons + in_bps + in_pose, n_neurons)

        self.enc_mu = nn.Linear(n_neurons, self.latentD)
        self.enc_logvar = nn.Linear(n_neurons, self.latentD)

        self.dec_bn1 = nn.BatchNorm1d(in_bps)
        self.dec_rb1 = ResBlock(self.latentD + in_bps, n_neurons)
        self.dec_rb2 = ResBlock(n_neurons + self.latentD + in_bps, n_neurons)

        self.dec_preshape_q = nn.Linear(n_neurons, 16)
        self.dec_grasp_q = nn.Linear(n_neurons, 16)
        self.dec_rot = nn.Linear(n_neurons, 6)
        self.dec_transl = nn.Linear(n_neurons, 3)

        q_max = [0.57, 1.73, 1.8, 1.7,
                 0.57, 1.73, 1.8, 1.7,
                 0.57, 1.73, 1.8, 1.7,
                 1.49, 1.26, 1.74, 1.8]

        q_min = [-0.59, -0.29, -0.27, -0.32,
                 -0.59, -0.29, -0.27, -0.32,
                 -0.59, -0.29, -0.27, -0.32,
                  0.36, -0.2, -0.28, -0.26]

        self.q_max = torch.tensor(np.array(q_max), dtype=torch.float32).cuda()
        self.q_min = torch.tensor(np.array(q_min), dtype=torch.float32).cuda()

        self.device = 'cuda'

    def decode(self, Zin, bps_object):
        o_bps = self.dec_bn1(bps_object)

        X0 = torch.cat([Zin, o_bps], dim=1)
        X = self.dec_rb1(X0, True)
        X = self.dec_rb2(torch.cat([X0, X], dim=1), True)

        preshape_q = torch.sigmoid(self.dec_preshape_q(X))
        grasp_q = torch.sigmoid(self.dec_grasp_q(X))
        rot_6D = self.dec_rot(X)
        transl = self.dec_transl(X)

        preshape_q = preshape_q * (self.q_max - self.q_min) + self.q_min
        grasp_q = grasp_q * (self.q_max - self.q_min) + self.q_min

        results = {"rot_6D": rot_6D, "transl": transl, "preshape_q": preshape_q, "grasp_q": grasp_q, "z": Zin}

        return results

    def encode(self, bps, T, preshape_q, grasp_q):
        T = T.view(T.shape[0], -1)
        X = torch.cat([bps, T, preshape_q, grasp_q], dim=1)

        X0 = self.enc_bn1(X)
        X = self.enc_rb1(X0, True)
        X = self.enc_rb2(torch.cat([X0, X], dim=1), True)

        mu = self.enc_mu(X)  # No activation - allow full range
        logvar = torch.clamp(self.enc_logvar(X), min=-20, max=2)  # Reasonable variance range
        return mu, logvar

        #return nn.ReLU()(self.enc_mu(X)) + 1e-6, nn.ReLU()(self.enc_logvar(X)) + 1e-6

    def forward(self, bps, T, preshape_q, grasp_q):
        # Encode data, get mean and logvar
        mu, logvar = self.encode(bps,T,preshape_q,grasp_q)
        
        std = logvar.exp().pow(0.5)
        q_z = torch.distributions.normal.Normal(mu, std)
        z = q_z.rsample()

        data_recon = self.decode(z, bps)
        results = {'mu': mu, 'logvar': logvar}
        results.update(data_recon)

        results['rot_matrix'] = compute_rotation_matrix_from_ortho6d(results['rot_6D'])

        return results

    def generate_poses(self, bps_object, return_arr=False, seed=None, sample_uniform=False):
        """[summary]

        Args:
            bps_object (tensor): BPS encoding of object point cloud.
            return_arr (bool): Returns np array if True
            seed (int, optional): np random seed. Defaults to None.

        Returns:
            results (dict): keys being 1.rot_matrix, 2.transl, 3.joint_conf
        """
        n_samples = bps_object.shape[0]
        self.eval()
        with torch.no_grad():
            if not sample_uniform:
                Zgen = torch.randn((n_samples, self.latentD), dtype=torch.float, device=self.device)
            else:
                Zgen = 8 * torch.rand(
                    (n_samples, self.latentD), dtype=torch.float, device=self.device) - 4

        results = self.decode(Zgen, bps_object)
        results['rot_matrix'] = compute_rotation_matrix_from_ortho6d(results['rot_6D'])

        T = torch.zeros((n_samples, 4, 4),dtype=torch.float, device=self.device)
        T[:,3,3] = 1.
        T[:,:3,:3] = results['rot_matrix']
        T[:,:3,3] = results['transl']
        results['T'] = T

        if return_arr:
            for k, v in results.items():
                results[k] = v.cpu().detach().numpy()
        return results

class ResBlock(nn.Module):
    def __init__(self, Fin, Fout, n_neurons=256):
        super(ResBlock, self).__init__()
        self.Fin = Fin
        self.Fout = Fout

        self.fc1 = nn.Linear(Fin, n_neurons)
        self.bn1 = nn.BatchNorm1d(n_neurons)

        self.fc2 = nn.Linear(n_neurons, Fout)
        self.bn2 = nn.BatchNorm1d(Fout)

        if Fin != Fout:
            self.fc3 = nn.Linear(Fin, Fout)

        self.ll = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x, final_nl=True):
        Xin = x if self.Fin == self.Fout else self.ll(self.fc3(x))

        Xout = self.fc1(x)
        Xout = self.bn1(Xout)
        Xout = self.ll(Xout)

        Xout = self.fc2(Xout)
        Xout = self.bn2(Xout)
        Xout = Xin + Xout

        if final_nl:
            return self.ll(Xout)
        return Xout
