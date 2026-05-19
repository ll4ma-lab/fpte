import torch
import torch.nn as nn
from grasp_pose_predictor.ffh_cvae import ResBlock

GRASP_DIM = 16 + 16 + 16 # 9 for pose 16 for T, 16 for preshape config, and 16 for grasp

class FFHEvaluator(nn.Module):
    def __init__(self,
                 n_neurons=512,
                 in_bps=4096,
                 in_pose=GRASP_DIM,
                 **kwargs):
        super(FFHEvaluator, self).__init__()

        self.bn1 = nn.BatchNorm1d(in_bps + in_pose)
        self.rb1 = ResBlock(in_bps + in_pose, n_neurons)
        self.rb2 = ResBlock(in_bps + in_pose + n_neurons, n_neurons)
        self.rb3 = ResBlock(in_bps + in_pose + n_neurons, n_neurons)
        self.out_success = nn.Linear(n_neurons, 1)
        self.dout = nn.Dropout(0.3)
        self.sigmoid = nn.Sigmoid()
        self.device = 'cuda'

    def forward(self, bps, T, preshape_q, grasp_q):
        """Run one forward iteration to evaluate the success probability of given grasps

        Returns:
            p_success (tensor, batch_size*1): Probability that a grasp will be successful.
        """
        T = T.view(T.shape[0], -1)
        X = torch.cat([bps, T, preshape_q, grasp_q], dim=1)

        X0 = self.bn1(X)
        X = self.rb1(X0)
        X = self.dout(X)
        X = self.rb2(torch.cat([X, X0], dim=1))
        X = self.dout(X)
        X = self.rb3(torch.cat([X, X0], dim=1))
        X = self.dout(X)
        X = self.out_success(X)

        p_success = self.sigmoid(X)

        return p_success
