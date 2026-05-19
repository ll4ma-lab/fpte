import torch
import torch.optim as optim
import torch.nn as nn
import random
import numpy as np
import os
import argparse
import logging
import yaml
from tqdm import tqdm

from grasp_pose_predictor.grasp_mdn import GraspMDN
from grasp_pose_predictor.base_trainer import BaseTrainer

from config.config_utils import load_config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GraspDataNormalizer:
    """Handles normalization of grasp data with persistence capabilities"""
    def __init__(self):
        self.preshape_mean = None
        self.preshape_std = None
        self.grasp_mean = None
        self.grasp_std = None
        self.pos_mean = None
        self.pos_std = None
        self.initialized = False

    def fit(self, grasp_data):
        grasp_data = grasp_data.double()
        """Compute normalization parameters from grasp data"""

        # preshape joint angles 
        preshape_data = grasp_data[:,:16]
        self.preshape_mean = preshape_data.mean(dim=0)
        self.preshape_std = preshape_data.std(dim=0)
        self.preshape_std[self.preshape_std < 1e-6] = 1  # Avoid division by zero

        # grasp joint angles 
        grasp_joint_data = grasp_data[:,16:32]
        self.grasp_mean = grasp_joint_data.mean(dim=0)
        self.grasp_std = grasp_joint_data.std(dim=0)
        self.grasp_std[self.grasp_std < 1e-5] = 1  # Avoid division by zero

        # Position data (from transformation matrix), rotation unchanged
        pose_data = grasp_data[:, 32:].reshape(-1, 4, 4)
        pos_data = pose_data[:, :3, 3]
        self.pos_mean = pos_data.mean(dim=0)
        self.pos_std = pos_data.std(dim=0)
        self.pos_std[self.pos_std < 1e-5] = 1

        self.initialized = True


    def normalize(self, grasp_data):
        """Normalize grasp data to similar ranges"""
        grasp_data = grasp_data.double()
        if not self.initialized:
            self.fit(grasp_data)

        normalized_data = torch.zeros_like(grasp_data)

        # Normalize joint angles
        normalized_data[:, :16] = (grasp_data[:, :16] - self.preshape_mean) / self.preshape_std
        normalized_data[:, 16:32] = (grasp_data[:, 16:32] - self.grasp_mean) / self.grasp_std

        # Get pose data
        pose_data = grasp_data[:, 32:].reshape(-1, 4, 4)

        # Normalize positions
        pose_data[:, :3, 3] = (pose_data[:, :3, 3] - self.pos_mean) / self.pos_std

        # Rotation part remains unchanged as it's already normalized (orthogonal matrix)
        normalized_data[:, 32:] = pose_data.reshape(grasp_data.shape[0], -1)

        return normalized_data.float()

    def denormalize(self, normalized_data):
        """Convert back to original scale"""
        if not self.initialized:
            raise ValueError("Normalizer not initialized!")

        normalized_data = normalized_data.double()

        denorm_data = torch.zeros_like(normalized_data)

        # Denormalize joint angles
        denorm_data[:, :16] = normalized_data[:, :16] * self.preshape_std + self.preshape_mean
        denorm_data[:, 16:32] = normalized_data[:, 16:32] * self.grasp_std + self.grasp_mean

        # Get pose data
        pose_data = normalized_data[:, 32:].reshape(-1, 4, 4)

        # Denormalize positions
        pose_data[:, :3, 3] = pose_data[:, :3, 3] * self.pos_std + self.pos_mean

        # Rotation part remains unchanged
        denorm_data[:, 32:] = pose_data.reshape(normalized_data.shape[0], -1)

        return denorm_data.float()

    def save(self, path):
        """Save normalizer parameters"""
        if not self.initialized:
            raise ValueError("Cannot save uninitialized normalizer!")
        
        state = {
            'preshape_mean': self.preshape_mean.cpu(),
            'preshape_std': self.preshape_std.cpu(),
            'grasp_mean': self.grasp_mean.cpu(),
            'grasp_std': self.grasp_std.cpu(),
            'pos_mean': self.pos_mean.cpu(),
            'pos_std': self.pos_std.cpu()
        }
        torch.save(state, path)

    def load(self, path, device='cuda'):
        """Load normalizer parameters"""
        state = torch.load(path, weights_only=False)
        self.preshape_mean = state['preshape_mean'].to(device)
        self.preshape_std = state['preshape_std'].to(device)
        self.grasp_mean = state['grasp_mean'].to(device)
        self.grasp_std = state['grasp_std'].to(device)
        self.pos_mean = state['pos_mean'].to(device)
        self.pos_std = state['pos_std'].to(device)
        self.initialized = True

class MDNTrainer(BaseTrainer):
    def _setup(self):
        self.model = GraspMDN(
            n_pts=4096,
            grasp_dim=48,
            n_components=self.config['model']['n_components']
        ).to(self.device)
        
        self.normalizer = GraspDataNormalizer()
        self._fit_normalizer()

    def _fit_normalizer(self):
        logger.info("Fitting data normalizer on training set...")

        train_grasps = []
        for batch in tqdm(self.dataloader):
            grasp_data = self._prepare_batch_data(batch)
            train_grasps.append(grasp_data)
        train_grasps = torch.cat(train_grasps, dim=0)
        self.normalizer.fit(train_grasps)
        
        # Save normalizer parameters
        normalizer_path = self.checkpoint_dir / 'normalizer.pt'
        self.normalizer.save(normalizer_path)

    def train_step(self, batch):
        grasp_data = self._prepare_batch_data(batch)
        normalized_data = self.normalizer.normalize(grasp_data)
        
        outputs = self.model(batch['bps'])
        loss = self.model.loss(normalized_data, *outputs)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()

def parse_args():
    parser = argparse.ArgumentParser(description='Train MDN Model')
    parser.add_argument('--config', type=str, default='../../config/mdn_training.yaml',
                      help='Path to config file')
    parser.add_argument('--n_components', type=int, default=None, help='Number of components/mixtures')

    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    if args.n_components is not None:
        config['model']['n_components'] = args.n_components

    print("Number of components: ", config['model']['n_components'])
    
    # Set random seeds
    random.seed(config['training']['seed'])
    np.random.seed(config['training']['seed'])
    torch.manual_seed(config['training']['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config['training']['seed'])
        torch.cuda.manual_seed_all(config['training']['seed'])
    
    trainer = MDNTrainer(config)
    trainer.train()

if __name__ == "__main__":
    torch.multiprocessing.set_start_method('spawn', force=True)
    main()
