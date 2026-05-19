import os
import sys
import torch
from grasp_pose_predictor import diffusion as _diffusion_module
from grasp_pose_predictor import ffh_cvae as _ffh_cvae_module
from grasp_pose_predictor import rot_utils as _rot_utils_module
from grasp_pose_predictor.ffh_cvae import FFHGenerator
try:
    from grasp_pose_predictor import grasp_mdn as _grasp_mdn_module
    from grasp_pose_predictor import train_mdn as _train_mdn_module
    from grasp_pose_predictor.grasp_mdn import GraspMDN
    from grasp_pose_predictor.train_mdn import GraspDataNormalizer
except Exception as e:
    _grasp_mdn_import_error = e
from grasp_pose_predictor.diffusion import BpsSamplerModel
from pathlib import Path

diffusion = _diffusion_module


class Generator:
    def __init__(self, model_path, device):
        self.model = load_model(model_path)
        self.model.eval()
        self.model.to(device)
        self.device = device

        if 'diffusion' in model_path:
            self.model_type = 'diffusion'
        elif 'cvae' in model_path:
            self.model_type = 'cvae'
        elif 'mdn' in model_path or 'MDN' in model_path:
            self.model_type = 'mdn'
            self.normalizer = GraspDataNormalizer()
            path = Path(model_path)
            normalizer_path = path.parent / 'normalizer.pt'
            self.normalizer.load(normalizer_path)

    def sample(self, bps, n_samples):
        # (4096,)
        if len(bps.shape) == 1:
            bps = bps.unsqueeze(0)
        assert bps.shape == (1,4096), bps.shape

        with torch.no_grad():
            if self.model_type == 'mdn':
                return self._sample_from_mdn(bps, n_samples)
            elif self.model_type == 'diffusion':
                return self._sample_from_diffusion(bps, n_samples)
            elif self.model_type == 'cvae':
                return self._sample_from_cvae(bps, n_samples)
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")

    def _sample_from_diffusion(self, bps, n_samples):
        """Sample from the diffusion model"""
        # Add batch dimension
        bps_batched = bps.repeat(n_samples, 1)

        # Define betas for noise schedule
        betas = torch.linspace(0.0001, 0.02, 1000, dtype=torch.float, device=self.device)
        
        # Create random noise
        xT = torch.randn(n_samples, 16*3, device=self.device)
        
        # Sample
        samples = diffusion.sample(self.model, xT, bps_batched, betas)

        return pack_result(samples)
    
    def _sample_from_mdn(self, bps, n_samples):
        sampler = self.model.make_grasp_generator(bps)

        # n_samples, B, dim -> B, n_samples, dim
        grasps = sampler(n_samples).permute(1, 0, 2)[0]

        grasps = self.normalizer.denormalize(grasps)

        return pack_result(grasps)

    def _sample_from_cvae(self, bps, n_samples):
        bps = bps.repeat(n_samples, 1)
        results = self.model.generate_poses(bps)
        results['palm_T'] = results['T']
        return results

def pack_result(samples):
    # Reshape samples into original format
    result = {
        'preshape_q': samples[:, :16],
        'grasp_q': samples[:, 16:32],
    }
    palm_T = samples[:, -16:]
    result['palm_T'] = palm_T.reshape(-1, 4, 4)
    
    return result

def register_legacy_model_module_aliases() -> None:
    """Register module names used by older serialized model checkpoints."""

    aliases = {
        "diffusion": _diffusion_module,
        "ffh_cvae": _ffh_cvae_module,
        "rot_utils": _rot_utils_module,
    }
    if "_grasp_mdn_module" in globals():
        aliases["grasp_mdn"] = _grasp_mdn_module
    if "_train_mdn_module" in globals():
        aliases["train_mdn"] = _train_mdn_module

    for legacy_name, module in aliases.items():
        sys.modules.setdefault(legacy_name, module)


def load_model(path):
    """Load model from path"""
    register_legacy_model_module_aliases()
    return torch.load(path, weights_only=False)

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dir = '../../used_models/'
    filenames = [f for f in os.listdir(models_dir) if os.path.isfile(os.path.join(models_dir, f)) and 'normalizer' not in f]
    for model_name in filenames:
        try:
            print(model_name)
            path = models_dir + "/" + model_name
            generator = Generator(path, device)
            bps_input = torch.rand(4096, device=device,dtype=torch.float)
            results = generator.sample(bps_input, 10)
            print(results['grasp_q'][0])
        except Exception as e:
            print(e)

if __name__ == "__main__":
    main()
