import sys
import pprint
import argparse
import torch
import os
import numpy as np
from scipy.linalg import svd, inv
import pickle
from chroma import api
api.register_key("40c17a29e8a54671b6ad165d22049c15")
from chroma import Protein
from chroma import Chroma
from chroma.layers.structure.rmsd import CrossRMSD

from src.plots import plot_metric


import hydra
from omegaconf import OmegaConf
import conf


log = conf.getLoggerByFilename(__file__)


@hydra.main(**conf.HYDRA_INIT)
def main(cfg):
    with conf.Session() as db:
        cfg = conf.orm.instantiate_and_insert_config(db, OmegaConf.to_container(cfg, resolve=True))
        db.commit()
        log.info('Command: python %s', ' '.join(sys.argv[:-1]))
        log.info(pprint.pformat(cfg))
        log.info('Output directory: %s', cfg.run_dir)
    torch.manual_seed(cfg.rng_seed)
    torch.manual_seed(cfg.rng_seed)
    np.random.seed(cfg.rng_seed)

    print("Loading Chroma model")
    # if cfg.weights_backbone is not None and cfg.weights_design is not None:
    #     chroma = Chroma(weights_backbone=cfg.weights_backbone, weights_design=cfg.weights_design)
    # else:
    chroma = Chroma()
    backbone_network = chroma.backbone_network
    design_network = chroma.design_network
    def multiply_R(Z, C): return backbone_network.noise_perturb.base_gaussian._multiply_R(Z, C)
    def multiply_R_inverse(X, C): return backbone_network.noise_perturb.base_gaussian._multiply_R_inverse(X, C)

    print("Initializing ground truth")
    protein = Protein.from_CIF(cfg.data_dir/f'{cfg.cif}.cif', device='cuda')
    X_gt, C_gt, S_gt = protein.to_XCS(all_atom=False)
    X_gt = X_gt[torch.abs(C_gt) == 1][None]
    S_gt = S_gt[torch.abs(C_gt) == 1][None]
    C_gt = C_gt[torch.abs(C_gt) == 1][None]
    X_gt -= X_gt.mean(dim=(0, 1, 2))
    n_residues = X_gt.shape[1]

    def X_to_distance_matrix(X):
        nodes = X[:, :, 1, :]  # [N, R, 3]
        distance_matrix = torch.linalg.norm(nodes[:, :, None] - nodes[:, None], dim=-1)
        return distance_matrix  # [N, R, R]

    distance_matrix_gt = X_to_distance_matrix(X_gt)  # [1, R, R]
    if cfg.n_distances == -1:
        mask_dist = np.ones(distance_matrix_gt.shape)
    else:
        idxs = torch.arange(n_residues).cuda()
        idxs = idxs[(C_gt == 1).reshape(-1)]
        mask_dist = np.zeros(distance_matrix_gt.shape)
        n_ones = 0
        while n_ones < cfg.n_distances:
            i = idxs[np.random.randint(len(idxs))]
            j = idxs[np.random.randint(len(idxs))]
            if i < j + 1:
                if mask_dist[0, i, j] < .5:
                    mask_dist[0, i, j] = 1.
                    n_ones += 1
    mask_dist = torch.tensor(mask_dist).float().cuda()
    Y_dist = mask_dist * distance_matrix_gt  # [1, R, R]

    def get_gradient_Z_dist(Z):
        if cfg.lr_distance > 0.:
            with (torch.enable_grad()):
                Z.requires_grad_(True)
                _X = multiply_R(Z, C_gt)
                distance_matrix = X_to_distance_matrix(_X)  # [N, R, R]
                loss_dist = ((Y_dist - mask_dist * distance_matrix) ** 2).mean(dim=(1, 2)).sum()
                loss_dist.backward()
                grad_Z_dist = Z.grad
            Z.requires_grad_(False)
        else:
            grad_Z_dist = torch.zeros(*Z.shape).float().to(X.device)
            loss_dist = torch.tensor([0.]).float().cuda()
        return grad_Z_dist, loss_dist

    print("Initializing backbone")
    C_gt = C_gt.expand(cfg.population_size, -1)
    S_gt = S_gt.expand(cfg.population_size, -1)
    if cfg.init_gt:
        X = torch.clone(X_gt).expand(cfg.population_size, -1, -1, -1)
    else:
        Z = torch.randn(cfg.population_size, *X_gt.shape[1:]).float().cuda()
        X = multiply_R(Z, C_gt)
    V_dist = torch.zeros_like(Z)

    def t_fn(epoch):
        if cfg.temporal_schedule == 'linear':
            return (-cfg.t + 0.001) * epoch / cfg.epochs + cfg.t
        elif cfg.temporal_schedule == 'sqrt':
            return (1.0 - 0.001) * (1. - np.sqrt(epoch / cfg.epochs)) + 0.001
        elif cfg.temporal_schedule == 'constant':
            return cfg.t
        else:
            raise NotImplementedError

    metrics = {'epoch': [], 'rmsd': [], 't': [], 'rmsd_ca': [], 'loss_dist': []}

    print("--- Optimization starts now ---")
    for epoch in range(cfg.epochs):
        t = torch.tensor(t_fn(epoch)).float().cuda()

        if cfg.use_diffusion:
            with torch.no_grad():
                X0 = backbone_network.denoise(X.detach(), C_gt, t)
        else:
            X0 = X
        Z0 = multiply_R_inverse(X0, C_gt)

        grad_Z_dist, loss_dist = get_gradient_Z_dist(Z0)
        V_dist = cfg.rho_distance * V_dist + cfg.lr_distance * grad_Z_dist

        Z0 = Z0 - V_dist

        if cfg.use_diffusion:
            tm1 = torch.tensor(t_fn(epoch + 1)).float().cuda()
            alpha, sigma, _, _, _, _ = backbone_network.noise_perturb._schedule_coefficients(tm1)
            X = multiply_R(alpha * Z0 + sigma * torch.randn_like(Z0), C_gt)
        else:
            X = multiply_R(Z0, C_gt)

        if (epoch + 1) % cfg.log_every == 0:
            rmsds = []
            rmsds_cas = []
            for i in range(cfg.population_size):
                rmsd, _ = CrossRMSD().pairedRMSD(
                    torch.clone(X[i, C_gt[0] == 1]).cpu().reshape(1, -1, 3),
                    torch.clone(X_gt[0, C_gt[0] == 1]).cpu().reshape(1, -1, 3),
                    compute_alignment=True
                )
                rmsd_ca, _ = CrossRMSD().pairedRMSD(
                    torch.clone(X[i, C_gt[0] == 1, 1, :]).cpu().reshape(1, -1, 3),
                    torch.clone(X_gt[0, C_gt[0] == 1, 1, :]).cpu().reshape(1, -1, 3),
                    compute_alignment=True
                )
                rmsds.append(rmsd.item())
                rmsds_cas.append(rmsd_ca.item())
            idx_best = np.argmin(rmsds)
            rmsd_best = rmsds[idx_best]
            rmsd_ca_best = rmsds_cas[idx_best]

            rmsd, X_aligned = CrossRMSD().pairedRMSD(
                torch.clone(X[idx_best]).cpu().reshape(1, -1, 3),
                torch.clone(X_gt[0]).cpu().reshape(1, -1, 3),
                compute_alignment=True
            )
            X_aligned = X_aligned.reshape(1, -1, 4, 3)

            metrics['epoch'].append(epoch)
            metrics['t'].append(t.item())
            metrics['loss_dist'].append(loss_dist.item())
            metrics['rmsd'].append(rmsds)
            metrics['rmsd_ca'].append(rmsds_cas)
            print(f"Epoch {epoch + 1}/{cfg.epochs}, Loss Distance: {loss_dist.item():.4e}, RMSD: {rmsd_best:.2e}, RMSD CA: {rmsd_ca_best:.2e}")

    C_gt = C_gt[0:1]
    S_gt = S_gt[0:1]
    rmsd, X_aligned = CrossRMSD().pairedRMSD(
        torch.clone(X[idx_best]).cpu().reshape(1, -1, 3),
        torch.clone(X_gt[0]).cpu().reshape(1, -1, 3),
        compute_alignment=True
    )
    X_aligned = X_aligned.reshape(1, -1, 4, 3).cuda()

    print(f"Saving {cfg.run_dir/'metrics.pkl'}")
    with open(cfg.run_dir/'metrics.pkl', 'wb') as file:
        pickle.dump(metrics, file)

    print(f"Saving {cfg.run_dir/cfg.cif}.pdb")
    protein_out = Protein.from_XCS(X_aligned, C_gt, S_gt)
    protein_out.to_PDB(str(cfg.run_dir/f'{cfg.cif}.pdb'))

    print(f"Saving {cfg.run_dir/cfg.cif}_gt.pdb")
    protein_out = Protein.from_XCS(X_gt, C_gt, S_gt)
    protein_out.to_PDB(str(cfg.run_dir/f'{cfg.cif}_gt.pdb'))

    for key in metrics.keys():
        if key != 'epoch':
            print(f"Saving {cfg.run_dir/key}.png")
            plot_metric(metrics, key, cfg.run_dir/f'{key}.png')


if __name__ == "__main__":
    last_override, run_dir = conf.get_run_dir()
    conf.set_run_dir(last_override, run_dir)
    main()
