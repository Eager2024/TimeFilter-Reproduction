from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import hashlib
import json
import os
import platform
import time
import warnings
import numpy as np

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)
        self.masks = self._get_mask() if args.model == 'TimeFilter' else None
        self.last_train_stats = {}

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion
    
    def _get_mask(self):
        dtype = torch.float32
        L = self.args.seq_len * self.args.c_out // self.args.patch_len
        N = self.args.seq_len // self.args.patch_len
        masks = []
        for k in range(L):
            S = ((torch.arange(L) % N == k % N) & (torch.arange(L) != k)).to(dtype).to(self.device)
            T = ((torch.arange(L) >= k // N * N) & (torch.arange(L) < k // N * N + N) & (torch.arange(L) != k)).to(dtype).to(self.device)
            ST = torch.ones(L).to(dtype).to(self.device) - S - T
            ST[k] = 0.0
            masks.append(torch.stack([S, T, ST], dim=0))
        masks = torch.stack(masks, dim=0)
        return masks
    
    def _get_mask_2(self):
        dtype = torch.float32
        dtype = torch.float32
        L = self.args.seq_len * self.args.c_out // self.args.patch_len
        N = self.args.seq_len // self.args.patch_len

        mask_base = torch.eye(L, device=self.device, dtype=dtype).unsqueeze(0).unsqueeze(0)
        mask0 = torch.eye(L, device=self.device, dtype=dtype)
        mask0.view(self.args.c_out, N, self.args.c_out, N).diagonal(dim1=0, dim2=2).fill_(1)
        mask0 = mask0.unsqueeze(0).unsqueeze(0) - mask_base
        mask1 = torch.kron(torch.ones(self.args.c_out, self.args.c_out, device=self.device, dtype=dtype), 
                            torch.eye(N, device=self.device, dtype=dtype))
        mask1 = mask1.unsqueeze(0).unsqueeze(0) - mask_base
        mask2 = torch.ones((1, 1, L, L), device=self.device, dtype=dtype) - mask1 - mask0 - mask_base
        masks = torch.cat([mask0, mask1, mask2], dim=0)  # [3, 1, L, L]
        return masks

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                # encoder - decoder
                outputs, _ = self.model(batch_x, self.masks, is_training=False)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def get_init_weight_hash(self):
        h = hashlib.sha256()
        for name, param in sorted(self.model.named_parameters()):
            h.update(name.encode('utf-8'))
            h.update(param.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def count_parameters(self):
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return total, trainable

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        init_hash = self.get_init_weight_hash()
        total_params, trainable_params = self.count_parameters()
        print(f"Model params: total={total_params:,}, trainable={trainable_params:,} | init_sha256={init_hash[:16]}")

        if self.args.use_gpu:
            torch.cuda.reset_peak_memory_stats(self.device)

        time_now = time.time()
        train_start = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(
            patience=self.args.patience,
            verbose=True,
            enable=getattr(self.args, 'early_stop', False),
        )

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        moe_weight = 0.0 if getattr(self.args, 'disable_moe_loss', False) else getattr(self.args, 'moe_loss_weight', 0.05)
        n_epochs = 1 if getattr(self.args, 'smoke_test', False) else self.args.train_epochs
        epoch_logs = []
        total_iters = 0
        iter_time_sum = 0.0

        for epoch in range(n_epochs):
            iter_count = 0
            train_loss = []
            pred_loss_list = []
            moe_loss_list = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                step_t0 = time.time()
                iter_count += 1
                total_iters += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                # encoder - decoder
                outputs, moe_loss = self.model(batch_x, self.masks, is_training=True)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                mse_loss = criterion(outputs, batch_y)
                loss = mse_loss + moe_weight * moe_loss
                train_loss.append(loss.item())
                pred_loss_list.append(mse_loss.item())
                moe_val = moe_loss.item() if torch.is_tensor(moe_loss) else float(moe_loss)
                moe_loss_list.append(moe_val)

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((n_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
                if self.args.use_gpu:
                    torch.cuda.synchronize(self.device)
                iter_time_sum += time.time() - step_t0

            ep_cost = time.time() - epoch_time
            print("Epoch: {} cost time: {}".format(epoch + 1, ep_cost))
            train_loss_avg = float(np.average(train_loss))
            pred_loss_avg = float(np.average(pred_loss_list))
            moe_loss_avg = float(np.average(moe_loss_list))
            vali_loss = float(self.vali(vali_data, vali_loader, criterion))
            test_loss = float(self.vali(test_data, test_loader, criterion))

            epoch_logs.append({
                'epoch': epoch + 1,
                'train_loss': train_loss_avg,
                'pred_loss': pred_loss_avg,
                'moe_loss': moe_loss_avg,
                'vali_loss': vali_loss,
                'test_loss': test_loss,
                'epoch_time_s': round(ep_cost, 4),
                'lr': float(model_optim.param_groups[0]['lr']),
            })

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss_avg, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        train_wall_s = time.time() - train_start
        peak_mem_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            if self.args.use_gpu else 0.0
        )
        ms_per_iter = (iter_time_sum / max(total_iters, 1)) * 1000.0
        self.last_train_stats = {
            'init_weight_sha256': init_hash,
            'total_params': int(total_params),
            'trainable_params': int(trainable_params),
            'epochs_ran': len(epoch_logs),
            'total_iters': int(total_iters),
            'train_wall_time_s': round(train_wall_s, 4),
            'ms_per_iter': round(ms_per_iter, 4),
            'peak_vram_mb': round(peak_mem_mb, 2),
            'moe_loss_weight': float(moe_weight),
            'epoch_logs': epoch_logs,
        }

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(
                torch.load(os.path.join(self.args.checkpoints, setting, 'checkpoint.pth'), map_location=self.device)
            )

        preds = []
        trues = []
        inputs = []
        save_routing = getattr(self.args, 'save_routing', False) and self.args.model == 'TimeFilter'
        # Accumulators for routing statistics (indices: 0=Spatial, 1=Temporal, 2=Spa.-Tem.)
        routing_counts = None  # [n_blocks, 3, 3] rows=num_selected(1,2,3)-1, cols=expert(S,T,ST)
        routing_prob_sum = None  # [n_blocks, n_heads, n_nodes, 3]
        routing_gate_sum = None  # [n_blocks, n_heads, n_nodes, 3]
        routing_samples = 0
        sample_adj_raw = None
        sample_adj_filtered = None
        sample_routing_probs = None
        sample_routing_gates = None

        if save_routing and hasattr(self.model, 'backbone'):
            self.model.backbone.set_record_routing(True)

        test_start = time.time()
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                # encoder - decoder
                outputs, _ = self.model(batch_x, self.masks, is_training=False)

                if save_routing and hasattr(self.model, 'backbone'):
                    layer_routings = self.model.backbone.get_last_routing()
                    if any(r is not None for r in layer_routings):
                        bsz = batch_x.shape[0]
                        if routing_counts is None:
                            nb = len(layer_routings)
                            r0 = next(r for r in layer_routings if r is not None)
                            _, nh, nnodes, nexp = r0['probs'].shape
                            routing_counts = np.zeros((nb, nexp, nexp), dtype=np.float64)
                            routing_prob_sum = np.zeros((nb, nh, nnodes, nexp), dtype=np.float64)
                            routing_gate_sum = np.zeros((nb, nh, nnodes, nexp), dtype=np.float64)
                        for b_idx, r in enumerate(layer_routings):
                            if r is None:
                                continue
                            p = r['probs'].numpy()  # [B, H, L, 3]
                            g = r['gates'].numpy()  # [B, H, L, 3]
                            routing_prob_sum[b_idx] += p.sum(axis=0)
                            routing_gate_sum[b_idx] += g.sum(axis=0)
                            # Paper Fig. 4 style: count (num_selected_filters, filter_type)
                            k_sel = g.sum(axis=-1).astype(np.int64)  # [B, H, L] in {1, 2, 3}
                            for k_val in (1, 2, 3):
                                mask_k = (k_sel == k_val)[..., None]  # [B, H, L, 1]
                                routing_counts[b_idx, k_val - 1, :] += (g * mask_k).sum(axis=(0, 1, 2))
                        routing_samples += bsz
                        if i == 0:
                            sample_adj_raw = [
                                blk.gnn.graph_learner.last_adj_raw[0].cpu().numpy()
                                for blk in self.model.backbone.blocks
                                if blk.gnn.graph_learner.last_adj_raw is not None
                            ]
                            sample_adj_filtered = [
                                blk.gnn.graph_learner.last_adj_filtered[0].cpu().numpy()
                                for blk in self.model.backbone.blocks
                                if blk.gnn.graph_learner.last_adj_filtered is not None
                            ]
                            sample_routing_probs = [r['probs'][0].numpy() for r in layer_routings if r is not None]
                            sample_routing_gates = [r['gates'][0].numpy() for r in layer_routings if r is not None]

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                batch_x = batch_x.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]
                batch_x = batch_x[:, :, f_dim:]

                inputs.append(batch_x)
                preds.append(outputs)
                trues.append(batch_y)

        if save_routing and hasattr(self.model, 'backbone'):
            self.model.backbone.set_record_routing(False)

        test_wall_s = time.time() - test_start
        inputs = np.concatenate(inputs, axis=0)
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputs = inputs.reshape(-1, inputs.shape[-2], inputs.shape[-1])
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        # result save
        out_root = getattr(self.args, 'output_dir', './results')
        folder_path = os.path.join(out_root, setting)
        os.makedirs(folder_path, exist_ok=True)

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))
        result_txt = getattr(self.args, 'result_txt', 'result_long_term_forecast.txt')
        with open(result_txt, 'a', encoding='utf-8') as f:
            f.write(setting + "  \n")
            f.write('mse:{}, mae:{}'.format(mse, mae))
            f.write('\n\n')

        if getattr(self.args, 'save_preds', False):
            np.save(os.path.join(folder_path, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
            np.save(os.path.join(folder_path, 'input.npy'), inputs.astype(np.float32))
            np.save(os.path.join(folder_path, 'pred.npy'), preds.astype(np.float32))
            np.save(os.path.join(folder_path, 'true.npy'), trues.astype(np.float32))

        if save_routing and routing_counts is not None and routing_samples > 0:
            np.savez_compressed(
                os.path.join(folder_path, 'routing_stats.npz'),
                routing_counts=routing_counts,
                routing_prob_mean=routing_prob_sum / routing_samples,
                routing_gate_mean=routing_gate_sum / routing_samples,
                routing_samples=np.array([routing_samples]),
                sample_adj_raw=np.stack(sample_adj_raw, axis=0) if sample_adj_raw else np.array([]),
                sample_adj_filtered=np.stack(sample_adj_filtered, axis=0) if sample_adj_filtered else np.array([]),
                sample_routing_probs=np.stack(sample_routing_probs, axis=0) if sample_routing_probs else np.array([]),
                sample_routing_gates=np.stack(sample_routing_gates, axis=0) if sample_routing_gates else np.array([]),
                expert_names=np.array(['Spatial', 'Temporal', 'Spa.-Tem.']),
            )

        meta = {
            'setting': setting,
            'model': self.args.model,
            'data': self.args.data,
            'seq_len': self.args.seq_len,
            'pred_len': self.args.pred_len,
            'seed': self.args.seed,
            'des': self.args.des,
            'filter_mode': 'none' if getattr(self.args, 'disable_filter', False) else getattr(self.args, 'filter_mode', 'psf'),
            'disable_filter': bool(getattr(self.args, 'disable_filter', False)),
            'disable_moe_loss': bool(getattr(self.args, 'disable_moe_loss', False)),
            'early_stop': bool(getattr(self.args, 'early_stop', False)),
            'smoke_test': bool(getattr(self.args, 'smoke_test', False)),
            'metrics': {
                'mse': float(mse),
                'mae': float(mae),
                'rmse': float(rmse),
                'mape': float(mape),
                'mspe': float(mspe),
            },
            'test_wall_time_s': round(test_wall_s, 4),
            'num_test_samples': int(preds.shape[0]),
            'pred_shape': list(preds.shape),
            'train_stats': self.last_train_stats,
            'env': {
                'python': platform.python_version(),
                'platform': platform.platform(),
                'torch': torch.__version__,
                'cuda_available': torch.cuda.is_available(),
                'cuda_version': torch.version.cuda,
                'gpu_name': torch.cuda.get_device_name(self.device) if self.args.use_gpu else 'cpu',
                'numpy': np.__version__,
            },
            'args': vars(self.args),
        }
        with open(os.path.join(folder_path, 'run_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        return meta
