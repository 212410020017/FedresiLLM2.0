"""
残差分支单独训练 - ETTh1数据集 (完全修复版)

修复内容：
1. ✅ 删除所有外部分解（避免重复分解）
2. ✅ 使用模型内部计算的残差损失
3. ✅ 统一训练/验证/测试逻辑
"""

import os
import sys
import random
import torch
import torch.nn as nn
import numpy as np
import argparse
import configparser
from tqdm import tqdm
import logging

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.fedres_llm import FedResLLM
from data_provider.data_factory import data_provider
from utils.logger import get_logger
from utils.metrics import metric


def create_quiet_logger(log_dir, name, log_filename):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(os.path.join(log_dir, log_filename))
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(file_handler)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)
    return logger


def create_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--seed', type=int, default=2036)
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/residual_only')
    parser.add_argument('--lm_pretrain_model', type=str, default='gpt2')
    parser.add_argument('--lm_layer_num', type=int, default=6)
    parser.add_argument('--lm_ft_type', type=str, default='freeze')
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--mask_rate', type=float, default=0.25)
    parser.add_argument('--max_backcast_len', type=int, default=0)
    parser.add_argument('--max_forecast_len', type=int, default=96)
    parser.add_argument('--ts_embed_dropout', type=float, default=0.05)
    parser.add_argument('--dec_head_dropout', type=float, default=0.1)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--dynamic_prompt', type=int, default=0)
    parser.add_argument('--num_tokens', type=int, default=100)
    parser.add_argument('--topk', type=int, default=12)
    parser.add_argument('--local_batches', type=str, default='set')
    parser.add_argument('--trend_kernel', type=int, default=25)
    parser.add_argument('--codebook_size', type=int, default=64)
    parser.add_argument('--vq_alpha', type=float, default=1.0)
    parser.add_argument('--vq_beta', type=float, default=0.25)
    parser.add_argument('--vq_lambda', type=float, default=1.0)
    parser.add_argument('--train_epochs', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--clip', type=float, default=1.0)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--label_len', type=int, default=0)
    parser.add_argument('--percent', type=int, default=100)
    parser.add_argument('--test_mode', type=str, default='both', 
                       choices=['residual', 'combined', 'both'])
    
    args = parser.parse_args()
    
    # 读取配置
    config = configparser.ConfigParser()
    if os.path.exists('data_configs/ETTh1.conf'):
        config.read('data_configs/ETTh1.conf')
        data_config = config['config']
        args.data_path = data_config['data_path']
        args.data_reader = data_config['data_reader']
        args.data_id = data_config['data_id']
        args.features = data_config['features']
        args.seq_len = int(data_config['seq_len'])
        args.stride = int(data_config['stride'])
        args.batch_size = int(data_config.get('batch_size', args.batch_size))
    else:
        args.data_path = 'dataset/ETT-small/ETTh1.csv'
        args.data_reader = 'ETTh'
        args.data_id = 'ETTh1'
        args.features = 'M'
        args.seq_len = 96
        args.stride = 16
    
    args.data = 'ETTh1'
    args.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    args.model_path = 'gpt2_local' if os.path.exists('gpt2_local') else 'gpt2'
    args.d_model = 768
    
    return args


def evaluate_residual_only(model, data_loader, args):
    """评估残差分支"""
    model.eval()
    all_preds, all_trues = [], []
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)
            
            # ✅ 直接调用模型（内部会分解）
            predictions, _ = model(batch_x, batch_y, mode='inference')
            
            # ✅ 收集残差预测和真值
            all_preds.append(predictions['residual'].cpu())
            
            # ✅ 获取真实残差（需要外部分解，因为推理时模型不返回target）
            from utils.tools import moving_average_decompose
            full_series = torch.cat([batch_x, batch_y], dim=1)
            _, residual_full = moving_average_decompose(full_series, args.trend_kernel)
            residual_y = residual_full[:, args.seq_len:, :]
            all_trues.append(residual_y.cpu())
    
    all_preds = torch.cat(all_preds, 0).numpy()
    all_trues = torch.cat(all_trues, 0).numpy()
    
    return metric(all_preds, all_trues)


def evaluate_combined(model, data_loader, args):
    """评估完整模型"""
    model.eval()
    all_preds, all_trues = [], []
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)
            
            # ✅ 直接调用模型
            predictions, _ = model(batch_x, batch_y, mode='inference')
            
            all_preds.append(predictions['combined'].cpu())
            all_trues.append(batch_y.cpu())
    
    all_preds = torch.cat(all_preds, 0).numpy()
    all_trues = torch.cat(all_trues, 0).numpy()
    
    return metric(all_preds, all_trues)


def main():
    print("\n" + "="*80)
    print("残差分支单独训练 - 完全修复版".center(80))
    print("="*80 + "\n")
    
    args = create_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    os.makedirs(args.checkpoint, exist_ok=True)
    args.logger = create_quiet_logger(args.checkpoint, 'residual_only', f'train_s{args.seed}.log')
    
    args.logger.info("="*80)
    args.logger.info("残差分支训练配置（修复版）")
    args.logger.info(f"Trend Kernel: {args.trend_kernel}")
    args.logger.info(f"Learning Rate: {args.learning_rate}")
    args.logger.info(f"VQ Lambda: {args.vq_lambda} (alpha={args.vq_alpha}, beta={args.vq_beta})")
    args.logger.info(f"Batch Size: {args.batch_size}")
    args.logger.info(f"Codebook Size: {args.codebook_size}")
    args.logger.info("="*80)
    
    # 初始化模型
    print("初始化模型...")
    model = FedResLLM(args, args.logger).to(args.device)
    
    # 只优化残差分支
    residual_params = list(model.residual_branch.parameters())
    if model.prediction_head is not None:
        residual_params += list(model.prediction_head.parameters())
    
    optimizer = torch.optim.AdamW(
        residual_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.train_epochs, eta_min=1e-6
    )
    
    # 冻结趋势分支
    for param in model.non_residual_branch.parameters():
        param.requires_grad = False
    
    print(f"✓ 优化器设置完成")
    print(f"  - 残差分支参数: {sum(p.numel() for p in residual_params):,}")
    print(f"  - 趋势分支: 冻结\n")
    
    # 加载数据
    print("加载数据...")
    _, train_loader = data_provider(args, 'train')
    _, valid_loader = data_provider(args, 'val')
    _, test_loader = data_provider(args, 'test')
    print(f"✅ 数据: train={len(train_loader)}, val={len(valid_loader)}, test={len(test_loader)}\n")
    
    # 训练
    print("="*80)
    print("开始训练".center(80))
    print("="*80 + "\n")
    
    best_val_mse = float('inf')
    patience_counter = 0
    
    for epoch in range(args.train_epochs):
        # ========== 训练 ==========
        model.train()
        model.frozen_llm.eval()
        model.non_residual_branch.eval()
        
        epoch_losses = []
        residual_losses = []
        vq_losses = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.train_epochs}")
        
        for batch_idx, (batch_x, batch_y) in enumerate(pbar):
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)
            
            # ✅ 直接调用模型（内部会分解）
            optimizer.zero_grad()
            predictions, losses = model(batch_x, batch_y, mode='train')
            
            # ✅ 使用模型返回的残差损失
            residual_loss = losses['residual_loss']
            vq_loss_total = args.vq_lambda * (
                args.vq_alpha * losses['vq_codebook'] + 
                args.vq_beta * losses['vq_commit']
            )
            
            total_loss = residual_loss + vq_loss_total
            total_loss.backward()
            
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(residual_params, args.clip)
            
            optimizer.step()
            
            epoch_losses.append(total_loss.item())
            residual_losses.append(residual_loss.item())
            vq_losses.append(vq_loss_total.item())
            
            pbar.set_postfix({
                'loss': f'{total_loss.item():.4f}',
                'res': f'{residual_loss.item():.4f}',
                'vq': f'{vq_loss_total.item():.4f}'
            })
        
        scheduler.step()
        train_loss = np.mean(epoch_losses)
        avg_residual = np.mean(residual_losses)
        avg_vq = np.mean(vq_losses)
        
        # ========== 验证 ==========
        mae, mse, rmse, mape, mspe = evaluate_residual_only(model, valid_loader, args)
        
        print(f"Epoch {epoch+1} Valid: MSE={mse:.4f}, MAE={mae:.4f}")
        args.logger.info(f"Epoch {epoch+1}: train={train_loss:.6f}, val_mse={mse:.6f}, val_mae={mae:.6f}")
        
        # 保存最佳
        if mse < best_val_mse:
            best_val_mse = mse
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': {'mae': mae, 'mse': mse, 'rmse': rmse},
                'train_metrics': {'total': train_loss, 'residual': avg_residual, 'vq': avg_vq}
            }, os.path.join(args.checkpoint, 'best_model.pth'))
            print(f"  ✅ 保存最佳模型 (MSE={mse:.4f})")
        else:
            patience_counter += 1
            print(f"  ⚠️  无改善 ({patience_counter}/{args.patience})")
            if patience_counter >= args.patience:
                print(f"\n早停于epoch {epoch+1}")
                break
    
    # ========== 测试 ==========
    print("\n" + "="*80)
    print("测试阶段".center(80))
    print("="*80 + "\n")
    
    checkpoint = torch.load(os.path.join(args.checkpoint, 'best_model.pth'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ 加载最佳模型 (Epoch {checkpoint['epoch']+1})")
    print(f"   验证集: MSE={checkpoint['val_metrics']['mse']:.6f}\n")
    
    results = {}
    
    # 测试1: 残差分支
    if args.test_mode in ['residual', 'both']:
        print("="*80)
        print("测试1: 残差分支".center(80))
        print("="*80)
        mae_res, mse_res, rmse_res, _, _ = evaluate_residual_only(model, test_loader, args)
        print(f"\n📊 残差分支:")
        print(f"  MAE:  {mae_res:.6f}")
        print(f"  MSE:  {mse_res:.6f}")
        print(f"  RMSE: {rmse_res:.6f}")
        results['residual'] = {'mae': mae_res, 'mse': mse_res, 'rmse': rmse_res}
    
    # 测试2: 完整模型
    if args.test_mode in ['combined', 'both']:
        print("\n" + "="*80)
        print("测试2: 完整模型".center(80))
        print("="*80)
        mae_full, mse_full, rmse_full, _, _ = evaluate_combined(model, test_loader, args)
        print(f"\n📊 完整模型:")
        print(f"  MAE:  {mae_full:.6f}")
        print(f"  MSE:  {mse_full:.6f}")
        print(f"  RMSE: {rmse_full:.6f}")
        results['combined'] = {'mae': mae_full, 'mse': mse_full, 'rmse': rmse_full}
    
    # 记录
    args.logger.info("="*80)
    args.logger.info("最终测试结果")
    args.logger.info("-"*80)
    for mode, res in results.items():
        args.logger.info(f"{mode}: MAE={res['mae']:.6f}, MSE={res['mse']:.6f}, RMSE={res['rmse']:.6f}")
    args.logger.info("="*80)
    
    # 保存
    with open(os.path.join(args.checkpoint, 'results.txt'), 'w') as f:
        f.write("测试结果\n")
        f.write("="*60 + "\n\n")
        for mode, res in results.items():
            f.write(f"{mode.upper()}:\n")
            f.write(f"  MAE:  {res['mae']:.6f}\n")
            f.write(f"  MSE:  {res['mse']:.6f}\n")
            f.write(f"  RMSE: {res['rmse']:.6f}\n\n")
        f.write("配置:\n")
        f.write(f"  Codebook: {args.codebook_size}\n")
        f.write(f"  VQ Lambda: {args.vq_lambda}\n")
        f.write(f"  Batch Size: {args.batch_size}\n")
    
    print(f"\n✅ 完成! 结果: {args.checkpoint}/results.txt")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()