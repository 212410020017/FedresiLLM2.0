"""
FedResLLM 主模型（重构版）
整合非残差分支和残差分支，实现双分支独立架构

修复内容：
1. ✅ 推理时扩展序列避免边界效应
2. ✅ 统一分解逻辑（只在这里分解一次）
3. ✅ 添加残差损失计算
"""

import torch
import torch.nn as nn

from models.non_residual_branch import NonResidualBranch
from models.residual_branch import ResidualBranch
from models.frozen_llm import FrozenLLMBackbone, PredictionHead


class FedResLLM(nn.Module):
    """
    FedResLLM 完整模型
    
    组件：
    1. NonResidualBranch: 本地趋势建模（不聚合）
    2. ResidualBranch: 全局残差对齐（聚合）
    3. FrozenLLM: 冻结骨干（不训练）
    4. PredictionHead: 残差预测头（聚合）
    """
    
    def __init__(self, args, logger=None):
        super().__init__()
        self.args = args
        self.logger = logger
        
        # 初始化冻结LLM骨干
        self._log("="*60)
        self._log("初始化 FedResLLM 模型")
        self._log("="*60)
        
        self.frozen_llm = FrozenLLMBackbone(args, logger)
        word_embeddings = self.frozen_llm.get_word_embeddings()
        
        # 更新d_model
        args.d_model = self.frozen_llm.d_model
        
        # 初始化非残差分支（本地参数）
        self.non_residual_branch = NonResidualBranch(args, logger)
        
        # 初始化残差分支（全局参数）
        self.residual_branch = ResidualBranch(args, word_embeddings, logger)
        self.residual_branch.set_tokenizer(self.frozen_llm.tokenizer)
        
        # 预测头（延迟初始化，因为token_num未知）
        self.prediction_head = None
        
        # 标记本地参数前缀
        self._local_prefixes = ('non_residual_branch.',)
        
        self._log("="*60)
        self._log("✓ FedResLLM 初始化完成")
        self._print_architecture()
        self._log("="*60)
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[FedResLLM] " + msg)
    
    def _print_architecture(self):
        """打印模型架构信息"""
        try:
            def count_params(module):
                count = 0
                for p in module.parameters():
                    try:
                        if p.numel() > 0:
                            count += p.numel()
                    except:
                        pass
                return count

            total_params = count_params(self)
            trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad and p.numel() > 0)
            frozen_params = total_params - trainable_params

            self._log("模型架构:")
            self._log("  - 非残差分支: {:,} 参数 [本地，不聚合]".format(
                count_params(self.non_residual_branch)))
            self._log("  - 残差分支: {:,} 参数 [全局，聚合]".format(
                count_params(self.residual_branch)))
            self._log("  - 冻结LLM: {:,} 参数 [冻结，不训练]".format(
                count_params(self.frozen_llm)))

            if total_params > 0:
                self._log("  - 总参数: {:,}".format(total_params))
                self._log("  - 可训练: {:,} ({:.2f}%)".format(
                    trainable_params, trainable_params/total_params*100))
                self._log("  - 冻结: {:,} ({:.2f}%)".format(
                    frozen_params, frozen_params/total_params*100))
        except Exception as e:
            self._log(f"  - 参数统计: 将在首次前向传播后完成")
    
    def decompose_input(self, batch_x, batch_y=None):
        """
        ✅ 修复：统一分解逻辑，推理时扩展序列避免边界效应
        
        输入:
            batch_x: [batch, seq_len, channels] 输入序列
            batch_y: [batch, pred_len, channels] 未来序列（可选）
        
        输出:
            trend_series, trend_future, residual_series, residual_future
        """
        self._log("开始序列分解: input={}, future={}".format(
            tuple(batch_x.shape), tuple(batch_y.shape) if batch_y is not None else None))
        
        if batch_y is not None:
            # ✅ 训练/验证模式：拼接完整序列分解
            full_series = torch.cat([batch_x, batch_y], dim=1)
            trend_full, residual_full = self.non_residual_branch.extract_trend(full_series)
            
            trend_series = trend_full[:, :batch_x.shape[1], :]
            trend_future = trend_full[:, batch_x.shape[1]:, :]
            residual_series = residual_full[:, :batch_x.shape[1], :]
            residual_future = residual_full[:, batch_x.shape[1]:, :]
            
            self._log("✓ 训练模式分解: trend_series={}, trend_future={}, "
                     "residual_series={}, residual_future={}".format(
                tuple(trend_series.shape), tuple(trend_future.shape),
                tuple(residual_series.shape), tuple(residual_future.shape)))
            
            return trend_series, trend_future, residual_series, residual_future
        else:
            # ✅ 推理模式：扩展序列后分解（避免边界效应）
            pred_len = self.args.pred_len
            last_vals = batch_x[:, -1:, :].repeat(1, pred_len, 1)
            extended_series = torch.cat([batch_x, last_vals], dim=1)
            
            # 分解扩展后的序列
            trend_full, residual_full = self.non_residual_branch.extract_trend(extended_series)
            
            # 只使用历史部分
            trend_series = trend_full[:, :batch_x.shape[1], :]
            residual_series = residual_full[:, :batch_x.shape[1], :]
            
            self._log("✓ 推理模式分解（扩展）: trend_series={}, residual_series={}".format(
                tuple(trend_series.shape), tuple(residual_series.shape)))
            
            return trend_series, None, residual_series, None
    
    def forward_non_residual_branch(self, batch_x, trend_series):
        """非残差分支前向"""
        self._log("→ 非残差分支前向...")
        trend_pred, _ = self.non_residual_branch(batch_x, trend_series)
        return trend_pred
    
    def forward_residual_branch(self, residual_inp, mask, seq_len, stride):
        """残差分支前向"""
        self._log("→ 残差分支前向...")
        
        # Step 1: 残差编码 + VQ + 提示
        inputs_embeds, means, stdev, n_vars, vq_losses = self.residual_branch(
            residual_inp, mask, seq_len, stride)
        
        # Step 2: LLM推理
        self._log("→ LLM推理...")
        hidden_states = self.frozen_llm(inputs_embeds)
        
        # Step 3: 预测头
        if self.prediction_head is None:
            self._log("→ 初始化预测头: token_num={}".format(hidden_states.shape[1]))
            self.prediction_head = PredictionHead(
                d_model=self.args.d_model,
                token_num=hidden_states.shape[1],
                max_backcast_len=self.args.max_backcast_len,
                max_forecast_len=self.args.max_forecast_len,
                dec_head_dropout=self.args.dec_head_dropout,
                logger=self.logger
            ).to(self.args.device)
        
        residual_pred = self.prediction_head(hidden_states, means, stdev, n_vars)
        
        return residual_pred, vq_losses
    
    def forward(self, batch_x, batch_y=None, mask=None, mode='train'):
        """
        ✅ 完整前向传播（修复版）
        
        修复内容：
        1. 统一分解逻辑（只在这里分解）
        2. 推理时扩展序列
        3. 添加残差损失计算
        """
        self._log("")
        self._log("="*60)
        self._log("前向传播开始 [mode={}]".format(mode))
        self._log("="*60)

        # ✅ Step 1: 统一分解
        if mode == 'train':
            trend_series, trend_future, residual_series, residual_future = \
                self.decompose_input(batch_x, batch_y)
        else:
            trend_series, _, residual_series, _ = self.decompose_input(batch_x, None)

        # Step 2: 生成掩码
        if mask is None:
            b, t, n = batch_x.shape
            if self.args.mask_rate > 0:
                mask = torch.rand((b, t, n)).to(self.args.device)
                mask[mask < self.args.mask_rate] = 0
                mask[mask >= self.args.mask_rate] = 1
            else:
                mask = torch.ones((b, t, n)).to(self.args.device)

        # Step 3: 非残差分支（趋势）
        with torch.no_grad():
            trend_pred_detached, _ = self.non_residual_branch(batch_x, trend_series)

        # Step 4: 残差分支
        residual_inp_masked = residual_series.masked_fill(mask == 0, 0)
        residual_pred, vq_losses = self.forward_residual_branch(
            residual_inp_masked, mask, self.args.seq_len, self.args.stride)

        # Step 5: 合并预测
        f_dim = -1 if self.args.features == 'MS' else 0

        # 提取预测段
        if self.args.max_backcast_len == 0:
            residual_pred_slice = residual_pred[:, :self.args.pred_len, f_dim:]
        elif self.args.max_forecast_len == 0:
            residual_pred_slice = residual_pred[:, self.args.max_backcast_len - self.args.seq_len:, f_dim:]
        else:
            residual_pred_slice = residual_pred[:,
                self.args.max_backcast_len:self.args.max_backcast_len + self.args.pred_len, f_dim:]

        trend_pred_slice = trend_pred_detached[:, :self.args.pred_len, f_dim:]
        combined_pred = trend_pred_slice + residual_pred_slice
        
        self._log("✓ 预测合并: trend={} + residual={}= combined={}".format(
            tuple(trend_pred_slice.shape), tuple(residual_pred_slice.shape),
            tuple(combined_pred.shape)))

        predictions = {
            'combined': combined_pred,
            'trend': trend_pred_slice,
            'residual': residual_pred_slice
        }

        # ✅ Step 6: 损失计算（包含残差损失）
        losses = None
        if mode == 'train' and batch_y is not None:
            # 趋势损失
            trend_pred_grad, _ = self.non_residual_branch(batch_x, trend_series)
            trend_loss = self.non_residual_branch.compute_loss(
                trend_pred_grad, trend_future, self.args.features)
            
            # ✅ 残差损失（使用内部分解的residual_future）
            residual_target = residual_future[..., f_dim:]
            
            # 对齐长度
            pred_len = min(residual_pred_slice.shape[1], residual_target.shape[1])
            residual_loss = nn.MSELoss()(
                residual_pred_slice[:, :pred_len, :],
                residual_target[:, :pred_len, :]
            )
            
            losses = {
                'trend_loss': trend_loss,
                'residual_loss': residual_loss,  # ✅ 新增
                'vq_commit': vq_losses[0],
                'vq_codebook': vq_losses[1]
            }
            
            self._log("✓ 损失: trend={:.6f}, residual={:.6f}, vq_commit={:.6f}, vq_codebook={:.6f}".format(
                trend_loss.item(), residual_loss.item(), 
                vq_losses[0].item(), vq_losses[1].item()))

        self._log("="*60)
        self._log("前向传播完成")
        self._log("="*60)
        self._log("")

        return predictions, losses

    def get_global_state(self):
        """获取全局参数"""
        state = self.state_dict()
        return {k: v for k, v in state.items() if not k.startswith(self._local_prefixes)}

    def get_local_state(self):
        """获取本地参数"""
        state = self.state_dict()
        return {k: v for k, v in state.items() if k.startswith(self._local_prefixes)}

    def load_global_state(self, global_state):
        """加载全局参数"""
        if global_state is None:
            return
        current = self.state_dict()
        for k, v in global_state.items():
            if k in current and not k.startswith(self._local_prefixes):
                current[k] = v
        self.load_state_dict(current)

    def load_local_state(self, local_state):
        """加载本地参数"""
        if local_state is None:
            return
        current = self.state_dict()
        for k, v in local_state.items():
            if k in current and k.startswith(self._local_prefixes):
                current[k] = v
        self.load_state_dict(current)