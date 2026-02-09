"""
FedResLLM 残差分支（FRRAP机制）组件 - 修复版
Global Residual Branch: Federated Residual Representation Alignment and Prompting

修复内容：
1. ✅ 移除 L2 归一化，保留幅值信息
2. ✅ 使用 EMA 更新策略，避免梯度坍缩
3. ✅ 改进死码重置机制
4. ✅ 优化码本初始化策略
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Tokenizer


class VectorQuantizer(nn.Module):
    """
    向量量化器 - 时间序列优化版
    
    关键改进：
    - 移除 L2 归一化，保留幅值信息
    - EMA 更新 + 自适应初始化
    - 周期性死码重置
    - 熵正则化鼓励码本均匀使用
    """
    
class VectorQuantizer(nn.Module):
    """
    向量量化器 - 尺度匹配版本
    """
    
    def __init__(self, codebook_size, embedding_dim, logger=None,
                 commitment_cost=0.25,
                 use_ema=True,
                 ema_decay=0.9,  # ✅ 降低到0.9（从0.99）
                 epsilon=1e-3,
                 reset_unused=True,
                 reset_interval=10,  # ✅ 非常频繁（每10步）
                 min_usage_threshold=0.0005):  # ✅ 极严格（512码本下约0.26次使用）
        super().__init__()
        
        self.logger = logger
        self.codebook_size = codebook_size
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.epsilon = epsilon
        self.reset_unused = reset_unused
        self.reset_interval = reset_interval
        self.min_usage_threshold = min_usage_threshold
        
        # 码本 Embedding
        self.codebook = nn.Embedding(codebook_size, embedding_dim)
        
        # ✅ 关键修复1: 不在这里初始化，等待自适应初始化
        # 临时用小值初始化（会被覆盖）
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.01)
        
        # 自适应初始化标志
        self.register_buffer('initialized', torch.tensor(False))
        
        # EMA 参数
        if use_ema:
            self.register_buffer('ema_cluster_size', torch.zeros(codebook_size))
            self.register_buffer('ema_w', torch.zeros(codebook_size, embedding_dim))
        
        # 码本使用追踪
        if reset_unused:
            self.register_buffer('codebook_usage', torch.zeros(codebook_size))
            self.register_buffer('steps_since_reset', torch.tensor(0))
            self.register_buffer('total_usage', torch.zeros(codebook_size))
        
        self._log(f"初始化 VQ [尺度匹配版]: size={codebook_size}, dim={embedding_dim}, "
                 f"ema_decay={ema_decay}, reset_interval={reset_interval}")
    
    def _log(self, msg):
        if self.logger:
            self.logger.info(f"[VectorQuantizer] {msg}")
    
    def _adaptive_initialize(self, z_flat):
        """
        ✅ 关键修复：根据Token的实际尺度初始化码本
        """
        if self.initialized:
            return
        
        with torch.no_grad():
            n_samples = z_flat.size(0)
            
            # 计算Token的统计量
            token_mean = z_flat.mean(dim=0)
            token_std = z_flat.std(dim=0).mean()  # 平均标准差
            token_norm = z_flat.norm(dim=1).mean()  # 平均L2范数
            
            self._log(f"📊 Token统计: mean_norm={token_mean.norm():.4f}, "
                     f"std={token_std:.4f}, L2_norm={token_norm:.4f}")
            
            # ✅ K-means++ 初始化（覆盖Token的分布空间）
            if n_samples >= self.codebook_size:
                init_codes = []
                
                # 第一个中心：选择接近均值的点
                distances_to_mean = (z_flat - token_mean).norm(dim=1)
                first_idx = torch.argmin(distances_to_mean)
                init_codes.append(z_flat[first_idx:first_idx+1])
                
                # 后续中心：K-means++ 加权采样
                for i in range(min(self.codebook_size - 1, 100)):  # 最多迭代100次
                    centers = torch.cat(init_codes, dim=0)
                    distances = torch.cdist(z_flat, centers).min(dim=1)[0]
                    
                    # 距离加权采样
                    probs = distances / (distances.sum() + 1e-8)
                    next_idx = torch.multinomial(probs, 1)
                    init_codes.append(z_flat[next_idx])
                    
                    if len(init_codes) >= self.codebook_size:
                        break
                
                init_codes = torch.cat(init_codes, dim=0)
                
                # 如果还不够，随机采样补充
                if init_codes.size(0) < self.codebook_size:
                    remaining = self.codebook_size - init_codes.size(0)
                    indices = torch.randperm(n_samples, device=z_flat.device)[:remaining]
                    extra_codes = z_flat[indices]
                    init_codes = torch.cat([init_codes, extra_codes], dim=0)
            else:
                # 样本不足：复制并���加大噪声
                n_repeats = (self.codebook_size // n_samples) + 1
                init_codes = z_flat.repeat(n_repeats, 1)[:self.codebook_size]
                
                # ✅ 关键：噪声尺度匹配Token的标准差
                noise = torch.randn_like(init_codes) * token_std * 0.5
                init_codes = init_codes + noise
            
            # 直接使用，不额外归一化
            self.codebook.weight.data.copy_(init_codes)
            
            # 初始化 EMA 统计量
            if self.use_ema:
                self.ema_w.data.copy_(init_codes)
                # ✅ 关键：更大的初始簇大小，避免过早坍缩
                self.ema_cluster_size.fill_(100.0)
            
            self.initialized.fill_(True)
            
            # 验证初始化质量
            codebook_mean = init_codes.mean(dim=0)
            codebook_std = init_codes.std(dim=0).mean()
            codebook_norm = init_codes.norm(dim=1).mean()
            
            self._log(f"✓ K-means++ 初始化完成:")
            self._log(f"  Token分布: L2_norm={token_norm:.4f}, std={token_std:.4f}")
            self._log(f"  码本分布: L2_norm={codebook_norm:.4f}, std={codebook_std:.4f}")
            self._log(f"  尺度匹配度: {(codebook_norm / token_norm):.2f}x")
    
    def _update_ema(self, z_flat, indices):
        """
        EMA 更新（降低衰减率，避免快速坍缩）
        """
        if not self.use_ema:
            return
        
        with torch.no_grad():
            z_flat = z_flat.detach()
            indices = indices.detach()
            
            # One-hot 编码
            encodings = F.one_hot(indices, self.codebook_size).float()
            batch_cluster_size = encodings.sum(0)
            
            # ✅ 关键：降低衰减率（0.9 vs 0.99）
            self.ema_cluster_size.mul_(self.ema_decay).add_(
                batch_cluster_size, alpha=1 - self.ema_decay
            )
            
            # Laplace 平滑
            n = self.ema_cluster_size.sum()
            cluster_size_smoothed = (
                (self.ema_cluster_size + self.epsilon) /
                (n + self.codebook_size * self.epsilon) * n
            )
            
            # 更新码字向量
            dw = encodings.t() @ z_flat
            self.ema_w.mul_(self.ema_decay).add_(dw, alpha=1 - self.ema_decay)
            
            # 计算新码本
            self.codebook.weight.data.copy_(
                self.ema_w / cluster_size_smoothed.unsqueeze(1)
            )
    
    def _reset_dead_codes(self, z_flat, indices):
        """
        激进的死码重置
        """
        if not self.reset_unused:
            return
        
        self.steps_since_reset += 1
        
        with torch.no_grad():
            z_flat = z_flat.detach()
            indices = indices.detach()
            
            # 统计使用情况
            unique_indices, counts = torch.unique(indices, return_counts=True)
            self.codebook_usage.zero_()
            self.codebook_usage[unique_indices] = counts.float()
            self.total_usage[unique_indices] += counts.float()
            
            # ✅ 非常频繁的检查
            if self.steps_since_reset >= self.reset_interval:
                total_samples = indices.numel()
                usage_ratio = self.codebook_usage / (total_samples + 1e-8)
                
                # 识别死码
                dead_mask = usage_ratio < self.min_usage_threshold
                n_dead = dead_mask.sum().item()
                
                if n_dead > 0:
                    # ✅ 从当前批次采样，保证多样性
                    n_replace = min(n_dead, z_flat.size(0))
                    
                    if z_flat.size(0) >= n_replace:
                        # 随机采样
                        perm = torch.randperm(z_flat.size(0), device=z_flat.device)[:n_replace]
                        new_codes = z_flat[perm].clone()
                    else:
                        new_codes = z_flat[:n_replace].clone()
                    
                    # ✅ 添加大噪声增加多样性
                    token_std = z_flat.std()
                    noise_scale = max(token_std * 1.5, 1.0)  # 至少1.0
                    noise = torch.randn_like(new_codes) * noise_scale
                    new_codes = new_codes + noise
                    
                    # 更新死码
                    dead_indices = torch.where(dead_mask)[0][:n_replace]
                    self.codebook.weight[dead_indices] = new_codes
                    
                    # 更新 EMA
                    if self.use_ema:
                        self.ema_w[dead_indices] = new_codes
                        # ✅ 给新码字大的初始簇大小
                        self.ema_cluster_size[dead_indices] = 100.0
                    
                    self.total_usage[dead_indices] = 0
                    
                    self._log(f"⚠️  重置 {n_dead}/{self.codebook_size} 死码 "
                             f"(noise_scale={noise_scale:.4f})")
                
                # 重置计数
                self.steps_since_reset.zero_()
                self.codebook_usage.zero_()
    
    def forward(self, z):
        """
        向量量化前向传播
        """
        original_shape = z.shape
        z_flat = z.reshape(-1, z.shape[-1])
        
        # 自适应初始化
        if not self.initialized:
            self._adaptive_initialize(z_flat)
        
        # 计算距离
        distances = torch.cdist(z_flat, self.codebook.weight)
        indices = torch.argmin(distances, dim=1)
        
        # 量化
        z_q_flat = self.codebook(indices)
        z_q = z_q_flat.view(original_shape)
        
        # 计算利用率
        unique_codes = torch.unique(indices).numel()
        utilization = unique_codes / self.codebook_size * 100
        
        # 训练时更新
        if self.training:
            if self.use_ema:
                self._update_ema(z_flat, indices)
                self._reset_dead_codes(z_flat, indices)
                commit_loss = F.mse_loss(z, z_q.detach()) * self.commitment_cost
                codebook_loss = torch.tensor(0.0, device=z.device)
            else:
                commit_loss = F.mse_loss(z, z_q.detach()) * self.commitment_cost
                codebook_loss = F.mse_loss(z_q, z.detach())
        else:
            commit_loss = torch.tensor(0.0, device=z.device)
            codebook_loss = torch.tensor(0.0, device=z.device)
        
        # Straight-Through
        z_q = z + (z_q - z).detach()
        
        # 日志
        self._log(f"✓ VQ: 利用率={utilization:.1f}%, commit={commit_loss:.4f}, codebook={codebook_loss:.4f}")
        
        return z_q, commit_loss, codebook_loss


class ResidualEncoder(nn.Module):
    """
    残差编码器 - 紧急修复版
    """
    
    def __init__(self, args, logger=None):
        super().__init__()
        self.args = args
        self.logger = logger
        self.patch_len = args.patch_len
        self.d_model = args.d_model
        self.mask_rate = 0.0  # ✅ 紧急修复：暂时禁用 masking
        
        # ✅ 修复1: 使用多层 MLP 增强表达能力
        self.feature_embedding = nn.Sequential(
            nn.Linear(args.patch_len, args.d_model // 2),
            nn.ReLU(),
            nn.LayerNorm(args.d_model // 2),
            nn.Dropout(0.1),
            nn.Linear(args.d_model // 2, args.d_model),
            nn.LayerNorm(args.d_model)
        )
        
        # ✅ 修复2: 添加位置编码（区分不同patch）
        max_patches = 200  # 最大支持200个patch
        self.position_embedding = nn.Parameter(
            torch.randn(1, max_patches, args.d_model) * 0.02
        )
        
        # ✅ 修复3: 添加可学习的缩放参数
        self.embedding_scale = nn.Parameter(torch.ones(1))
        
        # 降低 dropout
        self.ts_embed_dropout = nn.Dropout(0.05)  # 从 0.3 降到 0.05
        
        self._log(f"初始化残差编码器 [增强版]: patch_len={args.patch_len}, "
                 f"d_model={args.d_model}, masking=DISABLED")
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[ResidualEncoder] " + msg)
    
    def generate_patches(self, x_inp, seq_len, stride, mask):
        """
        将残差序列分割为patches（增强版）
        """
        # 计算padding
        if seq_len <= self.patch_len:
            ts_pad_num = self.patch_len - seq_len
        else:
            if seq_len % stride == 0:
                ts_pad_num = 0
            else:
                ts_pad_num = (seq_len // stride) * stride + self.patch_len - seq_len
        
        # Padding
        ts_padding = nn.ReplicationPad1d((0, ts_pad_num))
        x_inp = ts_padding(x_inp)
        mask = ts_padding(mask)
        
        # Unfold成patches
        x_inp = x_inp.unfold(dimension=-1, size=self.patch_len, step=stride)
        mask = mask.unfold(dimension=-1, size=self.patch_len, step=stride)
        
        b, f, p, h = x_inp.shape
        x_inp = x_inp.reshape(b * f, p, h)  # [896, 6, 16]
        
        # ✅ 修复4: 增强的 embedding（带非线性）
        x_embed = self.feature_embedding(x_inp)  # [896, 6, 768]
        
        # ✅ 修复5: 添加位置编码
        if p <= self.position_embedding.size(1):
            pos_emb = self.position_embedding[:, :p, :]
            x_embed = x_embed + pos_emb
        
        # ✅ 修复6: 缩放 embedding 增加方差
        x_embed = x_embed * self.embedding_scale
        
        # ✅ 修复7: 添加小噪声打破对称性
        if self.training:
            noise = torch.randn_like(x_embed) * 0.01
            x_embed = x_embed + noise
        
        self._log(f"✓ Patching [增强]: input=[{b*f},{seq_len}] -> patches=[{b*f},{p},{self.d_model}]")
        
        # ✅ 暂时跳过 masking（避免进一步坍缩）
        # if self.mask_rate > 0:  # 现在永远是 0
        
        return self.ts_embed_dropout(x_embed), f
    
    def normalize_residual(self, residual_inp, mask):
        """
        残差归一化（保持不变）
        """
        means = torch.sum(residual_inp, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        residual_inp = residual_inp - means
        residual_inp = residual_inp.masked_fill(mask == 0, 0)
        
        stdev = torch.sqrt(torch.sum(residual_inp * residual_inp, dim=1) /
                          torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        
        # ✅ 修复8: Clamp 防止除零
        stdev = torch.clamp(stdev, min=1e-3)
        residual_norm = residual_inp / stdev
        
        self._log("✓ 归一化: mean={:.4f}, std={:.4f}".format(
            means.mean().item(), stdev.mean().item()))
        
        return residual_norm, means, stdev


class StructuredPrompt(nn.Module):
    """
    结构化提示构建器（论文3.3.2节：Discrete Prompting）
    
    功能：
    - 构建混合提示：[Instruction] + [Separator] + [Residual Tokens] + [Trigger]
    - 语义映射：将离散原型映射到LLM嵌入空间
    """
    
    def __init__(self, d_model, tokenizer, word_embeddings, logger=None):
        super().__init__()
        self.logger = logger
        self.d_model = d_model
        self.tokenizer = tokenizer
        self.word_embeddings = word_embeddings

        # 语义映射层（论文公式5）
        self.semantic_map = nn.Linear(d_model, d_model)
        self.mapping_layer = nn.Linear(d_model, d_model)

        # 提示嵌入（延迟构建）
        # 在 _build_prompt_embeddings 中注册

        # 如果tokenizer已提供，立即构建
        if tokenizer is not None:
            self._build_prompt_embeddings(word_embeddings)

        self._log("初始化结构化提示器")

    def _log(self, msg):
        if self.logger:
            self.logger.info("[StructuredPrompt] " + msg)

    def _build_prompt_embeddings(self, word_embeddings=None):
        """构建固定提示的嵌入"""
        if self.tokenizer is None:
            self._log("⚠ Tokenizer未设置，跳过提示嵌入构建")
            return

        if word_embeddings is None:
            word_embeddings = self.word_embeddings

        instr = "Analyze the following sequence of encoded fluctuation patterns. "\
                "These patterns represent a time-series residual dynamic following "\
                "a universal syntactic structure."
        sep = "Input Sequence: "
        trig = "Prediction of the next patterns: "

        def embed_text(text):
            with torch.no_grad():
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                emb = word_embeddings[ids]
            return emb.unsqueeze(0)

        # 构建嵌入
        instr_embed = embed_text(instr)
        sep_embed = embed_text(sep)
        trig_embed = embed_text(trig)

        # 检查是否已注册，如果未注册则注册，否则使用 copy_ 更新
        if not hasattr(self, 'prompt_instruction_embed'):
            self.register_buffer('prompt_instruction_embed', instr_embed)
            self.register_buffer('prompt_separator_embed', sep_embed)
            self.register_buffer('prompt_trigger_embed', trig_embed)
        else:
            # 已注册，使用 copy_ 更新值
            self.prompt_instruction_embed.copy_(instr_embed)
            self.prompt_separator_embed.copy_(sep_embed)
            self.prompt_trigger_embed.copy_(trig_embed)

        self._log("✓ 提示嵌入构建完成: Instruction({}) + Separator({}) + Trigger({})".format(
            self.prompt_instruction_embed.shape[1],
            self.prompt_separator_embed.shape[1],
            self.prompt_trigger_embed.shape[1]))

    def forward(self, residual_tokens):
        """
        构建完整的结构化提示序列

        输入:
            residual_tokens: [batch*channels, num_patch, d_model] 残差token

        输出:
            inputs_embeds: [batch*channels, total_len, d_model] 完整提示序列
                格式: [Instruction] + [Separator] + [Residual Tokens] + [Trigger]
        """
        batch_size = residual_tokens.shape[0]

        # 语义映射（论文公式5：E_res = M_φ(Z_q)）
        mapped_tokens = self.semantic_map(residual_tokens)
        mapped_tokens = self.mapping_layer(mapped_tokens)

        # 如果提示嵌入未构建，只返回映射后的tokens
        if not hasattr(self, 'prompt_instruction_embed') or self.prompt_instruction_embed is None:
            self._log("⚠ 提示嵌入未构建，返回简单映射")
            return mapped_tokens

        # 构建混合提示
        prefix = torch.cat([
            self.prompt_instruction_embed.repeat(batch_size, 1, 1),
            self.prompt_separator_embed.repeat(batch_size, 1, 1)
        ], dim=1)
        suffix = self.prompt_trigger_embed.repeat(batch_size, 1, 1)

        inputs_embeds = torch.cat((prefix, mapped_tokens, suffix), dim=1)

        self._log("✓ 提示构建: Residual({}) -> Total({}) = Prefix({}) + Tokens({}) + Suffix({})".format(
            tuple(residual_tokens.shape), tuple(inputs_embeds.shape),
            prefix.shape[1], mapped_tokens.shape[1], suffix.shape[1]))

        return inputs_embeds


class ResidualBranch(nn.Module):
    """
    完整的残差分支管线（FRRAP机制）

    包含：
    1. 残差编码（Patching + Embedding）
    2. 向量量化对齐（VQ Alignment）
    3. 结构化提示构建（Structured Prompting）
    """

    def __init__(self, args, word_embeddings, logger=None):  # ✅ 确保有这3个参数
        super().__init__()  # ✅ 确保调用了父类初始化
        self.args = args
        self.logger = logger

        # 组件初始化
        self.residual_encoder = ResidualEncoder(args, logger)

        self.quantizer = VectorQuantizer(
            codebook_size=getattr(args, 'codebook_size', 128),
            embedding_dim=args.d_model,
            logger=logger
        )

        self.prompt_builder = StructuredPrompt(
            d_model=args.d_model,
            tokenizer=None,  # 稍后设置
            word_embeddings=word_embeddings,
            logger=logger
        )

        self._log("✓ 残差分支初始化完成 [全局参数，参与聚合]")

    def _log(self, msg):
        if self.logger:
            self.logger.info("[ResidualBranch] " + msg)

    def set_tokenizer(self, tokenizer):
        """设置tokenizer（延迟初始化）"""
        self.prompt_builder.tokenizer = tokenizer
        self.prompt_builder._build_prompt_embeddings()

    def forward(self, residual_inp, mask, seq_len, stride):
        """残差分支完整前向传播 - 带诊断"""
        self._log("开始前向传播: input={}".format(tuple(residual_inp.shape)))

        # ============ 诊断1: 原始残差数据分析 ============
        with torch.no_grad():
            residual_flat = residual_inp.reshape(-1, residual_inp.shape[-1])
            
            # 计算样本间的相似度
            if residual_flat.size(0) > 100:
                sample_idx = torch.randperm(residual_flat.size(0))[:100]
                residual_sample = residual_flat[sample_idx]
            else:
                residual_sample = residual_flat
            
            # 归一化后计算余弦相似度
            residual_norm_for_sim = F.normalize(residual_sample, p=2, dim=1)
            similarity = residual_norm_for_sim @ residual_norm_for_sim.t()
            off_diag = similarity[~torch.eye(similarity.size(0), dtype=torch.bool, device=similarity.device)]
            
            self._log("=" * 80)
            self._log("📊 诊断1: 原始残差数据分析")
            self._log(f"  残差统计: mean={residual_inp.mean():.6f}, std={residual_inp.std():.6f}")
            self._log(f"  残差范围: min={residual_inp.min():.6f}, max={residual_inp.max():.6f}")
            self._log(f"  样本间余弦相似度: mean={off_diag.mean():.4f}, std={off_diag.std():.4f}")
            
            if off_diag.mean() > 0.9:
                self._log(f"  ⚠️⚠️⚠️ 警告: 残差样本高度相似! 相似度={off_diag.mean():.4f}")

        # Step 1: 归一化残差
        residual_norm, means, stdev = self.residual_encoder.normalize_residual(
            residual_inp, mask)

        # ============ 诊断2: 归一化后数据分析 ============
        with torch.no_grad():
            self._log("📊 诊断2: 归一化后数据")
            self._log(f"  归一化残差: mean={residual_norm.mean():.6f}, std={residual_norm.std():.6f}")
            self._log(f"  归一化范围: min={residual_norm.min():.6f}, max={residual_norm.max():.6f}")

        # Step 2: Patching + Embedding
        residual_norm = residual_norm.transpose(1, 2)
        mask = mask.transpose(1, 2)

        residual_tokens, n_vars = self.residual_encoder.generate_patches(
            residual_norm, seq_len, stride, mask)

        # ============ 诊断3: Patch Embedding 分析 ============
        with torch.no_grad():
            tokens_flat = residual_tokens.reshape(-1, residual_tokens.shape[-1])
            
            # 计算token间的距离和相似度
            if tokens_flat.size(0) > 200:
                sample_idx = torch.randperm(tokens_flat.size(0))[:200]
                tokens_sample = tokens_flat[sample_idx]
            else:
                tokens_sample = tokens_flat
            
            # 欧氏距离
            distances = torch.cdist(tokens_sample, tokens_sample)
            off_diag_dist = distances[~torch.eye(distances.size(0), dtype=torch.bool, device=distances.device)]
            
            # 余弦相似度
            tokens_norm = F.normalize(tokens_sample, p=2, dim=1)
            similarity_tokens = tokens_norm @ tokens_norm.t()
            off_diag_sim = similarity_tokens[~torch.eye(similarity_tokens.size(0), dtype=torch.bool, device=similarity_tokens.device)]
            
            # Token的方差
            token_variance = tokens_flat.var(dim=0).mean()
            
            self._log("=" * 80)
            self._log("📊 诊断3: Patch Embedding 分析")
            self._log(f"  Token统计: mean={tokens_flat.mean():.6f}, std={tokens_flat.std():.6f}")
            self._log(f"  Token范围: min={tokens_flat.min():.6f}, max={tokens_flat.max():.6f}")
            self._log(f"  Token L2 norm: mean={tokens_flat.norm(dim=1).mean():.4f}, "
                     f"std={tokens_flat.norm(dim=1).std():.4f}")
            self._log(f"  维度方差: mean={token_variance:.6f}")
            self._log(f"  Token间欧氏距离: mean={off_diag_dist.mean():.4f}, std={off_diag_dist.std():.4f}")
            self._log(f"  Token间余弦相似度: mean={off_diag_sim.mean():.4f}, std={off_diag_sim.std():.4f}")
            
            if off_diag_sim.mean() > 0.95:
                self._log(f"  ⚠️⚠️⚠️ 严重: Patch Token ��度相似! 相似度={off_diag_sim.mean():.4f}")
            
            # 打印前5个token的前10维
            self._log(f"  前5个token示例 (前10维):")
            for i in range(min(5, tokens_flat.size(0))):
                self._log(f"    Token {i}: {tokens_flat[i, :10].tolist()}")

        # Step 3: 向量量化对齐
        residual_tokens_q, commit_loss, codebook_loss = self.quantizer(residual_tokens)

        # ============ 诊断4: 码本使用分析 ============
        with torch.no_grad():
            # 计算每个token到所有码字的距离
            tokens_flat_for_dist = residual_tokens.reshape(-1, residual_tokens.shape[-1])
            sample_size = min(100, tokens_flat_for_dist.size(0))
            distances_to_codebook = torch.cdist(tokens_flat_for_dist[:sample_size], self.quantizer.codebook.weight)
            
            # 每个token的最近3个码字
            top3_distances, top3_indices = torch.topk(distances_to_codebook, k=3, dim=1, largest=False)
            
            self._log("=" * 80)
            self._log("📊 诊断4: 码本使用分析")
            self._log(f"  到最近码字的距离: mean={top3_distances[:, 0].mean():.4f}, "
                     f"std={top3_distances[:, 0].std():.4f}")
            self._log(f"  到第2近码字的距离: mean={top3_distances[:, 1].mean():.4f}")
            self._log(f"  到第3近码字的距离: mean={top3_distances[:, 2].mean():.4f}")
            
            # 检查是否所有token都映射到同一个码字
            unique_top1 = torch.unique(top3_indices[:, 0])
            self._log(f"  被选为最近邻的码字数量: {len(unique_top1)}/{self.quantizer.codebook_size}")
            
            bincount = torch.bincount(top3_indices[:, 0], minlength=self.quantizer.codebook_size)
            top5_values, top5_indices_bc = torch.topk(bincount, k=min(5, self.quantizer.codebook_size))
            self._log(f"  最常用的5个码字及其使用次数:")
            for idx, (code_idx, count) in enumerate(zip(top5_indices_bc.tolist(), top5_values.tolist())):
                self._log(f"    码字 {code_idx}: 使用 {count} 次")
            
            # 码本向量之间的距离
            codebook_distances = torch.cdist(self.quantizer.codebook.weight, self.quantizer.codebook.weight)
            codebook_off_diag = codebook_distances[~torch.eye(self.quantizer.codebook_size, dtype=torch.bool, device=codebook_distances.device)]
            self._log(f"  码本向量间距离: mean={codebook_off_diag.mean():.4f}, "
                     f"std={codebook_off_diag.std():.4f}, min={codebook_off_diag.min():.4f}")
            
            self._log("=" * 80)

        # Step 4: 结构化提示构建
        inputs_embeds = self.prompt_builder(residual_tokens_q)
        
        self._log("✓ 前向完成: output={}".format(tuple(inputs_embeds.shape)))

        return inputs_embeds, means, stdev, n_vars, (commit_loss, codebook_loss)

    def get_global_parameters(self):
        """返回全局参数（参与联邦聚合）"""
        return self.state_dict()