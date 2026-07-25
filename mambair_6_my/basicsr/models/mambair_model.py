import torch
from torch.nn import functional as F

from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.models.sr_model import SRModel
from basicsr.utils import get_root_logger  # ← 新增导入


@MODEL_REGISTRY.register()
class MambaIRModel(SRModel):
    """MambaIR model for image restoration."""

    # ================= 【新增：监控指标方法】=================
    def optimize_parameters(self, current_iter):
        """重写父类 optimize_parameters，在训练步骤后追加频域监控"""
        # 调用父类标准训练流程（只传 current_iter）
        super().optimize_parameters(current_iter)
        
        # 每 print_freq 迭代采集并打印频域分支状态
        print_freq = self.opt['logger'].get('print_freq', 200)
        if current_iter % print_freq == 0 and current_iter > 0:
            freq_info = self._collect_freq_gate_info()
            if freq_info:
                logger = get_root_logger()
                logger.info(
                    f"[FreqMonitor] Iter {current_iter:6d} | "
                    f"scalar={freq_info['scalar']:.3f} | "
                    f"ch_mean={freq_info['channel_mean']:.3f} | "
                    f"sp_mean={freq_info['spatial_mean']:.3f} | "
                    f"enh_norm={freq_info['enhanced_norm']:.6f}"
                )
                
                # 写入 TensorBoard（如果 self 有 tb_logger 属性）
                tb_logger = getattr(self, 'tb_logger', None)
                if tb_logger is not None:
                    tb_logger.add_scalar('Freq/scalar_gate', freq_info['scalar'], current_iter)
                    tb_logger.add_scalar('Freq/channel_gate_mean', freq_info['channel_mean'], current_iter)
                    tb_logger.add_scalar('Freq/spatial_gate_mean', freq_info['spatial_mean'], current_iter)
                    tb_logger.add_scalar('Freq/enhanced_norm', freq_info['enhanced_norm'], current_iter)

    def _collect_freq_gate_info(self):
        """遍历所有 ResidualGroup，收集启用频域分支的层的门控信息"""
        if not hasattr(self.net_g, 'layers'):
            return None
        
        info_list = []
        for i, layer in enumerate(self.net_g.layers):
            if hasattr(layer, 'freq_enhance') and layer.freq_enhance is not None:
                g = layer.freq_enhance.last_gate_info
                if g:  # 确保已执行过 forward
                    info_list.append(g)
        
        if not info_list:
            return None
        
        # 对所有频域层取平均
        n = len(info_list)
        return {
            'scalar': sum(d['scalar'] for d in info_list) / n,
            'channel_mean': sum(d['channel_mean'] for d in info_list) / n,
            'spatial_mean': sum(d['spatial_mean'] for d in info_list) / n,
            'enhanced_norm': sum(d['enhanced_norm'] for d in info_list) / n,
        }

    # ================= 原有 test() 方法保持不变 =================
    def test(self):
        _, C, h, w = self.lq.size()
        split_token_h = h // 200 + 1
        split_token_w = w // 200 + 1
        mod_pad_h, mod_pad_w = 0, 0
        if h % split_token_h != 0:
            mod_pad_h = split_token_h - h % split_token_h
        if w % split_token_w != 0:
            mod_pad_w = split_token_w - w % split_token_w
        img = F.pad(self.lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        _, _, H, W = img.size()
        split_h = H // split_token_h
        split_w = W // split_token_w
        shave_h = split_h // 10
        shave_w = split_w // 10
        scale = self.opt.get('scale', 1)
        ral = H // split_h
        row = W // split_w
        slices = []
        for i in range(ral):
            for j in range(row):
                if i == 0 and i == ral - 1:
                    top = slice(i * split_h, (i + 1) * split_h)
                elif i == 0:
                    top = slice(i*split_h, (i+1)*split_h+shave_h)
                elif i == ral - 1:
                    top = slice(i*split_h-shave_h, (i+1)*split_h)
                else:
                    top = slice(i*split_h-shave_h, (i+1)*split_h+shave_h)
                if j == 0 and j == row - 1:
                    left = slice(j*split_w, (j+1)*split_w)
                elif j == 0:
                    left = slice(j*split_w, (j+1)*split_w+shave_w)
                elif j == row - 1:
                    left = slice(j*split_w-shave_w, (j+1)*split_w)
                else:
                    left = slice(j*split_w-shave_w, (j+1)*split_w+shave_w)
                temp = (top, left)
                slices.append(temp)
        img_chops = []
        for temp in slices:
            top, left = temp
            img_chops.append(img[..., top, left])
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                outputs = []
                for chop in img_chops:
                    out = self.net_g_ema(chop)
                    outputs.append(out)
                _img = torch.zeros(1, C, H * scale, W * scale, device=self.lq.device)
                for i in range(ral):
                    for j in range(row):
                        top = slice(i * split_h * scale, (i + 1) * split_h * scale)
                        left = slice(j * split_w * scale, (j + 1) * split_w * scale)
                        if i == 0:
                            _top = slice(0, split_h * scale)
                        else:
                            _top = slice(shave_h*scale, (shave_h+split_h)*scale)
                        if j == 0:
                            _left = slice(0, split_w*scale)
                        else:
                            _left = slice(shave_w*scale, (shave_w+split_w)*scale)
                        _img[..., top, left] = outputs[i * row + j][..., _top, _left]
                self.output = _img
        else:
            self.net_g.eval()
            with torch.no_grad():
                outputs = []
                for chop in img_chops:
                    out = self.net_g(chop)
                    outputs.append(out)
                _img = torch.zeros(1, C, H * scale, W * scale, device=self.lq.device)
                for i in range(ral):
                    for j in range(row):
                        top = slice(i * split_h * scale, (i + 1) * split_h * scale)
                        left = slice(j * split_w * scale, (j + 1) * split_w * scale)
                        if i == 0:
                            _top = slice(0, split_h * scale)
                        else:
                            _top = slice(shave_h * scale, (shave_h + split_h) * scale)
                        if j == 0:
                            _left = slice(0, split_w * scale)
                        else:
                            _left = slice(shave_w * scale, (shave_w + split_w) * scale)
                        _img[..., top, left] = outputs[i * row + j][..., _top, _left]
                self.output = _img
            self.net_g.train()
        _, _, h, w = self.output.size()
        self.output = self.output[:, :, 0:h - mod_pad_h * scale, 0:w - mod_pad_w * scale]