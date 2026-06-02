# -*- coding: utf-8 -*-
import torch
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_


# from onmt.utils import use_gpu


def use_gpu(opt):
    """
    创建一个布尔值，表示是否使用GPU
    """
    return (hasattr(opt, 'gpu_ranks') and len(opt.gpu_ranks) > 0) or \
           (hasattr(opt, 'gpu') and opt.gpu > -1)


def build_optim(model, opt, checkpoint):
    """ 构建优化器 """
    saved_optimizer_state_dict = None

    if opt.train_from:
        optim = checkpoint['optim']
        # 我们需要保存optim.optimizer.state_dict()的副本，以便在本方法的第2阶段设置优化器状态，
        # 因为optim.set_parameters(model.parameters())方法会覆盖optim.optimizer，
        # 以及其中存储在optim.optimizer.state_dict()中的值
        saved_optimizer_state_dict = optim.optimizer.state_dict()
    else:
        optim = Optimizer(
            opt.optim, opt.learning_rate, opt.max_grad_norm,
            lr_decay=opt.learning_rate_decay,
            start_decay_steps=opt.start_decay_steps,
            decay_steps=opt.decay_steps,
            beta1=opt.adam_beta1,
            beta2=opt.adam_beta2,
            adagrad_accum=opt.adagrad_accumulator_init,
            decay_method=opt.decay_method,
            warmup_steps=opt.warmup_steps)

    # 第1阶段：
    # 本质上，optim.set_parameters()使用model.parameters()作为参数重新创建优化器，
    # 这些参数将存储在torch优化器类的optim.optimizer.param_groups字段中。
    # 重要的是，此方法尚未加载优化器状态，因为它本质上是使用空的优化器状态和
    # 来自模型的参数构建一个新的优化器。
    optim.set_parameters(model.named_parameters())

    if opt.train_from:
        # 第2阶段：在这个阶段，只有在从检查点加载优化器时才会执行，
        # 我们将saved_optimizer_state_dict加载到重新创建的优化器中，
        # 以设置之前为空的optim.optimizer.state字段。为此，我们使用存储在
        # "saved_optimizer_state_dict"变量中的优化器状态。
        # 另请参见：https://github.com/pytorch/pytorch/issues/2830
        optim.optimizer.load_state_dict(saved_optimizer_state_dict)
        # 如果适用，将状态值转换回cuda类型
        if use_gpu(opt):
            for state in optim.optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.cuda()

        # 我们要确保在加载现有模型时，我们确实有一个非空的优化器状态。
        # 对于Adam，情况至少应该是这样，它会保存"exp_avg"和"exp_avg_sq"状态
        # （梯度和平方梯度值的指数移动平均值）
        if (optim.method == 'adam') and (len(optim.optimizer.state) < 1):
            raise RuntimeError(
                "错误：从现有模型加载了Adam优化器，但优化器状态为空")

    return optim


class MultipleOptimizer(object):
    """ 实现稀疏adam所需的多个优化器 """

    def __init__(self, op):
        """ 初始化多个优化器 """
        self.optimizers = op

    def zero_grad(self):
        """ 清除所有优化器的梯度 """
        for op in self.optimizers:
            op.zero_grad()

    def step(self):
        """ 执行所有优化器的一步更新 """
        for op in self.optimizers:
            op.step()

    @property
    def state(self):
        """ 获取所有优化器的状态 """
        return {k: v for op in self.optimizers for k, v in op.state.items()}

    def state_dict(self):
        """ 获取所有优化器的状态字典 """
        return [op.state_dict() for op in self.optimizers]

    def load_state_dict(self, state_dicts):
        """ 加载所有优化器的状态字典 """
        assert len(state_dicts) == len(self.optimizers)
        for i in range(len(state_dicts)):
            self.optimizers[i].load_state_dict(state_dicts[i])


class Optimizer(object):
    """
    优化的控制器类。主要是`optim`的轻量级包装器，
    但也可用于实现当前不可用的速率调度。
    还实现了训练RNN所需的必要方法，如梯度操作。

    参数:
      method (:obj:`str`): 优化方法，可选值 [sgd, adagrad, adadelta, adam]
      lr (float): 学习率
      lr_decay (float, optional): 学习率衰减乘数
      start_decay_steps (int, optional): 开始学习率衰减的步骤
      beta1, beta2 (float, optional): adam优化器的参数
      adagrad_accum (float, optional): adagrad优化器的初始化参数
      decay_method (str, option): 自定义衰减选项
      warmup_steps (int, option): `noam`衰减的参数

    我们使用Adam的默认参数，这些参数是由原始论文建议的：
    https://arxiv.org/pdf/1412.6980.pdf
    这些值也被其他已建立的实现使用，例如：
    https://www.tensorflow.org/api_docs/python/tf/train/AdamOptimizer
    https://keras.io/optimizers/
    最近，在论文"Attention is all you need" https://arxiv.org/pdf/1706.03762.pdf中使用了略有不同的值，
    特别是beta2=0.98，但beta2=0.999仍然可以说是更成熟的值，所以我们在这里也使用它
    """

    def __init__(self, method, learning_rate, max_grad_norm,
                 lr_decay=1, start_decay_steps=None, decay_steps=None,
                 beta1=0.9, beta2=0.999,
                 adagrad_accum=0.0,
                 decay_method=None,
                 warmup_steps=4000
                 ):
        self.last_ppl = None
        self.learning_rate = learning_rate
        self.original_lr = learning_rate
        self.max_grad_norm = max_grad_norm
        self.method = method
        self.lr_decay = lr_decay
        self.start_decay_steps = start_decay_steps
        self.decay_steps = decay_steps
        self.start_decay = False
        self._step = 0
        self.betas = [beta1, beta2]
        self.adagrad_accum = adagrad_accum
        self.decay_method = decay_method
        self.warmup_steps = warmup_steps

    def set_parameters(self, params):
        """ 设置优化器的参数 """
        self.params = []
        self.sparse_params = []
        for k, p in params:
            if p.requires_grad:
                if self.method != 'sparseadam' or "embed" not in k:
                    self.params.append(p)
                else:
                    self.sparse_params.append(p)
        if self.method == 'sgd':
            self.optimizer = optim.SGD(self.params, lr=self.learning_rate)
        elif self.method == 'adagrad':
            self.optimizer = optim.Adagrad(self.params, lr=self.learning_rate)
            for group in self.optimizer.param_groups:
                for p in group['params']:
                    self.optimizer.state[p]['sum'] = self.optimizer \
                        .state[p]['sum'].fill_(self.adagrad_accum)
        elif self.method == 'adadelta':
            self.optimizer = optim.Adadelta(self.params, lr=self.learning_rate)
        elif self.method == 'adam':
            self.optimizer = optim.Adam(self.params, lr=self.learning_rate,
                                        betas=self.betas, eps=1e-9)
        elif self.method == 'sparseadam':
            self.optimizer = MultipleOptimizer(
                [optim.Adam(self.params, lr=self.learning_rate,
                            betas=self.betas, eps=1e-8),
                 optim.SparseAdam(self.sparse_params, lr=self.learning_rate,
                                  betas=self.betas, eps=1e-8)])
        else:
            raise RuntimeError("无效的优化方法: " + self.method)

    def _set_rate(self, learning_rate):
        self.learning_rate = learning_rate
        if self.method != 'sparseadam':
            self.optimizer.param_groups[0]['lr'] = self.learning_rate
        else:
            for op in self.optimizer.optimizers:
                op.param_groups[0]['lr'] = self.learning_rate

    def step(self):
        """Update the model parameters based on current gradients.

        Optionally, will employ gradient modification or update learning
        rate.
        """
        self._step += 1

        # Decay method used in tensor2tensor.
        if self.decay_method == "noam":
            self._set_rate(
                self.original_lr *

                min(self._step ** (-0.5),
                    self._step * self.warmup_steps ** (-1.5)))

            # self._set_rate(self.original_lr *self.model_size ** (-0.5) *min(1.0, self._step / self.warmup_steps)*max(self._step, self.warmup_steps)**(-0.5))
        # Decay based on start_decay_steps every decay_steps
        else:
            if ((self.start_decay_steps is not None) and (
                    self._step >= self.start_decay_steps)):
                self.start_decay = True
            if self.start_decay:
                if ((self._step - self.start_decay_steps)
                        % self.decay_steps == 0):
                    self.learning_rate = self.learning_rate * self.lr_decay

        if self.method != 'sparseadam':
            self.optimizer.param_groups[0]['lr'] = self.learning_rate

        if self.max_grad_norm:
            clip_grad_norm_(self.params, self.max_grad_norm)
        self.optimizer.step()
