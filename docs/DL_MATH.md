# Math for Deep Learning

The must-know math behind the models in this repo, with short derivations. All formulas use GitHub math ($...$ inline, $$...$$ display). Code that checks several of these numerically lives in [concepts_code/](../concepts_code/README.md).

> Related: [Concepts cheat sheet](./DL_CONCEPTS_CHEATSHEET.md) · [Must-know concepts](./MUST_KNOW_CONCEPTS.md) · [Interview Part C (math questions)](./DL_INTERVIEW_QUESTIONS.md#part-c-math-coding-scenarios-and-recent-topics) · [Roadmap](../ROADMAP.md)

## Contents

1. [Vectors, matrices and shapes](#1-vectors-matrices-and-shapes)
2. [Derivatives and the chain rule](#2-derivatives-and-the-chain-rule)
3. [Gradients and Jacobians](#3-gradients-and-jacobians)
4. [Loss functions: MSE, BCE, cross-entropy](#4-loss-functions-mse-bce-cross-entropy)
5. [Softmax + cross-entropy gradient](#5-softmax--cross-entropy-gradient)
6. [Backpropagation for a 2-layer network](#6-backpropagation-for-a-2-layer-network)
7. [Gradient descent, momentum and Adam](#7-gradient-descent-momentum-and-adam)
8. [Normalization: BatchNorm and LayerNorm](#8-normalization-batchnorm-and-layernorm)
9. [Convolution arithmetic](#9-convolution-arithmetic)
10. [RNN and LSTM equations](#10-rnn-and-lstm-equations)
11. [Scaled dot-product attention](#11-scaled-dot-product-attention)
12. [Positional encoding](#12-positional-encoding)
13. [Initialization and regularization math](#13-initialization-and-regularization-math)
14. [KL divergence and the VAE ELBO](#14-kl-divergence-and-the-vae-elbo)
15. [GAN minimax objective](#15-gan-minimax-objective)

---

## 1. Vectors, matrices and shapes

- A vector $\mathbf x\in\mathbb R^{n}$; a matrix $W\in\mathbb R^{m\times n}$; a batch of inputs $X\in\mathbb R^{B\times n}$ (one row per sample).
- Matrix product: $(A B)_{ij}=\sum_k A_{ik}B_{kj}$, defined when $A$ is $m\times k$ and $B$ is $k\times n$; the result is $m\times n$.
- Dot product: $\mathbf a\cdot\mathbf b=\sum_i a_i b_i=\lVert\mathbf a\rVert\lVert\mathbf b\rVert\cos\theta$. Cosine similarity is $\dfrac{\mathbf a\cdot\mathbf b}{\lVert\mathbf a\rVert\lVert\mathbf b\rVert}$.
- A dense layer on a batch: $Y = XW^\top + \mathbf b$ with $X\in\mathbb R^{B\times n_{in}}$, $W\in\mathbb R^{n_{out}\times n_{in}}$ (PyTorch's `nn.Linear` layout), $Y\in\mathbb R^{B\times n_{out}}$. The bias is **broadcast** over the batch.
- Element-wise (Hadamard) product: $(\mathbf a\odot\mathbf b)_i=a_i b_i$.
- Norms: $\lVert\mathbf x\rVert_2=\sqrt{\sum x_i^2}$, $\lVert\mathbf x\rVert_1=\sum\lvert x_i\rvert$.

**Shape habit:** before writing any layer, write the shapes. Most bugs in deep learning code are shape bugs.

## 2. Derivatives and the chain rule

| Function | Derivative |
|---|---|
| $x^n$ | $n x^{n-1}$ |
| $e^x$ | $e^x$ |
| $\ln x$ | $1/x$ |
| $\sigma(x)=\dfrac{1}{1+e^{-x}}$ | $\sigma(x)\,(1-\sigma(x))$ |
| $\tanh x$ | $1-\tanh^2 x$ |
| $\mathrm{ReLU}(x)=\max(0,x)$ | $1$ if $x>0$, else $0$ |

**Sigmoid derivative.** $\sigma(x)=(1+e^{-x})^{-1}$, so

$$\sigma'(x)=\frac{e^{-x}}{(1+e^{-x})^2}=\frac{1}{1+e^{-x}}\cdot\frac{e^{-x}}{1+e^{-x}}=\sigma(x)\,(1-\sigma(x)).$$

Its maximum is $0.25$ at $x=0$, which is why stacking sigmoids shrinks gradients.

**Chain rule.** If $y=f(u)$ and $u=g(x)$, then

$$\frac{dy}{dx}=\frac{dy}{du}\cdot\frac{du}{dx}.$$

With several paths from $x$ to $y$, **sum** over the paths: $\dfrac{\partial y}{\partial x}=\sum_k\dfrac{\partial y}{\partial u_k}\dfrac{\partial u_k}{\partial x}$. Backpropagation is this rule applied systematically from the loss backwards.

## 3. Gradients and Jacobians

- For a scalar $L(\boldsymbol\theta)$, the **gradient** $\nabla_{\boldsymbol\theta}L$ has the same shape as $\boldsymbol\theta$ and points in the direction of steepest increase.
- For a vector function $\mathbf y=f(\mathbf x)$ with $\mathbf x\in\mathbb R^n$, $\mathbf y\in\mathbb R^m$, the **Jacobian** is $J\in\mathbb R^{m\times n}$ with $J_{ij}=\partial y_i/\partial x_j$.
- Chain rule in vector form: $\dfrac{\partial L}{\partial\mathbf x}=J^\top\dfrac{\partial L}{\partial\mathbf y}$. Autograd computes these **vector-Jacobian products** without ever building $J$.
- Useful results: $\nabla_{\mathbf x}(\mathbf a^\top\mathbf x)=\mathbf a$; $\nabla_{\mathbf x}(\mathbf x^\top A\mathbf x)=(A+A^\top)\mathbf x$; for $\mathbf y=W\mathbf x$, $\dfrac{\partial L}{\partial W}=\dfrac{\partial L}{\partial\mathbf y}\mathbf x^\top$ and $\dfrac{\partial L}{\partial\mathbf x}=W^\top\dfrac{\partial L}{\partial\mathbf y}$.
- For an element-wise activation $\mathbf a=\phi(\mathbf z)$, the Jacobian is diagonal, so $\dfrac{\partial L}{\partial\mathbf z}=\dfrac{\partial L}{\partial\mathbf a}\odot\phi'(\mathbf z)$.

## 4. Loss functions: MSE, BCE, cross-entropy

Losses come from **maximum likelihood**: minimize the negative log-likelihood of the data under the model.

**MSE** (Gaussian noise assumption):

$$L_{\text{MSE}}=\frac1N\sum_{i=1}^N(y_i-\hat y_i)^2,\qquad\frac{\partial L}{\partial\hat y_i}=\frac{2}{N}(\hat y_i-y_i).$$

**Binary cross-entropy** (Bernoulli output $\hat y=\sigma(z)$):

$$L_{\text{BCE}}=-\big[y\log\hat y+(1-y)\log(1-\hat y)\big].$$

Gradient with respect to the logit $z$, using $\sigma'=\sigma(1-\sigma)$:

$$\frac{\partial L}{\partial z}=\Big(-\frac{y}{\hat y}+\frac{1-y}{1-\hat y}\Big)\hat y(1-\hat y)=-y(1-\hat y)+(1-y)\hat y=\hat y-y.$$

The sigmoid's derivative cancels, so the gradient stays large when the model is confidently wrong. With MSE on a sigmoid output, the gradient is $(\hat y-y)\,\hat y(1-\hat y)$, which vanishes when $\hat y$ saturates near 0 or 1.

**Categorical cross-entropy** with one-hot $\mathbf y$ and probabilities $\hat{\mathbf p}$: $L=-\sum_k y_k\log\hat p_k=-\log\hat p_{c}$ for the true class $c$.

**Entropy and cross-entropy.** $H(p)=-\sum p\log p$; $H(p,q)=-\sum p\log q=H(p)+\mathrm{KL}(p\,\Vert\,q)$. Minimizing cross-entropy with fixed data $p$ is the same as minimizing $\mathrm{KL}(p\,\Vert\,q)$.

## 5. Softmax + cross-entropy gradient

Softmax: $\hat p_i=\dfrac{e^{z_i}}{\sum_j e^{z_j}}$. Its Jacobian is

$$\frac{\partial\hat p_i}{\partial z_j}=\hat p_i(\delta_{ij}-\hat p_j).$$

With $L=-\sum_k y_k\log\hat p_k$ and $\sum_k y_k=1$:

$$\frac{\partial L}{\partial z_j}=-\sum_k\frac{y_k}{\hat p_k}\hat p_k(\delta_{kj}-\hat p_j)=-y_j+\hat p_j\sum_k y_k=\hat p_j-y_j.$$

So $\nabla_{\mathbf z}L=\hat{\mathbf p}-\mathbf y$: prediction minus target, the same form as sigmoid + BCE.

**Numerical stability.** Softmax is unchanged by subtracting a constant, so use $z_i-\max_j z_j$. Compute $\log\hat p_i=z_i-\log\sum_j e^{z_j}$ (log-sum-exp). This is why PyTorch's `CrossEntropyLoss` takes **logits**: putting `nn.Softmax` in the model and then using `CrossEntropyLoss` applies softmax twice (one of the bugs fixed in this repo; see [GAP_ANALYSIS.md](./GAP_ANALYSIS.md#changelog)).

## 6. Backpropagation for a 2-layer network

Network for one sample $\mathbf x\in\mathbb R^{n}$, hidden size $h$, $K$ classes:

$$\mathbf z_1=W_1\mathbf x+\mathbf b_1,\quad\mathbf a_1=\mathrm{ReLU}(\mathbf z_1),\quad\mathbf z_2=W_2\mathbf a_1+\mathbf b_2,\quad\hat{\mathbf p}=\mathrm{softmax}(\mathbf z_2),\quad L=-\log\hat p_c$$

with $W_1\in\mathbb R^{h\times n}$ and $W_2\in\mathbb R^{K\times h}$. Going backwards:

$$
\begin{aligned}
\boldsymbol\delta_2&=\frac{\partial L}{\partial\mathbf z_2}=\hat{\mathbf p}-\mathbf y &&(K)\\
\frac{\partial L}{\partial W_2}&=\boldsymbol\delta_2\,\mathbf a_1^\top,\qquad\frac{\partial L}{\partial\mathbf b_2}=\boldsymbol\delta_2 &&(K\times h),\ (K)\\
\frac{\partial L}{\partial\mathbf a_1}&=W_2^\top\boldsymbol\delta_2 &&(h)\\
\boldsymbol\delta_1&=\frac{\partial L}{\partial\mathbf z_1}=\big(W_2^\top\boldsymbol\delta_2\big)\odot\mathbb 1[\mathbf z_1>0] &&(h)\\
\frac{\partial L}{\partial W_1}&=\boldsymbol\delta_1\,\mathbf x^\top,\qquad\frac{\partial L}{\partial\mathbf b_1}=\boldsymbol\delta_1 &&(h\times n),\ (h)
\end{aligned}
$$

For a batch, average over samples: $\dfrac{\partial L}{\partial W_2}=\dfrac1B\Delta_2^\top A_1$ where rows of $\Delta_2$ and $A_1$ are per-sample vectors. Check: every gradient has the shape of its parameter.

**General pattern:** $\boldsymbol\delta_l=(W_{l+1}^\top\boldsymbol\delta_{l+1})\odot\phi'(\mathbf z_l)$ and $\partial L/\partial W_l=\boldsymbol\delta_l\mathbf a_{l-1}^\top$. Since $\boldsymbol\delta_1$ contains a product of $W$s and $\phi'$s, gradients shrink or grow geometrically with depth: vanishing/exploding gradients.

[01_mlp_from_scratch_numpy.py](../concepts_code/01_mlp_from_scratch_numpy.py) implements this (with tanh and sigmoid + BCE) and verifies it with finite differences: $\dfrac{\partial L}{\partial\theta}\approx\dfrac{L(\theta+h)-L(\theta-h)}{2h}$.

## 7. Gradient descent, momentum and Adam

With gradient $\mathbf g_t=\nabla_{\boldsymbol\theta}L(\boldsymbol\theta_{t-1})$ and learning rate $\eta$:

| Method | Update |
|---|---|
| Gradient descent | $\boldsymbol\theta_t=\boldsymbol\theta_{t-1}-\eta\,\mathbf g_t$ |
| Momentum | $\mathbf v_t=\beta\mathbf v_{t-1}+\mathbf g_t,\quad\boldsymbol\theta_t=\boldsymbol\theta_{t-1}-\eta\mathbf v_t$ |
| Nesterov | gradient evaluated at the look-ahead point $\boldsymbol\theta_{t-1}-\eta\beta\mathbf v_{t-1}$ |
| AdaGrad | $\mathbf s_t=\mathbf s_{t-1}+\mathbf g_t^2,\quad\boldsymbol\theta_t=\boldsymbol\theta_{t-1}-\dfrac{\eta\,\mathbf g_t}{\sqrt{\mathbf s_t}+\epsilon}$ |
| RMSProp | $\mathbf s_t=\rho\mathbf s_{t-1}+(1-\rho)\mathbf g_t^2,\quad\boldsymbol\theta_t=\boldsymbol\theta_{t-1}-\dfrac{\eta\,\mathbf g_t}{\sqrt{\mathbf s_t}+\epsilon}$ |

**Adam** (defaults $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$):

$$
\begin{aligned}
\mathbf m_t&=\beta_1\mathbf m_{t-1}+(1-\beta_1)\mathbf g_t &\text{(first moment)}\\
\mathbf v_t&=\beta_2\mathbf v_{t-1}+(1-\beta_2)\mathbf g_t^2 &\text{(second moment)}\\
\hat{\mathbf m}_t&=\frac{\mathbf m_t}{1-\beta_1^t},\qquad\hat{\mathbf v}_t=\frac{\mathbf v_t}{1-\beta_2^t} &\text{(bias correction)}\\
\boldsymbol\theta_t&=\boldsymbol\theta_{t-1}-\eta\,\frac{\hat{\mathbf m}_t}{\sqrt{\hat{\mathbf v}_t}+\epsilon}
\end{aligned}
$$

**Why bias correction:** $\mathbf m_0=\mathbf v_0=0$, so early averages are biased toward 0. If the gradient were constant $g$, then $\mathbf m_t=(1-\beta_1^t)g$, and dividing by $1-\beta_1^t$ recovers $g$.

**AdamW** adds decoupled decay: $\boldsymbol\theta_t\leftarrow\boldsymbol\theta_t-\eta\lambda\boldsymbol\theta_{t-1}$, instead of adding $\lambda\boldsymbol\theta$ to $\mathbf g_t$ (which Adam would then rescale per parameter).

**Why the learning rate matters (quadratic view).** For $L=\tfrac12 a\theta^2$, GD gives $\theta_t=(1-\eta a)\theta_{t-1}$. It converges only if $\lvert1-\eta a\rvert<1$, i.e. $\eta<2/a$. With many directions of different curvature $a_i$, the largest curvature caps $\eta$ while the smallest sets the speed: that ratio is the condition number, and it is why momentum and adaptive methods help.

## 8. Normalization: BatchNorm and LayerNorm

For an activation $x$ and statistics $\mu,\sigma^2$, both compute

$$\hat x=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y=\gamma\hat x+\beta$$

with learned $\gamma,\beta$. They differ in **which axis** the statistics use, for an input of shape $(B, C)$ or $(B, C, H, W)$:

| | Statistics computed over | Per | Inference |
|---|---|---|---|
| BatchNorm | batch (and $H, W$ for images) | channel $c$: $\mu_c=\frac{1}{BHW}\sum_{b,h,w}x_{bchw}$ | running averages $\hat\mu\leftarrow(1-m)\hat\mu+m\mu_B$ (PyTorch $m=0.1$) |
| LayerNorm | features of one sample | sample $b$: $\mu_b=\frac1C\sum_c x_{bc}$ | same as training |
| GroupNorm | channel groups within one sample | sample and group | same as training |

The learned $\gamma,\beta$ let the network undo the normalization if that is optimal, so no representational power is lost. Verified numerically in [04_batchnorm_layernorm_dropout.py](../concepts_code/04_batchnorm_layernorm_dropout.py).

## 9. Convolution arithmetic

For input size $n$, kernel $k$, padding $p$, stride $s$, dilation $d$:

$$n_{out}=\left\lfloor\frac{n+2p-d(k-1)-1}{s}\right\rfloor+1\quad\Big(=\left\lfloor\frac{n+2p-k}{s}\right\rfloor+1\text{ when }d=1\Big).$$

- "Same" padding for odd $k$, stride 1: $p=(k-1)/2$.
- **Parameters** of `Conv2d(C_in, C_out, k)`: $C_{out}(C_{in}k^2+1)$.
- **Multiply-adds** per output map: $C_{out}\,C_{in}\,k^2\,H_{out}W_{out}$.
- **Receptive field** after layer $l$: $r_l=r_{l-1}+(k_l-1)\prod_{i<l}s_i$, with $r_0=1$.
- Depthwise-separable conv cost relative to a standard conv: $\dfrac{1}{C_{out}}+\dfrac{1}{k^2}$.

Example from this repo's CNN: $28\xrightarrow{k=3,p=1}28\xrightarrow{\text{pool }2}14\to14\to7$, so the flattened size is $64\cdot7\cdot7=3136$.

## 10. RNN and LSTM equations

**Simple RNN:** $\mathbf h_t=\tanh(W_{xh}\mathbf x_t+W_{hh}\mathbf h_{t-1}+\mathbf b)$, output $\mathbf y_t=W_{hy}\mathbf h_t$.

**Why gradients vanish.** Backprop through time gives

$$\frac{\partial\mathbf h_T}{\partial\mathbf h_t}=\prod_{k=t+1}^{T}\mathrm{diag}\big(1-\mathbf h_k^2\big)\,W_{hh}.$$

If the largest singular value of each factor is below 1, the product shrinks exponentially in $T-t$ (vanishing); above 1 it can blow up (exploding).

**LSTM** with $[\mathbf h_{t-1},\mathbf x_t]$ concatenated:

$$
\begin{aligned}
\mathbf f_t&=\sigma(W_f[\mathbf h_{t-1},\mathbf x_t]+\mathbf b_f) &\text{forget}\\
\mathbf i_t&=\sigma(W_i[\mathbf h_{t-1},\mathbf x_t]+\mathbf b_i) &\text{input}\\
\tilde{\mathbf c}_t&=\tanh(W_c[\mathbf h_{t-1},\mathbf x_t]+\mathbf b_c) &\text{candidate}\\
\mathbf o_t&=\sigma(W_o[\mathbf h_{t-1},\mathbf x_t]+\mathbf b_o) &\text{output}\\
\mathbf c_t&=\mathbf f_t\odot\mathbf c_{t-1}+\mathbf i_t\odot\tilde{\mathbf c}_t\\
\mathbf h_t&=\mathbf o_t\odot\tanh(\mathbf c_t)
\end{aligned}
$$

Along the cell state, $\partial\mathbf c_t/\partial\mathbf c_{t-1}=\mathrm{diag}(\mathbf f_t)$ (ignoring indirect paths): when $\mathbf f_t\approx1$ the gradient passes almost unchanged. This is the "constant error carousel".

**GRU:** $\mathbf z_t=\sigma(\cdot)$ (update), $\mathbf r_t=\sigma(\cdot)$ (reset), $\tilde{\mathbf h}_t=\tanh(W[\mathbf r_t\odot\mathbf h_{t-1},\mathbf x_t])$, $\mathbf h_t=(1-\mathbf z_t)\odot\mathbf h_{t-1}+\mathbf z_t\odot\tilde{\mathbf h}_t$.

**Parameter count** for input size $d$ and hidden size $h$: RNN $h(d+h+1)$, GRU $3h(d+h+1)$, LSTM $4h(d+h+1)$ (PyTorch uses two bias vectors, adding one more $h$ per gate).

## 11. Scaled dot-product attention

With queries $Q\in\mathbb R^{n\times d_k}$, keys $K\in\mathbb R^{m\times d_k}$, values $V\in\mathbb R^{m\times d_v}$:

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.$$

Row $i$ of the softmax is a probability distribution over the $m$ keys; output row $i$ is the matching weighted average of the values.

**Why divide by $\sqrt{d_k}$.** If the components of $\mathbf q$ and $\mathbf k$ are independent with mean 0 and variance 1, then

$$\mathrm{Var}(\mathbf q\cdot\mathbf k)=\sum_{i=1}^{d_k}\mathrm{Var}(q_ik_i)=\sum_{i=1}^{d_k}\mathbb E[q_i^2]\,\mathbb E[k_i^2]=d_k.$$

So raw scores have standard deviation $\sqrt{d_k}$. Large scores push softmax into a near one-hot regime where its gradients ($\hat p_i(\delta_{ij}-\hat p_j)$) are almost zero. Dividing by $\sqrt{d_k}$ restores unit variance.

**Masks** add $-\infty$ to disallowed scores before the softmax: padding masks hide pad tokens; the causal mask hides $j>i$.

**Multi-head:** $\mathrm{head}_i=\mathrm{Attention}(XW_i^Q,XW_i^K,XW_i^V)$ with $W_i^{Q,K,V}\in\mathbb R^{d\times d/h}$; $\mathrm{MHA}(X)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O$. Cost: $O(n^2d)$ time and $O(n^2)$ memory per layer.

## 12. Positional encoding

Sinusoidal encoding (original Transformer), for position $pos$ and dimension index $i$:

$$PE_{(pos,2i)}=\sin\!\Big(\frac{pos}{10000^{2i/d}}\Big),\qquad PE_{(pos,2i+1)}=\cos\!\Big(\frac{pos}{10000^{2i/d}}\Big).$$

Each pair of dimensions is a rotation at frequency $\omega_i=10000^{-2i/d}$. Because $\sin(a+b)$ and $\cos(a+b)$ are linear in $\sin a,\cos a$, $PE_{pos+k}$ is a fixed linear function (a rotation) of $PE_{pos}$, which makes relative offsets easy to learn. **RoPE** applies the same rotation to $\mathbf q$ and $\mathbf k$ directly, so $\mathbf q_m\cdot\mathbf k_n$ depends only on $m-n$.

## 13. Initialization and regularization math

**Variance preservation.** For $z=\sum_{i=1}^{n_{in}}w_ix_i$ with independent zero-mean terms, $\mathrm{Var}(z)=n_{in}\mathrm{Var}(w)\mathrm{Var}(x)$. Keeping $\mathrm{Var}(z)=\mathrm{Var}(x)$ needs $\mathrm{Var}(w)=1/n_{in}$. ReLU zeroes half the inputs, halving the second moment, so Kaiming uses $\mathrm{Var}(w)=2/n_{in}$. Xavier averages the forward and backward conditions: $\mathrm{Var}(w)=2/(n_{in}+n_{out})$.

**L2 regularization** $\tilde L=L+\tfrac\lambda2\lVert\mathbf w\rVert^2$ gives $\nabla\tilde L=\nabla L+\lambda\mathbf w$, so SGD becomes $\mathbf w\leftarrow(1-\eta\lambda)\mathbf w-\eta\nabla L$: weight decay. Probabilistically, it is MAP estimation with a Gaussian prior $\mathbf w\sim\mathcal N(0,\lambda^{-1}I)$; L1 corresponds to a Laplace prior and pushes weights to exactly 0.

**Inverted dropout.** Keep each unit with probability $1-p$: $\tilde a=\dfrac{m\,a}{1-p}$ with $m\sim\mathrm{Bernoulli}(1-p)$. Then $\mathbb E[\tilde a]=a$, so inference uses the network unchanged.

**Gradient clipping by norm:** $\mathbf g\leftarrow\mathbf g\cdot\min\!\big(1,\,c/\lVert\mathbf g\rVert\big)$.

## 14. KL divergence and the VAE ELBO

**KL divergence:** $\mathrm{KL}(q\,\Vert\,p)=\mathbb E_{q}\big[\log q(z)-\log p(z)\big]\ge0$, zero only when $q=p$. It is not symmetric.

**ELBO.** For any $q(z\mid x)$:

$$\log p(x)=\underbrace{\mathbb E_{q}\big[\log p(x\mid z)\big]-\mathrm{KL}\big(q(z\mid x)\,\Vert\,p(z)\big)}_{\text{ELBO}}+\mathrm{KL}\big(q(z\mid x)\,\Vert\,p(z\mid x)\big).$$

The last term is $\ge0$, so the ELBO is a lower bound on $\log p(x)$. A VAE maximizes it, i.e. minimizes reconstruction loss plus KL.

**Closed-form KL** for $q=\mathcal N(\boldsymbol\mu,\mathrm{diag}(\boldsymbol\sigma^2))$ and $p=\mathcal N(0,I)$:

$$\mathrm{KL}=\frac12\sum_{j=1}^{d}\big(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\big).$$

**Reparameterization:** $\mathbf z=\boldsymbol\mu+\boldsymbol\sigma\odot\boldsymbol\epsilon$, $\boldsymbol\epsilon\sim\mathcal N(0,I)$, so $\partial\mathbf z/\partial\boldsymbol\mu=1$ and $\partial\mathbf z/\partial\boldsymbol\sigma=\boldsymbol\epsilon$, and gradients flow through sampling. Implemented in [09_autoencoder_and_vae.py](../concepts_code/09_autoencoder_and_vae.py).

## 15. GAN minimax objective

$$\min_G\max_D\;V(D,G)=\mathbb E_{x\sim p_{\text{data}}}\big[\log D(x)\big]+\mathbb E_{z\sim p_z}\big[\log\big(1-D(G(z))\big)\big].$$

**Optimal discriminator** for a fixed $G$ with sample density $p_g$: maximize $p_{\text{data}}\log D+p_g\log(1-D)$ pointwise, giving

$$D^*(x)=\frac{p_{\text{data}}(x)}{p_{\text{data}}(x)+p_g(x)}.$$

Substituting back: $V(D^*,G)=-\log4+2\,\mathrm{JS}(p_{\text{data}}\,\Vert\,p_g)$, minimized when $p_g=p_{\text{data}}$ (then $D^*=\tfrac12$).

**Non-saturating loss.** Early on $D(G(z))\approx0$, where $\log(1-D(G(z)))$ is flat. Training $G$ to maximize $\log D(G(z))$ instead has the same fixed point but much stronger gradients. Used in [10_gan_1d.py](../concepts_code/10_gan_1d.py).

*Last updated: 2026-12-14*
