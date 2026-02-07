import os
import torch
from tqdm import tqdm
from utils.utils import get_lr
import matplotlib.pyplot as plt

import torch

def generate_target_mask(targets, image_size=(80, 80), input_size=640):
    """
    targets: xc, yc, w, h, cls (像素坐标)
    image_size: 掩码输出分辨率，比如 160x160
    input_size: 输入分辨率 640
    """
    H, W = image_size
    scale = H / input_size  # 缩放比例，假设输入大小为640

    batch_size = len(targets)
    T_masks = torch.zeros(batch_size, H, W).cuda()  # 存储目标掩码
    low_rank = torch.ones(batch_size, H, W).cuda()  # 初始化低秩部分为1（假设除目标外的区域为低秩）

    for i in range(batch_size):
        t = targets[i]
        num_obj = t.size(0)

        for j in range(num_obj):
            xc, yc, w, h, cls = t[j]

            # ----------------------------
            # 1. 直接使用像素坐标计算目标的坐标
            # ----------------------------

            xmin = xc - w / 2
            xmax = xc + w / 2
            ymin = yc - h / 2
            ymax = yc + h / 2

            # ----------------------------
            # 2. 映射到特征图 160×160
            # ----------------------------

            xmin = int(xmin * scale)
            xmax = int(xmax * scale)
            ymin = int(ymin * scale)
            ymax = int(ymax * scale)

            # 限制范围，确保不超出图像边界
            xmin = max(0, min(W - 1, xmin))
            xmax = max(0, min(W - 1, xmax))
            ymin = max(0, min(H - 1, ymin))
            ymax = max(0, min(H - 1, ymax))

            if xmin < xmax and ymin < ymax:
                T_masks[i, ymin:ymax, xmin:xmax] = 1  # 设置目标掩码区域
                low_rank[i, ymin:ymax, xmin:xmax] = 0  # 设置目标区域以外的低秩部分为0

    return T_masks, low_rank  # 返回目标掩码和低秩部分


def visualize_mask(mask, save_path, title="mask"):
    """
    mask: [H, W] 或 [1, H, W] 的张量
    """
    mask = mask.detach().cpu().numpy()
    if mask.ndim == 3:
        mask = mask[0]

    plt.figure(figsize=(4,4))
    plt.imshow(mask, cmap='gray')
    plt.title(title)
    plt.axis('off')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def fit_one_epoch(model_train, model, ema, yolo_loss, loss_history, eval_callback, optimizer, epoch, epoch_step,
                  epoch_step_val, gen, gen_val, Epoch, cuda, fp16, scaler, save_period, save_dir, local_rank=0):
    loss = 0
    val_loss = 0

    current_epoch_step = epoch_step

    if local_rank == 0:
        print('Start Train')
        pbar = tqdm(total=current_epoch_step, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)

    model_train.train()

    # ----------------------------------------------------
    # ★★★ 损失函数初始化 ★★★
    # ----------------------------------------------------
    # 1. 重构损失: 保持 MSE
    mse_loss = torch.nn.MSELoss()
    # 2. 稀疏目标损失: 使用 BCEWithLogitsLoss (数值更稳定)
    bce_logits_loss = torch.nn.BCEWithLogitsLoss()

    # ----------------------------------------------------
    # ★★★ 损失权重 (可调参数) ★★★
    # ----------------------------------------------------
    lambda_recons = 0.5  # 重构损失 D vs. feat1 的权重
    lambda_sparse_mask = 1  # T vs. T_masks (目标掩码监督) 的权重

    for iteration, batch in enumerate(gen):
        if iteration >= current_epoch_step:
            break

        images, targets = batch[0], batch[1]
        with torch.no_grad():
            if cuda:
                images = images.cuda(local_rank)
                targets = [ann.cuda(local_rank) for ann in targets]

            # 1. 计算目标掩码 T_masks (Ground Truth for Sparse/Target Component)
            # T_masks: (B, 80, 80) float/long tensor (假设 generate_target_mask 80x80)
            T_masks_1ch, _ = generate_target_mask(targets, image_size=(80, 80), input_size=640)

            # T_masks 需要扩展到 C=64 通道，以匹配 T 的形状 (B, 64, H, W)
            # 目标掩码值必须是浮点数 (float) 才能用于 BCEWithLogitsLoss 的 target
            T_masks = T_masks_1ch.unsqueeze(1).repeat(1, 64, 1, 1).float()
            T_masks = T_masks.to(images.device)

        # 清零梯度
        optimizer.zero_grad()

        if not fp16:
            # 2. 前向传播
            # D: 重构 (B+T)；T: 稀疏/目标 (Logits)；feat1: 原始 P3
            D_80, T_80, F_80, input1,outputs = model_train(images)

            # 3. 计算分解损失

            # a. 重构损失 (L_reconstruction): 强制 D 逼近原始特征 feat1
            loss_reconstruction = mse_loss(D_80, input1)

            # b. 稀疏目标损失 (L_sparse_mask): 强制 T 逼近 T_masks
            # T (Logits) vs. T_masks (0/1 Target)
            loss_sparse_mask = bce_logits_loss(T_80, T_masks)

            # 4. 组合最终损失
            loss_value = (yolo_loss(outputs, targets)
                          + lambda_recons * loss_reconstruction
                          + lambda_sparse_mask * loss_sparse_mask)

            # 反向传播
            loss_value.backward()
            optimizer.step()
        else:
            from torch.cuda.amp import autocast
            with autocast():
                # 前向传播
                outputs, D, T,feat1= model_train(images)

                # # 计算 YOLO 损失
                loss_value = yolo_loss(outputs, targets)


            # 反向传播
            scaler.scale(loss_value).backward()
            scaler.step(optimizer)
            scaler.update()

        if ema:
            ema.update(model_train)

        loss += loss_value.item()

        if local_rank == 0:
            pbar.set_postfix(**{'loss': loss / (iteration + 1), 'lr': get_lr(optimizer)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Train')
        print('Start Validation')
        pbar = tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)

    if ema:
        model_train_eval = ema.ema
    else:
        model_train_eval = model_train.eval()

    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        images, targets = batch[0], batch[1]
        with torch.no_grad():
            if cuda:
                images = images.cuda(local_rank)
                targets = [ann.cuda(local_rank) for ann in targets]

            # 前向传播
            outputs = model_train_eval(images)

            # 计算损失
            loss_value = yolo_loss(outputs, targets)

        val_loss += loss_value.item()
        if local_rank == 0:
            pbar.set_postfix(**{'val_loss': val_loss / (iteration + 1)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Validation')
        loss_history.append_loss(epoch + 1, loss / current_epoch_step, val_loss / epoch_step_val)
        eval_callback.on_epoch_end(epoch + 1, model_train_eval)
        print('Epoch:' + str(epoch + 1) + '/' + str(Epoch))
        print('Total Loss: %.3f || Val Loss: %.3f ' % (loss / current_epoch_step, val_loss / epoch_step_val))

        # 保存权值
        if ema:
            save_state_dict = ema.ema.state_dict()
        else:
            save_state_dict = model.state_dict()

        if (epoch + 1) % save_period == 0 or epoch + 1 == Epoch:
            torch.save(save_state_dict, os.path.join(save_dir,
                                                     "ep%03d-loss%.3f-val_loss%.3f.pth" % (
                                                         epoch + 1,
                                                         loss / current_epoch_step,
                                                         val_loss / epoch_step_val)))

        if len(loss_history.val_loss) <= 1 or (val_loss / epoch_step_val) <= min(loss_history.val_loss):
            print('Save best model to best_epoch_weights.pth')
            torch.save(save_state_dict, os.path.join(save_dir, "best_epoch_weights.pth"))

        torch.save(save_state_dict, os.path.join(save_dir, "last_epoch_weights.pth"))