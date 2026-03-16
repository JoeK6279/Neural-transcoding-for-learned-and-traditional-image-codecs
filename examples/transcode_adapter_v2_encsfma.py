# Copyright (c) 2021-2022, InterDigital Communications, Inc
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:

# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of InterDigital Communications, Inc nor the names of its
#   contributors may be used to endorse or promote products derived from this
#   software without specific prior written permission.

# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
# NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
# OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import socket
from matplotlib import pyplot as plt
import numpy as np
from torch.hub import load_state_dict_from_url
import tqdm
import argparse
import math
import random
import shutil
import sys
import os
import time
import logging
from datetime import datetime
from comet_ml import Experiment, ExistingExperiment
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.utils import make_grid

from compressai.datasets import ImageFolder
from compressai.zoo import image_models

from alingment_coding import Alignment

import yaml

class myIdentity(nn.Identity):
    def __init__(self, *args, **kwargs):
        super(myIdentity, self).__init__(*args, **kwargs)

    def forward(self, x, x_size=None):
        return x, None

class RateDistortionLoss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter."""

    def __init__(self, lmbda=1e-2):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lmbda = lmbda
    
    def psnr(self, output, target):
        mse = torch.mean((output - target) ** 2)
        if(mse == 0):
            return 100
        max_pixel = 1.
        psnr = 10 * torch.log10(max_pixel / mse)
        return torch.mean(psnr)

    def forward(self, output, target, psnr=False):
        N, _, H, W = target.size()
        out = {}
        num_pixels = N * H * W

        out["bpp_loss"] = sum(
            (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output["likelihoods"].values()
        )
        out["mse_loss"] = self.mse(output["x_hat"], target)
        out["loss"] = self.lmbda * 255**2 * out["mse_loss"] + out["bpp_loss"]
        
        out["psnr"] = self.psnr(torch.clamp(output["x_hat"],0,1), target)

        return out


class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class CustomDataParallel(nn.DataParallel):
    """Custom DataParallel to access the module methods."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(self.module, key)


def init(args):
    base_dir = f'{args.root}/{args.exp_name}/{args.quality_level}/'
    os.makedirs(base_dir, exist_ok=True)

    if args.comet_resume_exp_key is not None:
        experiment = ExistingExperiment(
        api_key=args.comet_key,
        project_name=args.comet_project_name,
        experiment_key=args.comet_resume_exp_key,
        workspace=args.comet_workspace,
        )
        experiment.add_tag(socket.gethostname())
    elif args.comet_key is not None:
        experiment = Experiment(
            api_key=args.comet_key,
            project_name=args.comet_project_name,
            workspace=args.comet_workspace,
        )
        experiment.set_name(f"{args.exp_name}_{args.quality_level}")
        experiment.log_parameters(vars(args))
        experiment.add_tag(socket.gethostname())
    else:
        experiment= None
    
    return base_dir, experiment


def setup_logger(log_dir):
    log_formatter = logging.Formatter("%(asctime)s [%(levelname)-5.5s]  %(message)s")
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    log_file_handler = logging.FileHandler(log_dir, encoding='utf-8')
    log_file_handler.setFormatter(log_formatter)
    root_logger.addHandler(log_file_handler)

    log_stream_handler = logging.StreamHandler(sys.stdout)
    log_stream_handler.setFormatter(log_formatter)
    root_logger.addHandler(log_stream_handler)

    logging.info('Logging file is %s' % log_dir)


def configure_optimizers(net, args):
    """Set optimizer for only the parameters for propmts"""

    parameters = {
    k
    for k, p in net.named_parameters()
    if "sfma" in k or "adapter" in k}

    params_dict = dict(net.named_parameters())

    optimizer = optim.Adam(
        (params_dict[n] for n in sorted(parameters)),
        lr=args.learning_rate,
    )

    return optimizer


def train_one_epoch(
    model, criterion, train_dataloader, optimizer, epoch, clip_max_norm, experiment, net_a=None, net_b=None, loss='a'
):
    model.train()
    device = next(model.parameters()).device
    tqdm_emu = tqdm.tqdm(enumerate(train_dataloader), total=len(train_dataloader), leave=False)
    for i, d in tqdm_emu:
        d = d.to(device)

        optimizer.zero_grad()

        out_net = model(d)

        if loss == 'a':
            out_criterion = criterion(out_net, d)
            out_criterion["loss"].backward()


        if loss == 'b':
            assert net_a is not None
            with torch.no_grad():
                out_net_a = net_a(d)
                a_recon = out_net_a['x_hat'].detach()
            out_criterion = criterion(out_net, a_recon)
            out_criterion["loss"].backward()
        
        if loss == 'c':
            assert net_b is not None
            with torch.no_grad():
                out_net_b = net_b(d)
                b_latent = out_net_b['y_hat'].detach()
            out_criterion = criterion(out_net, d)
            latent_loss = nn.MSELoss()(out_net['y_hat'], b_latent)
            latent_loss.backward()
            experiment.log_metrics({
                'train/latent loss'  :latent_loss.item(),
            })

        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()


        update_txt=f'[{i*len(d)}/{len(train_dataloader.dataset)}] | Loss: {out_criterion["loss"].item():.3f} | MSE loss: {out_criterion["mse_loss"].item():.5f} | Bpp loss: {out_criterion["bpp_loss"].item():.4f} '
        tqdm_emu.set_postfix_str(update_txt, refresh=True)
        
        if experiment  is not None:
            if i<10:
                experiment.log_image(torch.clamp(out_net['x_hat'][0],0,1).squeeze().cpu().detach().numpy(), f'train_recon_{i}.png', image_channels='first', step=epoch)

            
            experiment.log_metrics({
                'train/total_loss':out_criterion["loss"].item(),
                'train/mse loss'  :out_criterion["mse_loss"].item(),
                'train/bpp loss'  :out_criterion["bpp_loss"].item(),
                'train/psnr'      :out_criterion['psnr'].item()
            })


def test_epoch(epoch, test_dataloader, model, criterion, stage='val', tqdm_meter=None, experiment = None):
    model.eval()
    device = next(model.parameters()).device

    loss = AverageMeter()
    bpp_loss = AverageMeter()
    mse_loss = AverageMeter()
    aux_loss = AverageMeter()
    psnr = AverageMeter()

    align = Alignment(divisor=256, mode='resize')

    with torch.no_grad():
        for i,d in tqdm.tqdm(enumerate(test_dataloader), total=len(test_dataloader.dataset), leave=False):
            d = d.to(device)
            aligned_d = align.align(d)
            out_net = model(aligned_d)
            out_net['x_hat'] = align.resume(out_net['x_hat'])
            out_criterion = criterion(out_net, d, True)

            aux_loss.update(model.aux_loss())
            bpp_loss.update(out_criterion["bpp_loss"])
            loss.update(out_criterion["loss"])
            mse_loss.update(out_criterion["mse_loss"])
            psnr.update(out_criterion['psnr'])

            txt = f"{stage} | PSNR: {psnr.avg:.3f} | MSE loss: {mse_loss.avg:.5f} | Bpp loss: {bpp_loss.avg:.4f}"
            if tqdm_meter is not None:
                tqdm_meter.set_postfix_str(txt)
            
            if i<10 and experiment is not None:
                experiment.log_image(torch.clamp(out_net['x_hat'][0],0,1).squeeze().cpu().numpy(), f'{stage}_recon_{i}.png', image_channels='first', step=epoch)

    if experiment is not None:
        experiment.log_metrics({
            f'{stage}/total_loss':loss.avg,
            f'{stage}/mse loss'  :mse_loss.avg,
            f'{stage}/bpp loss'  :bpp_loss.avg,
            f'{stage}/psnr'      :psnr.avg
        })

    return loss.avg

def load_pretrained_codec(model, quality_level, device, checkpoint_root=None):
    if model =="bmshj2018-hyperprior" or model == 'bmshj2018-hyperprior_sfma':
        root_url = "https://compressai.s3.amazonaws.com/models/v1"
        checkpoint_path = {
                1: f"{root_url}/bmshj2018-hyperprior-1-7eb97409.pth.tar",
                2: f"{root_url}/bmshj2018-hyperprior-2-93677231.pth.tar",
                3: f"{root_url}/bmshj2018-hyperprior-3-6d87be32.pth.tar",
                4: f"{root_url}/bmshj2018-hyperprior-4-de1b779c.pth.tar",
                5: f"{root_url}/bmshj2018-hyperprior-5-f8b614e1.pth.tar",
                6: f"{root_url}/bmshj2018-hyperprior-6-1ab9c41e.pth.tar",
                7: f"{root_url}/bmshj2018-hyperprior-7-3804dcbd.pth.tar",
                8: f"{root_url}/bmshj2018-hyperprior-8-a583f0cf.pth.tar",
            }[quality_level]
        checkpoint = load_state_dict_from_url(checkpoint_path, map_location=device)
        if 'state_dict' not in checkpoint.keys():
            checkpoint = {'state_dict': checkpoint}
        if list(checkpoint["state_dict"].keys())[0][:7]=='module.':
            new_state_dict = OrderedDict()
            for k, v in checkpoint["state_dict"].items():
                name = k[7:] # remove `module.`
                new_state_dict[name] = v
        else:
            new_state_dict = checkpoint['state_dict']
        fin_state_dict = OrderedDict()
        for k, v in new_state_dict.items():
            if 'entropy_bottleneck._biases' in k:
                fin_state_dict[k.replace('entropy_bottleneck._biases.', 'entropy_bottleneck._bias')] = v
            elif 'entropy_bottleneck._factors' in k:
                fin_state_dict[k.replace('entropy_bottleneck._factors.', 'entropy_bottleneck._factor')] = v
            elif 'entropy_bottleneck._matrices' in k:
                fin_state_dict[k.replace('entropy_bottleneck._matrices.', 'entropy_bottleneck._matrix')] = v
            else:
                fin_state_dict[k] = v
                
    elif model == "tic_hp" or model =='tic_hp_sfma':
        checkpoint_path =  f"{checkpoint_root}/tinylic_hyperprior_checkpoint_{quality_level}.pth.tar"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'state_dict' not in checkpoint.keys():
            checkpoint = {'state_dict': checkpoint}
        if list(checkpoint["state_dict"].keys())[0][:7]=='module.':
            fin_state_dict = OrderedDict()
            for k, v in checkpoint["state_dict"].items():
                name = k[7:] # remove `module.`
                fin_state_dict[name] = v
        else:
            fin_state_dict = checkpoint['state_dict']

    elif model == 'cheng2020-attn' or model == 'cheng2020-attn_sfma':
        root_url = "https://compressai.s3.amazonaws.com/models/v1"
        checkpoint_path = {
            1: f"{root_url}/cheng2020_attn-mse-1-465f2b64.pth.tar",
            2: f"{root_url}/cheng2020_attn-mse-2-e0805385.pth.tar",
            3: f"{root_url}/cheng2020_attn-mse-3-2d07bbdf.pth.tar",
            4: f"{root_url}/cheng2020_attn-mse-4-f7b0ccf2.pth.tar",
            5: f"{root_url}/cheng2020_attn-mse-5-26c8920e.pth.tar",
            6: f"{root_url}/cheng2020_attn-mse-6-730501f2.pth.tar",
        }[quality_level]
        checkpoint = load_state_dict_from_url(checkpoint_path, map_location=device)
        if 'state_dict' not in checkpoint.keys():
            checkpoint = {'state_dict': checkpoint}
        if list(checkpoint["state_dict"].keys())[0][:7]=='module.':
            fin_state_dict = OrderedDict()
            for k, v in checkpoint["state_dict"].items():
                name = k[7:] # remove `module.`
                fin_state_dict[name] = v
        else:
            fin_state_dict = checkpoint['state_dict']
    return fin_state_dict



def save_checkpoint(state, is_best, base_dir, filename="checkpoint.pth.tar"):
    torch.save(state, base_dir+filename)
    if is_best:
        shutil.copyfile(base_dir+filename, base_dir+"checkpoint_best_loss.pth.tar")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Example training script.")
    parser.add_argument(
        "-c",
        "--config",
        default="config/default.yaml",
        help="Path to config file",
    )
    given_configs, remaining = parser.parse_known_args(argv)
    with open(given_configs.config) as file:
        yaml_data= yaml.safe_load(file)
        parser.set_defaults(**yaml_data)


        
    parser.add_argument(
        "-T",
        "--TEST",
        action='store_true',
        help='Testing'
    )
    parser.add_argument(
        "-Q",
        "--quality_level",
        type=int,
        default=1,
    )
    parser.add_argument(
        "-QD",
        "--quality_level_dec",
        type=int,
        default=-1,
    )
    parser.add_argument(
        '--name', 
        default=datetime.now().strftime('%Y-%m-%d_%H_%M_%S'), 
        type=str,
        help='Result dir name', 
    )
    parser.add_argument(
        '--checkpoint',
        default=None,
    )

    args = parser.parse_args(remaining)

    
    return args

arch2name = {'bmshj2018-hyperprior': 'HP', 'bmshj2018-hyperprior_sfma': 'HP', 'tic_hp': 'TIC', 'tic_hp_sfma':'TIC', 'cheng2020-attn':'CHENG', 'cheng2020-attn_sfma':'CHENG'}

def main(argv):
    args = parse_args(argv)
    args.exp_name = args.exp_name + '_' + arch2name[args.encoder] + '_' + arch2name[args.decoder]
    if args.TEST:
        args.exp_name = 'TEST_'+args.exp_name
    base_dir, experiment = init(args)
    
    if experiment is not None:
        experiment.log_code(argv[-1])
    
    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
    
    setup_logger(base_dir + '/' + time.strftime('%Y%m%d_%H%M%S') + '.log')
    msg = f'======================= {args.name} ======================='
    logging.info(msg)
    for k in args.__dict__:
        logging.info(k + ':' + str(args.__dict__[k]))
    logging.info('=' * len(msg))

    train_transforms = transforms.Compose([
        transforms.RandomCrop((args.patch_size, args.patch_size)), 
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor()
        ]
    )

    train_dataset = ImageFolder(args.dataset_path, split="train", transform=train_transforms)
    test_dataset = ImageFolder(args.kodak_path, split='', transform=transforms.ToTensor(), sort=True)

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=(device == "cuda"),
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,
        num_workers=1,
        shuffle=False,
        pin_memory=(device == "cuda"),
        )

    if args.quality_level_dec == -1:
        args.quality_level_dec = args.quality_level
    net = image_models[args.model](quality=int(args.quality_level), quality_dec=int(args.quality_level_dec), enc=args.encoder, dec=args.decoder, ent=args.entropy, adapter = args.adapter if hasattr(args, 'adapter') else 'LRM')
    net = net.to(device)

    # net.adapter = nn.Identity()

    if not args.TEST:
        optimizer = configure_optimizers(net, args)
        # lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30,300], gamma=0.5)
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    if not hasattr(args, 'lmbda') or args.lmbda is None:
        args.lmbda = [0.0018,0.0035,0.0067,0.0130,0.0250,0.0483,0.0932,0.1800][args.quality_level-1]
    criterion = RateDistortionLoss(args.lmbda)


    last_epoch = 0
    if args.comet_resume_exp_key:
        if hasattr(args, 'skip1') and args.skip1:
            if args.decoder == 'tic_hp' or args.decoder == 'tic_hp_sfma':
                net.dec.g_s0 = myIdentity()
            elif args.decoder == 'bmshj2018-hyperprior' or args.decoder == 'bmshj2018-hyperprior_sfma':
                assert False, 'Not implemented yet'
            elif args.decoder == 'cheng2020-attn' or args.decoder == 'cheng2020-attn_sfma':
                net.dec.g_s[0] = nn.Identity()
                net.dec.g_s[1] = nn.Identity()
        
        if hasattr(args, 'skipn') and args.skipn:
            if args.decoder == 'tic_hp' or args.decoder == 'tic_hp_sfma':
                net.dec.g_s0 = myIdentity()
                net.dec.g_s1 = nn.Identity()
            elif args.decoder == 'bmshj2018-hyperprior' or args.decoder == 'bmshj2018-hyperprior_sfma':
                assert False, 'Not implemented yet'
            elif args.decoder == 'cheng2020-attn' or args.decoder == 'cheng2020-attn_sfma':
                net.dec.g_s[0] = nn.Identity()
                net.dec.g_s[1] = nn.Identity()
                net.dec.g_s[2] = nn.Identity()
        logging.info("Loading "+str(args.checkpoint))
        checkpoint = torch.load(args.checkpoint, map_location=device)
        net.load_state_dict('whole', checkpoint['state_dict'], strict=True)
        last_epoch = checkpoint['epoch']+1
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

    else:
        net.load_state_dict('enc', load_pretrained_codec(args.encoder, args.quality_level, device, args.checkpoint_root), strict=False)
        net.load_state_dict('dec', load_pretrained_codec(args.decoder, args.quality_level_dec, device, args.checkpoint_root), strict=True)
        net.load_state_dict('ent', load_pretrained_codec(args.entropy, args.quality_level, device, args.checkpoint_root), strict=True)

        if hasattr(args, 'skip1') and args.skip1:
            if args.decoder == 'tic_hp' or args.decoder == 'tic_hp_sfma':
                net.dec.g_s0 = myIdentity()
            elif args.decoder == 'bmshj2018-hyperprior' or args.decoder == 'bmshj2018-hyperprior_sfma':
                assert False, 'Not implemented yet'
            elif args.decoder == 'cheng2020-attn' or args.decoder == 'cheng2020-attn_sfma':
                net.dec.g_s[0] = nn.Identity()
                net.dec.g_s[1] = nn.Identity()
        
        if hasattr(args, 'skipn') and args.skipn:
            if args.decoder == 'tic_hp' or args.decoder == 'tic_hp_sfma':
                net.dec.g_s0 = myIdentity()
                net.dec.g_s1 = nn.Identity()
            elif args.decoder == 'bmshj2018-hyperprior' or args.decoder == 'bmshj2018-hyperprior_sfma':
                assert False, 'Not implemented yet'
            elif args.decoder == 'cheng2020-attn' or args.decoder == 'cheng2020-attn_sfma':
                net.dec.g_s[0] = nn.Identity()
                net.dec.g_s[1] = nn.Identity()
                net.dec.g_s[2] = nn.Identity()

        if args.checkpoint is not None:
            print('Loading pre-trained model(adapter)')
            net.load_state_dict('adapter', torch.load(args.checkpoint)['state_dict'], strict=True)

            new_state_dict = OrderedDict()
            for k, v in torch.load(args.checkpoint)['state_dict'].items():
                if k in list(net.dec.state_dict().keys()) and 'sfma' in k:
                    new_state_dict[k] = v
            net.dec.load_state_dict(new_state_dict, strict=False)
            

        if args.loss == 'b':
            net_a = image_models[args.encoder](quality=int(args.quality_level))
            net_a = net_a.to(device)
            net_a.load_state_dict(load_pretrained_codec(args.encoder, args.quality_level, device, args.checkpoint_root), strict=True)
        
        if args.loss == 'c':
            b_arch = args.decoder[:-5] if args.decoder.endswith('sfma') else args.decoder
            net_b = image_models[b_arch](quality=int(args.quality_level_dec))
            net_b = net_b.to(device)
            net_b.load_state_dict(load_pretrained_codec(args.decoder, args.quality_level, device, args.checkpoint_root), strict=True)

    if args.TEST:
        if hasattr(args, 'checkpoint'):
            try:
                print('Loading whole model')
                net.load_state_dict('whole', torch.load(args.checkpoint)['state_dict'], strict=True)
            except:
                print('Failed. Loading only adapter model')
                net.load_state_dict('adapter', torch.load(args.checkpoint)['state_dict'], strict=True)
        best_loss = float("inf")
        tqrange = tqdm.trange(last_epoch, args.epochs)
        loss = test_epoch(-1, test_dataloader, net, criterion,'test', tqrange, experiment)
        return

    for k, p in net.named_parameters():
        if "sfma" not in k and "adapter" not in k:
            p.requires_grad = False

    best_loss = float("inf")
    tqrange = tqdm.trange(last_epoch, args.epochs)
    # loss = test_epoch(0, test_dataloader, net, criterion,'val', tqrange, experiment)
    for epoch in tqrange:
        train_one_epoch(
            net,
            criterion,
            train_dataloader,
            optimizer,
            epoch,
            args.clip_max_norm,
            experiment,
            net_a = net_a if args.loss == 'b' else None,
            net_b = net_b if args.loss == 'c' else None,
            loss = args.loss
        )
        loss = test_epoch(epoch, test_dataloader, net, criterion,'val', tqrange, experiment)
        lr_scheduler.step()

        is_best = loss < best_loss
        best_loss = min(loss, best_loss)

        if args.save:
            state_dict = net.state_dict()
            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": state_dict,
                    "loss": loss,
                    "optimizer": optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                },
                is_best,
                base_dir,
                filename='checkpoint.pth.tar'
            )
            if epoch%10==9:
                shutil.copyfile(base_dir+'checkpoint.pth.tar', base_dir+ f"checkpoint_{epoch}.pth.tar" )


if __name__ == "__main__":
    main(sys.argv[1:])
