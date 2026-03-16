import socket
from torch.hub import load_state_dict_from_url
import torchvision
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
from torch.utils.data import Dataset
import glob
from PIL import Image
import numpy as np
import jpegio as jio
import os
# Add the parent directory of 'jpegai' to sys.path if it's a local module
import sys
sys.path.append('/home/pc3440/chkao/LearnedTranscoding/jpeg-ai-reference-software/src')
sys.path.append('/home/pc3440/chkao/LearnedTranscoding/jpeg-ai-reference-software')
from src.reco.coders.encoder import RecoEncoderProcess

import os, sys
import sys
import numpy as np
from pytorch_msssim import ms_ssim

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

        out["mse_loss"] = self.mse(output["x_hat"], target)
        
        out["psnr"] = self.psnr(torch.clamp(output["x_hat"],0,1), target)
        out["ssim"] = ms_ssim(torch.clamp(output["x_hat"],0,1), target, data_range=1.0)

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
        
class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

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
    for i, (d, cy, bpp) in tqdm_emu:
        d = d.to(device)
        cy = cy.float().to(device)

        optimizer.zero_grad()

        out_net = model(cy)

        if loss == 'a':
            out_criterion = criterion(out_net, d)
            out_criterion["mse_loss"].backward()

        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()


        update_txt=f'[{i*len(d)}/{len(train_dataloader.dataset)}] | MSE loss: {out_criterion["mse_loss"].item():.5f} | Bpp loss: {bpp.mean().item():.4f} '
        tqdm_emu.set_postfix_str(update_txt, refresh=True)
        
        if experiment  is not None:
            if i<10:
                experiment.log_image(torch.clamp(out_net['x_hat'][0],0,1).squeeze().cpu().detach().numpy(), f'train_recon_{i}.png', image_channels='first', step=epoch)

            
            experiment.log_metrics({
                'train/mse loss'  :out_criterion["mse_loss"].item(),
                'train/bpp loss'  :bpp.mean().item(),
                'train/psnr'      :out_criterion['psnr'].item()
            })


def test_epoch(epoch, test_dataloader, model, criterion, stage='val', tqdm_meter=None, experiment = None, args=None):
    model.eval()
    device = next(model.parameters()).device

    loss = AverageMeter()
    bpp_loss = AverageMeter()
    mse_loss = AverageMeter()
    aux_loss = AverageMeter()
    psnr = AverageMeter()
    ssim = AverageMeter()

    with torch.no_grad():
        for i,(d,cy,bpp) in tqdm.tqdm(enumerate(test_dataloader), total=len(test_dataloader.dataset), leave=False):
            d = d.to(device)
            cy = cy.float().to(device)
            out_net = model(cy)
            out_criterion = criterion(out_net, d, True)

            bpp_loss.update(bpp.mean().item())
            mse_loss.update(out_criterion["mse_loss"])
            psnr.update(out_criterion['psnr'])
            ssim.update(out_criterion['ssim'])

            txt = f"{stage} | PSNR: {psnr.avg:.3f} | MSE loss: {mse_loss.avg:.5f} | Bpp loss: {bpp_loss.avg:.4f}"
            if tqdm_meter is not None:
                tqdm_meter.set_postfix_str(txt)
            
            if i<10 and experiment is not None:
                experiment.log_image(torch.clamp(out_net['x_hat'][0],0,1).squeeze().cpu().numpy(), f'{stage}_recon_{i}.png', image_channels='first', step=epoch)
            

    if experiment is not None:
        experiment.log_metrics({
            f'{stage}/mse loss'  :mse_loss.avg,
            f'{stage}/bpp loss'  :bpp_loss.avg,
            f'{stage}/psnr'      :psnr.avg,
            f'{stage}/ssim'      :ssim.avg,
        })

    return loss.avg

class jpegAIDataset(Dataset):
    def __init__(self, path, split='', transform = None, bpp_idx=0):
        self.bpp_idx = bpp_idx
        self.transforms = transform
        self.path = os.path.join(path, split)
        self.imagelist= sorted(glob.glob(os.path.join(self.path, '*.jpg')) +
                                       glob.glob(os.path.join(self.path, '*.jpeg')) +
                                       glob.glob(os.path.join(self.path, '*.png')))
        with HiddenPrints():
            self.reco_enc = RecoEncoderProcess(None)

    def __len__(self):
        return len(self.imagelist)

    def __getitem__(self, idx):
        img_path = self.imagelist[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transforms is not None:
            img = self.transforms(img)
        # Use a unique temporary file per worker and index to avoid collisions
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            tmpfile = f'tmp_{worker_info.id}_{idx}.png'
            tmpbit = f'tmp_{worker_info.id}_{idx}.bit'
        else:
            tmpfile = f'tmp_{idx}.png'
            tmpbit = f'tmp_{idx}.bit'
        img.save(tmpfile, icc_profile=None)
        height, width = img.size
        cmd_args = ['--input_path', tmpfile, '--output_bitstream', tmpbit, 
            '--bpp_idx', str(self.bpp_idx),
        '--cfg', 'cfg/tools_off.json',
        '--cfg', 'cfg/profiles/main.json',]

        with HiddenPrints():
            # reco_enc = RecoEncoderProcess(None)
            decisions = self.reco_enc.process(cmd_args)

        num_pixels = height * width
        
        out = torch.cat([decisions['CCS_SGMM']['model_y']['y_hat'], decisions['CCS_SGMM']['model_uv']['y_hat']], 1)


        # Get bitstream size in bits
        bitstream_size = os.path.getsize(tmpbit) * 8
        bitrate = bitstream_size / num_pixels

        os.remove(tmpfile)
        os.remove(tmpbit)
        return transforms.ToTensor()(img), out.squeeze().float().cpu(), bitrate

def load_pretrained_codec(model, quality_level, device, checkpoint_root=None):
    if model =="bmshj2018-hyperprior" or model=='bmshj2018-hyperprior_sfma':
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
    args.exp_name = args.exp_name + '_' + 'JPEGAI' + '_' + arch2name[args.decoder]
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
        # transforms.ToTensor()
        ]
    )

    # train_dataset = ImageFolder(args.dataset_path, split="train", transform=train_transforms)
    if not hasattr(args, 'bpp_idx') or args.bpp_idx is None:
        if args.quality_level not in [1,4,6]:
            raise ValueError("Invalid quality level, only 1, 4, 6 supported rn")
        args.bpp_idx = {1:0, 4:1, 6:2}[args.quality_level]
    train_dataset = jpegAIDataset(args.dataset_path, split="train", transform=train_transforms, bpp_idx=args.bpp_idx)
    test_dataset = jpegAIDataset(args.kodak_path, split="", transform=None, bpp_idx=args.bpp_idx)
    # test_dataset = ImageFolder(args.kodak_path, split='', transform=transforms.ToTensor())

    # os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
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
        num_workers=0,
        shuffle=False,
        pin_memory=(device == "cuda"),
    )

    net = image_models[args.model](quality=int(args.quality_level), dec=args.decoder, adapter = args.adapter if hasattr(args, 'adapter') else 'LRM')
    net = net.to(device)

    # net.adapter = nn.Identity()

    if not args.TEST:
        optimizer = configure_optimizers(net, args)
        # lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30,300], gamma=0.5)
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5)
    criterion = RateDistortionLoss()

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
        net.load_state_dict('dec', load_pretrained_codec(args.decoder, args.quality_level, device, args.checkpoint_root), strict=False)
        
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
            net.load_state_dict('adapter', torch.load(args.checkpoint, map_location=torch.device('cpu'))['state_dict'], strict=True)

            new_state_dict = OrderedDict()
            for k, v in torch.load(args.checkpoint, map_location=torch.device('cpu'))['state_dict'].items():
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
                net.load_state_dict('whole', torch.load(args.checkpoint, map_location=torch.device('cpu'))['state_dict'], strict=True)
            except:
                print('Failed. Loading only adapter model')
                net.load_state_dict('adapter', torch.load(args.checkpoint, map_location=torch.device('cpu'))['state_dict'], strict=True)
        best_loss = float("inf")
        tqrange = tqdm.trange(last_epoch, args.epochs)
        loss = test_epoch(-1, test_dataloader, net, criterion,'test', tqrange, experiment, args=args)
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
